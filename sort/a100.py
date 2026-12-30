import torch
import triton
from triton.experimental import gluon
import triton.experimental.gluon.language as gl
from triton.experimental.gluon.language.nvidia.ampere import mbarrier

@gluon.jit
def _idx(N: gl.constexpr, V: gl.constexpr = 1):
    return gl.arange(0, N, layout=gl.BlockedLayout([V], [32], [gl.num_warps()], [0]))

@gluon.jit
def _flip(x):
    return x ^ ((x >> 31) & 0x7fffffff)

@gluon.jit
def _plus(a, b):
    return a + b

@gluon.jit
def _scan(x):
    return gl.associative_scan(x, 0, _plus)

@gluon.jit
def _read(addr):
    return gl.inline_asm_elementwise("ld.shared.b32 $0, [$1];", "=r,r", [addr], gl.int32, is_pure=False, pack=1)

@gluon.jit
def _write(addr, x):
    gl.inline_asm_elementwise("st.shared.b32 [$1], $2; mov.b32 $0, 0;", "=r,r,r",
                              [addr, x], gl.int32, is_pure=False, pack=1)

@gluon.jit
def _inc(addr, x):
    return gl.inline_asm_elementwise("atom.shared.add.u32 $0, [$1], $2;", "=r,r,r",
                                     [addr, x], gl.int32, is_pure=False, pack=1)

@gluon.jit
def _clear(sm):
    gl.inline_asm_elementwise("st.shared.v4.u32 [$1], {0,0,0,0}; mov.u32 $0, 0;", "=r,r",
                              [sm + _idx(8192) * 16], gl.int32, is_pure=False, pack=1)
    gl.barrier()

@gluon.jit
def _sum_into(addr, x):
    gl.inline_asm_elementwise("""{
        .reg .pred p;
        setp.ne.u32 p, $2, 0;
        @p red.shared.add.u32 [$1], $2;
        mov.u32 $0, 0;
    }""", "=r,r,r", [addr, x], gl.int32, is_pure=False, pack=1)

@gluon.jit
def _arena(N: gl.constexpr):
    buf = gl.allocate_shared_memory(gl.int64, [N // 8 + 1, 1], mbarrier.MBarrierLayout())
    mbarrier.init(buf.index(N // 8), count=1)
    addr = gl.inline_asm_elementwise("mov.u32 $0, global_smem;", "=r", [], gl.int32, is_pure=False, pack=1)
    return buf, addr

@gluon.jit
def _sample(X, C, Table, n, STEP: gl.constexpr, TILE: gl.constexpr):
    X = X.to(gl.pointer_type(gl.int32))
    pid = gl.program_id(0)
    sm = gl.inline_asm_elementwise(".shared .align 128 .b8 bins[8192]; mov.u32 $0, bins;",
                                   "=r,r", [pid], gl.int32, is_pure=False, pack=1)
    t = _idx(512)
    _write(sm + 4 * t, 0)
    gl.barrier()
    j = pid * TILE + _idx(TILE, 4)
    i = (j & -32) * STEP + (j & 31)
    k = _flip(gl.load(X + i, i < n, 0))
    _sum_into(sm + 4 * ((k >> 23) + 256), (i < n).to(gl.int32))
    gl.barrier()
    cnt = _read(sm + 4 * t)
    gl.atomic_add(C + t, cnt, cnt > 0, sem="relaxed")

    gl.barrier()
    ticket = gl.atomic_add(C + 4609, 1, sem="acq_rel")
    if ticket == gl.num_programs(0) - 1:
        _plan(C, Table, sm)

@gluon.jit
def _max(a, b):
    return gl.maximum(a, b)

@gluon.jit
def _plan(C, Table, sm):
    octaves = _idx(512)
    total = gl.load(C + octaves, cache_modifier=".cg")
    zeros = gl.inline_asm_elementwise("clz.b32 $0, $1;", "=r,r", [(total + (total >> 2)) | 8], gl.int32, is_pure=True, pack=1)
    shift = gl.maximum(zeros - 22, 0)
    width = 64 >> shift
    count = gl.sum(width, 0)
    code = gl.where(count >= 2048, octaves * 8 + 6, (_scan(width) - width) * 8 + shift)
    delta = (code >> 3) - (((octaves - 256) * 64) >> (code & 7))
    word = (delta << 16) | ((16 + (code & 7)) << 8) | ((code & 7) != 0).to(gl.int32)
    gl.store(Table + octaves, word)
    j = _idx(2048, 4)
    _write(sm + 4 * j, 0)
    gl.barrier()
    _write(sm + 4 * (code >> 3), (octaves << 14) | code)
    gl.barrier()
    info = gl.associative_scan(_read(sm + 4 * j), 0, _max)
    level = info & 7
    pos = j - ((info >> 3) & 2047)
    cell = ((info >> 14) << 6) + (pos << level)
    nb = gl.where(count >= 2048, 512, count)
    gl.store(Table + 2080 + j, cell | ((level == 0).to(gl.int32) << 16), j < nb)
    gl.store(Table + 2080 + nb, 32768)
    gl.store(C + 4608, nb)

@gluon.jit
def _fetch(root, X, p, n, TILE: gl.constexpr, ALIGNED: gl.constexpr, full):
    if ALIGNED:
        if full:
            STRIDE: gl.constexpr = 32 * gl.num_warps() * 4
            base = _idx(STRIDE // 4) * 4
            for j in gl.static_range(TILE // STRIDE):
                off = base + j * STRIDE
                gl.inline_asm_elementwise("cp.async.cg.shared.global [$1], [$2], 16; mov.u32 $0, 0;",
                                          "=r,r,l", [root + 4 * off, X + p + off], gl.int32, is_pure=False, pack=1)
        else:
            i = _idx(TILE // 4) * 4
            gl.inline_asm_elementwise("""{
                .reg .u32 bytes;
                min.s32 bytes, $3, 4;
                max.s32 bytes, bytes, 0;
                shl.b32 bytes, bytes, 2;
                cp.async.cg.shared.global [$1], [$2], 16, bytes;
                mov.u32 $0, 0;
            }""", "=r,r,l,r", [root + 4 * i, X + p + i, n - p - i], gl.int32, is_pure=False, pack=1)
    else:
        for j in gl.static_range(TILE // 8192):
            i = _idx(8192) + 8192 * j
            _write(root + 4 * i, gl.load(X + p + i, i < n - p, 0))
    gl.inline_asm_elementwise("cp.async.commit_group; mov.u32 $0, 0;", "=r", [], gl.int32, is_pure=False, pack=1)

@gluon.jit
def _publish(sm, Dst, i):
    gl.inline_asm_elementwise("""{
        .reg .u32 v<4>;
        .reg .pred take;
        setp.lt.u32 take, $3, 512;
        @take ld.shared.v4.u32 {v0,v1,v2,v3}, [$1];
        @take st.global.v4.u32 [$2], {v0,v1,v2,v3};
        mov.u32 $0, 0;
    }""", "=r,r,l,r", [sm + i * 16, Dst, i], gl.int32, is_pure=False, pack=1)

@gluon.constexpr_function
def _directory_ptx():
    scan = "\n".join(f"shfl.sync.up.b32 z|ok, x, {k}, 0, -1; @ok add.u32 x, x, z;" for k in (1, 2, 4, 8, 16))
    return f"""{{
        .reg .u32 tid,ptr,loc,lane,w,sums,c0,c1,c2,c3,x,z,p,q,r,t;
        .reg .pred ok;
        mov.u32 tid, %tid.x;
        and.b32 lane, tid, 31;
        shr.u32 w, tid, 5;
        mad.lo.u32 ptr, tid, 16, $1;
        ld.shared.v4.u32 {{c0,c1,c2,c3}}, [ptr];
        add.u32 x, c0, c1;
        add.u32 x, x, c2;
        add.u32 x, x, c3;
        {scan}
        add.u32 sums, $1, 24736;
        mad.lo.u32 loc, w, 4, sums;
        setp.eq.u32 ok, lane, 31;
        @ok st.shared.u32 [loc], x;
        sub.u32 t, x, c3;
        bar.sync 0;
        mad.lo.u32 loc, lane, 4, sums;
        ld.shared.u32 x, [loc];
        mov.u32 p, x;
        {scan}
        sub.u32 x, x, p;
        shfl.sync.idx.b32 x, x, w, 31, -1;
        add.u32 t, t, x;
        sub.u32 r, t, c2;
        sub.u32 q, r, c1;
        sub.u32 p, q, c0;
        st.shared.v4.u32 [ptr], {{p,q,r,t}};
        mad.lo.u32 loc, tid, 8, $2;
        mad.lo.u32 x, q, 65536, p;
        mad.lo.u32 z, t, 65536, r;
        st.shared.v2.u32 [loc], {{x,z}};
        mov.u32 $0, 0;
    }}"""

@gluon.jit
def _store(sm, Dst, i):
    gl.inline_asm_elementwise("""{
        .reg .u32 v<4>;
        ld.shared.v4.u32 {v0,v1,v2,v3}, [$1];
        st.global.v4.u32 [$2], {v0,v1,v2,v3};
        mov.u32 $0, 0;
    }""", "=r,r,l", [sm + i * 16, Dst + 4 * i], gl.int32, is_pure=False, pack=1)

@gluon.constexpr_function
def _tag_ptx(mask):
    check = "setp.lt.s32 valid, $3, $4; selp.u32 tag, tag, 4095, valid;" if mask else ""
    return f"""{{
        .reg .u32 idx, code, shift, tag, addr, lo;
        .reg .pred packed, valid;
        shr.s32 idx, $1, 23;
        mad.lo.u32 addr, idx, 4, $2;
        ld.shared.u32 code, [addr+1024];
        prmt.b32 shift, code, 0, 0x4441;
        shr.s32 tag, $1, shift;
        lop3.b32 tag, tag, code, 1, 0x70;
        shr.s32 idx, code, 15;
        add.u32 tag, tag, idx;
        setp.eq.u32 packed, shift, 16;
        {check}
        mad.lo.u32 addr, tag, 4, $5;
        red.shared.add.u32 [addr], 1;
        selp.u32 lo, $1, $3, packed;
        prmt.b32 $0, lo, tag, 0x5410;
    }}"""

@gluon.jit
def _tags(tile, table, sm, length, TILE: gl.constexpr, MASK: gl.constexpr):
    batches = ()
    for group in gl.static_range(TILE // 8192):
        if group == 2:
            gl.inline_asm_elementwise("cp.async.wait_group 0; mov.u32 $0, 0;", "=r", [], gl.int32, is_pure=False, pack=1)
            gl.barrier()
        i = (group ^ 2) * 8192 + _idx(8192)
        k = _flip(_read(tile + 4 * i))
        tagged = gl.inline_asm_elementwise(_tag_ptx(MASK), "=r,r,r,r,r,r", [k, table, i, length, sm], gl.int32, is_pure=False, pack=1)
        batches += (tagged,)
    return batches

@gluon.jit
def _claim(C, root):
    return gl.inline_asm_elementwise("""{
        .reg .pred lead;
        .reg .u32 tid, i;
        mov.u32 tid, %tid.x;
        setp.eq.u32 lead, tid, 0;
        @lead atom.relaxed.gpu.global.add.u32 i, [$1], 1;
        @lead st.shared.u32 [$2+149504], i;
        bar.sync 0;
        ld.shared.u32 $0, [$2+149504];
    }""", "=r,l,r", [C, root], gl.int32, is_pure=False, pack=1)

@gluon.jit
def _distribute(X, Work, n, off, State, cut, TILE: gl.constexpr, ALIGNED: gl.constexpr):
    X = X.to(gl.pointer_type(gl.int32))
    Tiles = Work + off
    Counts = State + 512
    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    buf, root = _arena(164224)
    sm = root + 131072
    HALF: gl.constexpr = TILE // 2
    full = n - pid * TILE >= TILE
    _fetch(root + 4 * HALF, X, pid * TILE + HALF, n, HALF, ALIGNED, full)
    _fetch(root, X, pid * TILE, n, HALF, ALIGNED, full)
    bins = _idx(4096, 4)
    table = root + 147456
    z = _idx(1024)
    entry = gl.load(Work + z, z < 512, 0)
    gl.inline_asm_elementwise("""{
        .reg .pred valid;
        setp.lt.u32 valid, $3, 512;
        @valid st.shared.u32 [$1], $2;
        mov.u32 $0, 0;
    }""", "=r,r,r,r", [table + z * 4, entry, z], gl.int32, is_pure=False, pack=1)
    sums = bins * 0
    p = pid * TILE
    while p < n:
        _write(sm + 4 * bins, 0)
        gl.inline_asm_elementwise("cp.async.wait_group 1; mov.u32 $0, 0;", "=r", [], gl.int32, is_pure=False, pack=1)
        gl.barrier()
        tile = root
        nxt = p + grid * TILE
        if n - p >= TILE:
            batches = _tags(tile, table, sm, n - p, TILE, False)
        else:
            batches = _tags(tile, table, sm, n - p, TILE, True)
        gl.barrier()
        if (p >= cut) & (p < cut + grid * TILE):
            nxt = cut + grid * TILE + _claim(Counts + 4105, root) * TILE
        next_full = n - nxt >= TILE
        if nxt < n:
            _fetch(root + 4 * HALF, X, nxt + HALF, n, HALF, ALIGNED, next_full)
        sums += _read(sm + 4 * bins)
        gl.inline_asm_elementwise(_directory_ptx(), "=r,r,r", [sm, root + 156032],
                                  gl.int32, is_pure=False, pack=1)
        gl.barrier()
        for group in gl.static_range(TILE // 8192):
            gl.inline_asm_elementwise("""{
                .reg .u32 a, r;
                shr.u32 a, $1, 16;
                mad.lo.u32 a, a, 4, $2;
                atom.shared.add.u32 r, [a], 1;
                mad.lo.u32 a, r, 2, $3;
                st.shared.u16 [a], $1;
                mov.u32 $0, 0;
            }""", "=r,r,r,r", [batches[group], sm, tile], gl.int32, is_pure=False, pack=1)
        gl.barrier()
        t = p // TILE
        j = _idx(1024)
        dst = Tiles + t * 18432
        _publish(root + 156032, dst + 4 * j, j)
        q = _idx(2048)
        _store(tile, dst + 2048, q)
        _store(tile + 32768, dst + 10240, q)
        gl.barrier()
        if nxt < n:
            _fetch(root, X, nxt, n, HALF, ALIGNED, next_full)
        p = nxt
    gl.atomic_add(Counts + bins, sums, sums != 0, sem="relaxed")
    gl.barrier()
    ticket = gl.atomic_add(Counts + 4103, 1, sem="acq_rel")
    if ticket == grid - 1:
        _offsets(Counts - 512, Work, (n + TILE - 1) // TILE)
    buf._keep_alive()

@gluon.jit
def _radix(sm, key, B: gl.constexpr):
    i = _idx(B)
    tmp = sm + 4 * B
    scan = sm + 4 * (_idx(B, 4) if B == 8192 else i)
    for s in range(0, 32, 5):
        _write(sm + 4 * i, 0)
        gl.barrier()
        digit = ((key ^ -2147483648) >> s) & 31
        addr = sm + 4 * (digit * (B // 32) + (i >> 5))
        rank = gl.inline_asm_elementwise("""{
            .reg .b32 m, lo, cnt, r;
            .reg .pred first;
            match.any.sync.b32 m, $1, 0xffffffff;
            mov.u32 lo, %lanemask_lt;
            and.b32 lo, lo, m;
            popc.b32 r, lo;
            popc.b32 cnt, m;
            setp.eq.u32 first, r, 0;
            @first st.shared.u32 [$2], cnt;
            mov.u32 $0, r;
        }""", "=r,r,r", [digit, addr], gl.int32, is_pure=False, pack=1)
        if B == 8192:
            code = gl.inline_asm_elementwise("mad.lo.u32 $0, $1, 8, $2;", "=r,r,r", [addr, rank], gl.int32, is_pure=True, pack=1)
        gl.barrier()
        count = _read(scan)
        _write(scan, _scan(count) - count)
        gl.barrier()
        if B == 8192:
            _write(tmp + 4 * (_read((code >> 3) & -4) + (code & 31)), key)
        else:
            _write(tmp + 4 * (_read(addr) + rank), key)
        gl.barrier()
        key = _read(tmp + 4 * i)
        gl.barrier()
    return key

@gluon.jit
def _small(X, Y, n, B: gl.constexpr):
    X = X.to(gl.pointer_type(gl.int32))
    Y = Y.to(gl.pointer_type(gl.int32))
    sm = gl.inline_asm_elementwise(".shared .align 128 .b8 work[32768]; mov.u32 $0, work;",
                                   "=r,r", [n], gl.int32, is_pure=False, pack=1)
    i = _idx(B)
    k = _flip(gl.load(X + i, i < n, 0x7fffffff))
    gl.store(Y + i, _flip(_radix(sm, k, B)), i < n)

@gluon.constexpr_function
def _warp_sort(merge):
    ops = ""
    for level in range(5 if merge else 1, 6):
        for j in reversed(range(level)):
            bit = 1 << j
            distance = (2 * bit - 1) if j + 1 == level else bit
            ops += f"""
        shfl.sync.bfly.b32 peer, x, {distance}, 31, -1;
        and.b32 test, lane, {bit};
        setp.eq.u32 lower, test, 0;
        min.s32 lo, x, peer;
        max.s32 hi, x, peer;
        selp.b32 x, lo, hi, lower;"""
    return f"""{{
        .reg .b32 x, peer, lo, hi;
        .reg .u32 lane, test;
        .reg .pred lower;
        mov.u32 lane, %laneid;
        mov.b32 x, $1;
        {ops}
        mov.b32 $0, x;
    }}"""

@gluon.jit
def _warp_order(x, MERGE: gl.constexpr):
    return gl.inline_asm_elementwise(_warp_sort(MERGE), "=r,r", [x], gl.int32, is_pure=True, pack=1)

@gluon.constexpr_function
def _async_indices_ptx():
    copies = "".join(f"""
        add.s32 j, pos, {k};
        setp.ge.s32 ok, j, $5;
        setp.lt.and.s32 ok, j, $6, ok;
        bfe.u32 v, w{k // 2}, {16 * (k & 1)}, 16;
        mad.wide.u32 src, v, 4, tile;
        @ok cp.async.ca.shared.global [dst+{4 * k}], [src], 4;
    """ for k in range(8))
    return f"""{{
        .reg .u32 pos, j, v, dst, w<4>;
        .reg .u64 ptr, tile, src;
        .reg .pred ok;
        setp.ge.s32 ok, $5, $6;
        @ok bra EMPTY;
        and.b32 pos, $5, -8;
        mad.wide.u32 ptr, pos, 2, $3;
        mad.wide.u32 tile, $4, 131072, $2;
        sub.s32 j, pos, $5;
        add.s32 j, j, $7;
        mad.lo.u32 dst, j, 4, $1;
    GATHER:
        ld.global.v4.u32 {{w0,w1,w2,w3}}, [ptr];
        cp.async.wait_group 6;
        {copies}
        cp.async.commit_group;
        add.u64 ptr, ptr, 16;
        add.u32 dst, dst, 32;
        add.u32 pos, pos, 8;
        setp.lt.s32 ok, pos, $6;
        @ok bra GATHER;
    EMPTY:
        mov.u32 $0, 0;
    }}"""

@gluon.jit
def _gather(cache, X, Tiles, tiles, b, width):
    base = 0
    for p in range(0, tiles, 1024):
        t = p + _idx(1024)
        d = Tiles + t * 18432 + (b & -2)
        word = gl.inline_asm_elementwise("""{
            .reg .u32 x,y;
            .reg .pred ok;
            mov.u32 x, 0;
            mov.u32 y, 0;
            setp.lt.u32 ok, $2, $3;
            @ok ld.global.v2.u32 {x,y}, [$1];
            setp.ne.u32 ok, $4, 0;
            @ok mov.u32 x, y;
            setp.gt.u32 ok, $5, 1;
            @ok prmt.b32 x, x, y, 0x7610;
            mov.u32 $0, x;
        }""", "=r,l,r,r,r,r", [d, t, tiles, b & 1, width], gl.int32, is_pure=False, pack=1)
        lo = word & 65535
        hi = (word >> 16) & 65535
        size = hi - lo
        first = base + _scan(size) - size
        base += gl.sum(size, 0)
        gl.inline_asm_elementwise(_async_indices_ptx(), "=r,r,l,l,r,r,r,r",
                                  [cache, X, Tiles + t * 18432 + 2048, t, lo, hi, first],
                                  gl.int32, is_pure=False, pack=1)

@gluon.jit
def _keys(Src, cache, local, i, m):
    if local:
        v = _flip(_read(cache + 4 * gl.where(i < m, i, 0)))
        x = gl.where(i < m, v, 0x7fffffff)
    else:
        x = gl.load(Src + i, i < m, 0x7fffffff)
    return x

@gluon.jit
def _sparse(sm, Src, Y, m, base, cache, local):
    i = _idx(8192)
    key = _keys(Src, cache, local, i, m)
    rel = gl.where(i < m, key - base, 0)
    span = gl.max(rel, 0)
    zeros = gl.inline_asm_elementwise("clz.b32 $0, $1;", "=r,r", [span], gl.int32, is_pure=True, pack=1)
    shift = gl.maximum(19 - zeros, 0)
    tmp = sm + 32768
    _write(sm + i * 4, 0)
    gl.barrier()
    a = sm + 4 * (rel >> shift)
    rank = _inc(gl.where(i < m, a, sm + 4 * i), (i < m).to(gl.int32))
    packed = gl.inline_asm_elementwise("bfi.b32 $0, $1, $2, 0, 13;", "=r,r,r",
                                       [rank, a << 11], gl.int32, is_pure=True, pack=1)
    gl.barrier()
    w = _idx(8192, 4)
    cnt = _read(sm + 4 * w)
    largest = gl.max(cnt, 0)
    if largest > 16:
        ordered = _radix(sm, key, 8192)
        gl.store(Y + i, _flip(ordered), i < m)
    else:
        _write(tmp + 4 * w, _scan(cnt) - cnt)
        gl.barrier()
        lo = _read(((packed >> 11) & -4) + 32768)
        stage = tmp + 32768
        _write(stage + 4 * gl.where(i < m, lo + (packed & 8191), i), key)
        gl.barrier()
        lane = _idx(1024)
        for p in range(0, m, 1024):
            j = p + lane
            _write(sm + 4 * j, _warp_order(_read(stage + 4 * j), False))
        gl.barrier()
        for p in range(0, m + 16, 1024):
            j = p + lane - 16
            valid = (j >= 0) & (j < m)
            x = _read(sm + 4 * gl.where(valid, j, 0))
            x = gl.where(j < 0, -2147483648, gl.where(valid, x, 0x7fffffff))
            gl.store(Y + j, _flip(_warp_order(x, True)), valid)

@gluon.constexpr_function
def _expand_ptx(nibble, compact=False):
    page = 256 if compact else 512
    init = ""
    select = ""
    reset = ""
    word = "ld.shared.u32 c0, [ptr];"
    clear = "st.shared.v4.u32 [here+512], {0,0,0,0};"
    advance = f"add.u32 ptr, ptr, {128 if nibble else 256}; add.u32 id, id, 256;"
    if compact:
        init = """
        .reg .u32 list, used, lower, slot, nz, rank;
        .reg .pred indexed;
        mad.lo.u32 list, warp, 1024, $1;
        add.u32 list, list, 66176;
        mov.u32 lower, %lanemask_lt;
        mov.u32 used, 0;"""
        select = """
            setp.ne.u32 ok, c0, 0;
            vote.sync.ballot.b32 nz, ok, -1;
            and.b32 rank, nz, lower;
            popc.b32 rank, rank;
            add.u32 rank, rank, used;
            setp.lt.and.u32 ok, rank, 256, ok;
            mad.lo.u32 at, rank, 2, list;
            add.u32 slot, lane, {offset};
            @ok st.shared.u16 [at], slot;
            popc.b32 nz, nz;
            add.u32 used, used, nz;"""
        clear = ""
        reset = """
        mad.lo.u32 ptr, warp, 2048, $1;
        mov.u32 slot, lane;
        setp.le.u32 indexed, used, 256;
        @!indexed mov.u32 used, 512;"""
        word = """
        mov.u32 id, slot;
        mov.u32 c0, 0;
        mad.lo.u32 at, slot, 2, list;
        setp.lt.and.u32 ok, slot, used, indexed;
        @ok ld.shared.u16 id, [at];
        mad.lo.u32 at, id, 4, ptr;
        setp.lt.u32 ok, slot, used;
        @ok ld.shared.u32 c0, [at];
        mad.lo.u32 id, id, 8, 1;"""
        advance = "add.u32 slot, slot, 32;"
    if nibble:
        sums = "\n".join(f"""
            ld.shared.u32 c0, [ptr+{128*j}];{select.format(offset=32*j)}
            shr.u32 c1, c0, 4;
            and.b32 c0, c0, 0x0f0f0f0f;
            and.b32 c1, c1, 0x0f0f0f0f;
            dp4a.u32.u32 part, c0, 0x01010101, part;
            dp4a.u32.u32 sum, c1, 0x01010101, sum;""" for j in range(16))
        load = word + """
        shr.u32 c1, c0, 4;
        and.b32 c1, c1, 0x0f0f0f0f;
        and.b32 t, c0, 0x0f0f0f0f;
        dp4a.u32.u32 part, t, 0x01010101, 0;"""
    else:
        sums = "\n".join(f"""
            ld.shared.v2.u32 {{c0,c1}}, [ptr+{256*j}];
            dp4a.u32.u32 part, c0, 0x01010101, part;
            dp4a.u32.u32 sum, c1, 0x01010101, sum;""" for j in range(16))
        load = """ld.shared.v2.u32 {c0,c1}, [ptr];
        dp4a.u32.u32 part, c0, 0x01010101, 0;"""
    scan = "\n".join(f"shfl.sync.up.b32 t|ok, sum, {d}, 0, -1; @ok add.u32 sum, sum, t;"
                     for d in (1, 2, 4, 8, 16))
    if nibble and not compact:
        mark = """
        mad.lo.u32 m0, pos, 2, marks;
        mov.u32 m1, pos;
        mov.u32 part, 0;""" + "\n".join(f"""
        prmt.b32 t, c{1-j%2}, 0, 0x444{j//2};
        setp.ne.u32 ok, t, part;
        add.u32 pos, m1, part;
        {{guard}}
        mad.lo.u32 at, part, 2, m0;
        add.u32 v, id, {j};
        @ok st.shared.u16 [at], v;
        mov.u32 part, t;""" for j in range(8))
    elif compact:
        mark = """
        mov.u32 c1, c0;
        sub.u32 pos, sum, page;
        setp.eq.u32 ok, c1, 0;
        @ok bra CHECK;
    OCCUPIED{label}:
        bfind.u32 t, c1;
        and.b32 t, t, 28;
        shr.u32 v, c1, t;
        sub.u32 pos, pos, v;
        shl.b32 v, v, t;
        xor.b32 c1, c1, v;
        shr.u32 v, t, 2;
        add.u32 v, id, v;
        mad.lo.u32 at, pos, 2, marks;
        {store}
        setp.ne.u32 ok, c1, 0;
        @ok bra OCCUPIED{label};"""
    else:
        mark = "\n".join(f"""
        bfe.u32 t, c{j//4}, {j%4*8}, 8;
        setp.ne.u32 ok, t, 0;
        {{guard}}
        mad.lo.u32 at, pos, 2, marks;
        add.u32 v, id, {j};
        @ok st.shared.u16 [at], v;
        add.u32 pos, pos, t;""" for j in range(8))
    walk = f"""        {load}
        dp4a.u32.u32 part, c1, 0x01010101, part;
        mov.u32 sum, part;
        {scan}
        add.u32 sum, sum, next;
        sub.u32 begin, sum, part;
        shfl.sync.idx.b32 next, sum, 31, 31, -1;"""
    if nibble and not compact:
        reset = """
        .reg .u32 other, odd, begin2, next2;
        .reg .pred pending;"""
        walk = f"""        ld.shared.u32 c0, [ptr];
        ld.shared.u32 other, [ptr+128];
        shr.u32 c1, c0, 4;
        and.b32 c1, c1, 0x0f0f0f0f;
        and.b32 c0, c0, 0x0f0f0f0f;
        add.u32 c0, c0, c1;
        mul.lo.u32 c0, c0, 0x01010101;
        sub.u32 c1, c0, c1;
        shr.u32 odd, other, 4;
        and.b32 odd, odd, 0x0f0f0f0f;
        and.b32 other, other, 0x0f0f0f0f;
        add.u32 other, other, odd;
        mul.lo.u32 other, other, 0x01010101;
        sub.u32 odd, other, odd;
        prmt.b32 part, c0, other, 0x0703;
        and.b32 part, part, 0x00ff00ff;
        mov.u32 sum, part;
        {scan}
        shfl.sync.idx.b32 next2, sum, 31, 31, -1;
        sub.u32 sum, sum, part;
        and.b32 begin, sum, 65535;
        add.u32 begin, begin, next;
        and.b32 t, next2, 65535;
        add.u32 next, next, t;
        shr.u32 begin2, sum, 16;
        add.u32 begin2, begin2, next;
        shr.u32 next2, next2, 16;
        add.u32 next2, next2, next;
        setp.eq.u32 pending, lane, lane;
    STRIPE:"""
        advance += """
        @!pending bra LOAD;
        mov.u32 c0, other;
        mov.u32 c1, odd;
        mov.u32 begin, begin2;
        mov.u32 next, next2;
        setp.ne.u32 pending, lane, lane;
        bra STRIPE;"""
    emit = "\n".join(f"""
        max.u32 last, last, m{j};
        mad.lo.u32 v{j}, last, flip, base;""" for j in range(4))
    edge = "\n".join(f"""
        add.u32 at, outpos, {j};
        setp.ge.u32 ok, at, start;
        setp.lt.and.u32 ok, at, end, ok;
        @ok st.global.u32 [dst+{4*j}], v{j};""" for j in range(4))
    chunk = f"""        ld.shared.v2.u32 {{m1,m3}}, [here];
        and.b32 m0, m1, 65535;
        shr.u32 m1, m1, 16;
        and.b32 m2, m3, 65535;
        shr.u32 m3, m3, 16;
        max.u32 t, m0, m1;
        max.u32 last, m2, m3;
        max.u32 t, t, last;
        setp.gt.u32 ok, t, carry;
        vote.sync.ballot.b32 mask, ok, -1;
        mov.u32 last, %lanemask_lt;
        and.b32 mask, mask, last;
        bfind.u32 last, mask;
        shfl.sync.idx.b32 last, t, last, 31, -1;
        setp.eq.u32 ok, mask, 0;
        selp.u32 last, carry, last, ok;
        {emit}
        shfl.sync.idx.b32 carry, last, 31, 31, -1;
        mad.lo.u32 outpos, lane, 4, page;
        mad.wide.u32 dst, outpos, 4, y;
        setp.ge.u32 ok, outpos, start;
        add.u32 t, outpos, 4;
        setp.le.and.u32 ok, t, end, ok;
        @ok st.global.v4.u32 [dst], {{v0,v1,v2,v3}};
        @ok bra STORED;
        {edge}
    STORED:
        add.u32 page, page, 128;
        setp.ge.u32 ok, page, end;
        @ok bra DONE;
"""
    blocks = "".join(chunk.replace("[here]", f"[here+{256*j}]").replace("STORED", f"STORED{j}") for j in range(page // 128))
    return f"""{{
        .reg .u32 tid, lane, warp, ptr, sums, part, c<2>, t, sum, total, start, begin, end, base, flip;
        .reg .u32 marks, here, id, page, next, pos, at, v, carry, m<4>, v<4>, last, mask, outpos;
        .reg .u64 dst, y;
        .reg .pred ok, more;
        mov.u32 tid, %tid.x;
        and.b32 lane, tid, 31;
        shr.u32 warp, tid, 5;
        mad.lo.u32 ptr, warp, {2048 if nibble else 4096}, $1;
        mad.lo.u32 ptr, lane, {4 if nibble else 8}, ptr;
        mov.u32 part, 0;
        mov.u32 sum, 0;
        {init}
        {sums}
        add.u32 part, part, sum;
        redux.sync.add.u32 part, part, -1;
        add.u32 sums, $1, {65536 if nibble else 131072};
        mad.lo.u32 t, warp, 4, sums;
        setp.eq.u32 ok, lane, 0;
        @ok st.shared.u32 [t], part;
        bar.sync 0;
        mad.lo.u32 t, lane, 4, sums;
        ld.shared.u32 sum, [t];
        {scan}
        shfl.sync.idx.b32 total, sum, 31, 31, -1;
        setp.ne.u32 ok, total, $4;
        @ok bra DONE;
        setp.eq.u32 ok, part, 0;
        @ok bra DONE;
        shfl.sync.idx.b32 end, sum, warp, 31, -1;
        cvt.u32.u64 t, $2;
        shr.u32 t, t, 2;
        and.b32 t, t, 3;
        mul.wide.u32 y, t, 4;
        sub.u64 y, $2, y;
        add.u32 end, end, t;
        sub.u32 start, end, part;
        mad.lo.u32 base, warp, 4096, $3;
        shr.s32 flip, base, 31;
        and.b32 t, flip, 0x7fffffff;
        xor.b32 base, base, t;
        or.b32 flip, flip, 1;
        sub.u32 base, base, flip;
        mad.lo.u32 marks, warp, 1024, sums;
        add.u32 marks, marks, 128;
        mad.lo.u32 here, lane, 16, marks;
        st.shared.v4.u32 [here], {{0,0,0,0}};
        {clear}
        mad.lo.u32 here, lane, 8, marks;
        bar.warp.sync -1;
        and.b32 page, start, -4;
        mov.u32 next, start;
        mad.lo.u32 id, lane, 8, 1;
        mov.u32 carry, 0;
        {reset}
    LOAD:
{walk}
        add.u32 t, page, {page};
        setp.gt.u32 ok, next, t;
        @ok bra MARK;
        sub.u32 pos, begin, page;
        {mark.format(label="FULL", store="st.shared.u16 [at], v;") if compact else mark.format(guard="")}
        bra CHECK;
    MARK:
        sub.u32 pos, begin, page;
        {mark.format(label="EDGE", store=f"setp.lt.u32 ok, pos, {page}; @ok st.shared.u16 [at], v;") if compact else mark.format(guard=f"setp.lt.and.u32 ok, pos, {page}, ok;")}
    CHECK:
        add.u32 t, page, {page};
        setp.lt.u32 more, next, t;
        setp.lt.and.u32 more, next, end, more;
        @more bra ADVANCE;
        bar.warp.sync -1;
        {blocks}
        bar.warp.sync -1;
        setp.gt.u32 ok, next, page;
        @ok bra MARK;
    ADVANCE:
        {advance}
        bra LOAD;
    DONE:
        mov.u32 $0, total;
    }}"""

@gluon.jit
def _runs(Tiles, b, t, tiles):
    d = Tiles + t * 18432 + b
    pair = gl.load(d, t < tiles, 0)
    end = gl.load(d + 1, t < tiles, 0)
    return pair & 65535, (pair >> 16) & 65535, end & 65535

@gluon.jit
def _collect(X, Tiles, tiles, b, Dst, PACK: gl.constexpr):
    base = 0
    for p in range(0, tiles, 1024):
        t = p + _idx(1024)
        lo, mid, hi = _runs(Tiles, b, t, tiles)
        size = hi - lo
        first = base + _scan(size) - size
        base += gl.sum(size, 0)
        for j in range(gl.max(size, 0)):
            raw = gl.load(Tiles + t * 18432 + 2048 + ((lo + j) >> 1), j < size, 0)
            val = (raw >> (((lo + j) & 1) * 16)) & 65535
            if PACK:
                key = val | (((lo + j) >= mid).to(gl.int32) << 16)
            else:
                key = _flip(gl.load(X + t * 32768 + val, j < size, 0))
            gl.store(Dst + first + j, key, j < size)
    gl.barrier()

@gluon.constexpr_function
def _bytes_ptx():
    count = "\n".join(f"""
        add.u32 i, pos, {k};
        bfe.u32 key, v{k//2}, {(k%2)*16}, 16;
        setp.ge.u32 upper, i, $4;
        @upper or.b32 key, key, 65536;
        and.b32 addr, key, 131068;
        add.u32 addr, addr, $1;
        and.b32 bit, key, 3;
        shl.b32 bit, bit, 3;
        shl.b32 bit, 1, bit;
        setp.ge.u32 ok, i, $3;
        setp.lt.and.u32 ok, i, $5, ok;
        @ok red.shared.add.u32 [addr], bit;""" for k in range(8))
    return f"""{{
        .reg .u32 pos, i, key, addr, bit, v<4>;
        .reg .u64 ptr;
        .reg .pred ok, upper;
        and.b32 pos, $3, -8;
        mad.lo.u32 pos, $6, 8, pos;
        setp.ge.u32 ok, pos, $5;
        setp.eq.or.u32 ok, $3, $5, ok;
        @ok bra DONE;
    MORE:
        mad.wide.u32 ptr, pos, 2, $2;
        ld.global.v4.u32 {{v0,v1,v2,v3}}, [ptr];
        {count}
        add.u32 pos, pos, 32;
        setp.lt.u32 ok, pos, $5;
        @ok bra MORE;
    DONE:
        mov.u32 $0, 0;
    }}"""

@gluon.jit
def _recount(sm, Tiles, tiles, b, Y, m, base):
    _clear(sm)
    lanes = _idx(4096)
    for p in range(0, tiles, 1024):
        t = p + (lanes >> 2)
        lo, mid, hi = _runs(Tiles, b, t, tiles)
        gl.inline_asm_elementwise(_bytes_ptx(), "=r,r,l,r,r,r,r",
                                  [sm, Tiles + t * 18432 + 2048, lo, mid, hi, lanes & 3],
                                  gl.int32, is_pure=False, pack=1)
    gl.barrier()
    total = gl.inline_asm_elementwise(_expand_ptx(False), "=r,r,l,r,r", [sm, Y, base, m],
                                       gl.int32, is_pure=False, pack=1)
    gl.barrier()
    return total

@gluon.constexpr_function
def _gather_ptx():
    width = 3
    loads = ""
    count = ""
    for j in range(width):
        loads += f"""
        mad.lo.u32 i, step, {j}, pos;
        setp.lt.u32 ok, i, last;
        mad.wide.u32 ptr, i, 2, payload;
        @ok ld.global.v4.u32 {{v{4*j},v{4*j+1},v{4*j+2},v{4*j+3}}}, [ptr];"""
        for boundary in ("mid", "hi", "mid2"):
            count += f"""
        sub.s32 i, {boundary}, pos;
        max.s32 i, i, 0;
        shl.b32 i, i, 1;
        shl.b32 addr, 0x55555555, i;"""
            count += "\n        mov.u32 tags, addr;" if boundary == "mid" else "\n        add.u32 tags, tags, addr;"
        count += """
        sub.u32 offset, pos, lo;"""
        count += "".join(f"""
        shl.b32 addr, tags, {16-2*k};
        prmt.b32 key, v{4*j+k//2}, addr, {0x7632 if k%2 else 0x7610};
        shr.u32 addr, key, 1;
        and.b32 addr, addr, 131068;
        add.u32 addr, addr, $1;
        shl.b32 bit, key, 2;
        shf.l.wrap.b32 bit, 0, 1, bit;
        add.u32 i, offset, {k};
        setp.lt.u32 ok, i, span;
        selp.u32 bit, bit, 0, ok;
        red.shared.add.u32 [addr], bit;""" for k in range(8))
        count += """
        add.u32 pos, pos, step;
        setp.ge.u32 ok, pos, last;
        @ok bra DONE;"""
    fetch = """        setp.lt.and.u32 ok, future, $4, copy;
        setp.ge.and.u32 missing, future, $4, copy;
        @ok cp.async.cg.shared.global [loader], [next], 16;
        @missing st.shared.v4.u32 [loader], {0,0,0,0};
        cp.async.commit_group;
        add.u32 future, future, rows;
        add.u64 next, next, stride;
        add.u32 loader, loader, 8192;
        add.u32 slot, slot, 1;
        setp.eq.u32 ok, slot, 4;
        @ok sub.u32 loader, loader, 32768;
        @ok mov.u32 slot, 0;"""
    short_loads = "\n".join(f"""
        setp.gt.u32 valid{j}, left, {j};
        @valid{j} ld.global.u16 v{j}, [ptr+{2*j}];""" for j in range(4))
    short_count = "\n".join(f"""
        and.b32 addr, v{j}, 65528;
        shr.u32 addr, addr, 1;
        add.u32 addr, addr, bank;
        shl.b32 bit, v{j}, 2;
        and.b32 bit, bit, 28;
        shl.b32 bit, 1, bit;
        @valid{j} red.shared.add.u32 [addr], bit;""" for j in range(4))
    prime = fetch * 3
    return f"""{{
        .reg .u32 pos, i, tags, key, addr, bit, offset, step, v<{4*width}>;
        .reg .u64 ptr;
        .reg .pred ok, upper, copy, missing, wide, second, skip_hint, valid<4>;
        .reg .u32 tid, lane, row, future, slot, here, loader, lo, last, bank, mid, span, hi, mid2, left, stop;
        .reg .u64 payload, desc, next, stride;
        .reg .u32 rows;
        mov.u32 tid, %tid.x;
        setp.ge.u32 wide, $5, 4;
        selp.u32 rows, 128, 256, wide;
        selp.u32 i, 9437184, 18874368, wide;
        cvt.u64.u32 stride, i;
        selp.u32 i, 7, 3, wide;
        and.b32 lane, tid, i;
        shr.u32 row, tid, 2;
        @wide shr.u32 row, row, 1;
        mad.wide.u32 payload, row, 73728, $2;
        and.b32 slot, $3, -4;
        mad.wide.u32 desc, slot, 4, payload;
        add.u64 payload, payload, 8192;
        mad.wide.u32 desc, lane, 16, desc;
        setp.lt.u32 copy, lane, 2;
        mad.lo.u32 loader, row, 32, $1;
        mad.lo.u32 loader, lane, 16, loader;
        add.u32 loader, loader, 131072;
        and.b32 i, tid, 1;
        setp.ne.and.u32 second, i, 0, wide;
        @wide shr.u32 lane, lane, 1;
        mad.lo.u32 here, row, 32, $1;
        and.b32 slot, $3, 3;
        mad.lo.u32 here, slot, 4, here;
        add.u32 here, here, 131072;
        mad.lo.u32 here, lane, 2, here;
        mad.lo.u32 bank, lane, 32768, $1;
        mov.u32 slot, 0;
        and.b32 pos, $5, 1;
        setp.eq.u32 upper, pos, 0;
        setp.ge.and.u32 upper, lane, 2, upper;
        or.pred skip_hint, upper, second;
        mov.u32 future, row;
        mov.u32 row, 0;
        mov.u64 next, desc;
        {prime}
    BATCH:
        {fetch}
        cp.async.wait_group 2;
        bar.warp.sync -1;
        add.u32 i, here, 8192;
        setp.eq.u32 ok, slot, 3;
        @ok sub.u32 i, i, 32768;
        and.b32 pos, $5, 2;
        setp.eq.u32 ok, pos, 0;
        @ok bra NO_HINT;
        ld.shared.u16 pos, [i];
        ld.shared.u16 stop, [i+2];
        setp.lt.and.u32 ok, pos, stop, !skip_hint;
        and.b32 pos, pos, -8;
        mad.wide.u32 ptr, pos, 2, payload;
        add.u64 ptr, ptr, stride;
        @ok prefetch.global.L2 [ptr];
    NO_HINT:
        setp.ne.u32 ok, $5, 1;
        @ok bra.uni VECTOR;
        ld.shared.u16 lo, [here];
        ld.shared.u16 last, [here+2];
        mov.u32 here, i;
        sub.u32 left, last, lo;
        mad.wide.u32 ptr, lo, 2, payload;
    SHORT:
        {short_loads}
        {short_count}
        setp.le.u32 ok, left, 4;
        @ok bra DONE;
        sub.u32 left, left, 4;
        add.u64 ptr, ptr, 8;
        bra SHORT;
    VECTOR:
        shl.b32 pos, lane, 1;
        sub.u32 pos, here, pos;
        ld.shared.u32 lo, [pos];
        ld.shared.u32 hi, [pos+4];
        ld.shared.u16 last, [pos+8];
        mov.u32 here, i;
        shr.u32 mid, lo, 16;
        and.b32 lo, lo, 65535;
        shr.u32 mid2, hi, 16;
        and.b32 hi, hi, 65535;
        and.b32 i, $5, 1;
        setp.eq.u32 ok, i, 0;
        @ok mov.u32 mid2, hi;
        @ok mov.u32 last, hi;
        selp.u32 step, 64, 32, wide;
        selp.u32 i, 7, 3, wide;
        and.b32 i, tid, i;
        and.b32 pos, lo, -8;
        mad.lo.u32 pos, i, 8, pos;
        sub.u32 span, last, lo;
        setp.ge.u32 ok, pos, last;
        setp.eq.or.u32 ok, span, 0, ok;
        @ok bra DONE;
    MORE:
        {loads}
        mad.wide.u32 ptr, pos, 2, payload;
        add.u32 i, pos, 96;
        setp.lt.u32 ok, i, last;
        @ok prefetch.global.L2 [ptr+192];
        add.u32 i, pos, 160;
        setp.lt.u32 ok, i, last;
        @ok prefetch.global.L2 [ptr+320];
        {count}
        bra MORE;
    DONE:
        bar.warp.sync -1;
        add.u64 payload, payload, stride;
        add.u32 row, row, rows;
        setp.lt.u32 ok, row, $4;
        @ok bra BATCH;
        cp.async.wait_group 0;
        mov.u32 $0, 0;
    }}"""

@gluon.jit
def _repair(sm, X, Tiles, tiles, b, packed, Src, Y, m, base):
    if packed:
        total = _recount(sm, Tiles, tiles, b, Y, m, base)
    else:
        _clear(sm)
        for p in range(0, m, 4096):
            i = p + _idx(4096)
            key = gl.load(Src + i, i < m, 0)
            _sum_into(sm + (key & 131068), (i < m).to(gl.int32) << ((key & 3) * 8))
        gl.barrier()
        total = gl.inline_asm_elementwise(_expand_ptx(False), "=r,r,l,r,r", [sm, Y, base, m],
                                           gl.int32, is_pure=False, pack=1)
        gl.barrier()
    if total != m:
        if packed:
            _collect(X, Tiles, tiles, b, Src, True)
        start = 0
        for q in range(4):
            _clear(sm)
            for p in range(0, m, 2048):
                i = p + _idx(2048)
                k = gl.load(Src + i, i < m, 0)
                take = (i < m) & (((k >> 15) & 3) == q)
                _sum_into(sm + 4 * (k & 32767), take.to(gl.int32))
            gl.barrier()
            for block in range(0, 32768, 2048):
                word = sm + 4 * (block + _idx(2048, 2))
                counts = _read(word)
                _write(word, start + _scan(counts) - counts)
                start += gl.sum(counts, 0)
            gl.barrier()
            for p in range(0, m, 2048):
                i = p + _idx(2048)
                k = gl.load(Src + i, i < m, 0)
                take = (i < m) & (((k >> 15) & 3) == q)
                dest = _inc(sm + 4 * (k & 32767), take.to(gl.int32))
                gl.store(Y + dest, _flip(base | (k & 131071)), take)
            gl.barrier()

@gluon.jit
def _expand(sm, Y, base, m, small):
    if small:
        total = gl.inline_asm_elementwise(_expand_ptx(True, True), "=r,r,l,r,r", [sm, Y, base, m],
                                         gl.int32, is_pure=False, pack=1)
    else:
        total = gl.inline_asm_elementwise(_expand_ptx(True), "=r,r,l,r,r", [sm, Y, base, m],
                                         gl.int32, is_pure=False, pack=1)
    return total

@gluon.jit
def _dense(sm, Tiles, tiles, b, Y, Runs, flags):
    a = gl.load(Runs + 69632 + b)
    m = gl.load(Runs + 104448 + b)
    base = gl.load(Runs + 139264 + b)
    gl.inline_asm_elementwise("""{
        .reg .pred lead;
        .reg .u32 i;
        mov.u32 i, %tid.x;
        setp.eq.u32 lead, i, 0;
        @lead st.shared.v4.u32 [$1+163968], {$2,$3,$4,$5};
        mov.u32 $0, 0;
    }""", "=r,r,r,r,r,r", [sm, b | ((flags & 1) << 16), a, m, base], gl.int32, is_pure=False, pack=1)
    _clear(sm)
    gl.inline_asm_elementwise(_gather_ptx(), "=r,r,l,r,r,r",
                              [sm, Tiles, b, tiles, flags], gl.int32, is_pure=False, pack=1)
    gl.barrier()
    retry = 0
    task = _read(sm + 163968)
    length = _read(sm + 163976)
    fit: gl.constexpr = 32 * 32 * 8 * 3
    if task >= 65536:
        j = task & 65535
        m2 = gl.load(Runs + 104449 + j)
        base2 = ((gl.load(Runs + 139265 + j) & 32767) - 16384) << 17
        upper = Y + _read(sm + 163972) + length
        small = length + m2 <= fit
        n2 = _expand(sm + 65536, upper, base2, m2, small)
        gl.barrier()
        retry = (n2 != m2).to(gl.int32) << 1
    else:
        small = length <= fit
    dst = Y + _read(sm + 163972)
    start = ((_read(sm + 163980) & 32767) - 16384) << 17
    total = _expand(sm, dst, start, length, small)
    gl.barrier()
    return retry | (total != length).to(gl.int32)

@gluon.jit
def _classify(Counts, Cells, nb, b, tiles):
    valid = b < nb
    meta = gl.load(Cells + b, valid, 0)
    m = gl.where(valid, gl.load(Counts + 2 * b) + gl.load(Counts + 2 * b + 1), 0)
    other = b ^ 1
    neighbor = gl.load(Cells + other, other < nb, 0)
    length = gl.load(Counts + 2 * other) + gl.load(Counts + 2 * other + 1)
    pair = (meta >= 65536) & (neighbor >= 65536) & (length > 0) & (m > 0)
    merge = valid & (other < nb) & (meta < 65536) & (neighbor < 65536) & (length > 0) & (m > 0) & (m <= 4096) & (length <= 4096)
    pair = pair | merge
    split = (m > 4096) & (meta < 65536)
    active = (m > 0) & ~split & (~pair | ((b & 1) == 0))
    keys = m + gl.where(pair, length, 0)
    sparse = active & (meta < 65536)
    dense = active & ~sparse
    hint = (meta >= 65536) & (keys > 32 * 32 * 8 * 3)
    wide = pair & (keys > tiles * 4 * 4 * 8)
    flags = pair.to(gl.int32) | (hint.to(gl.int32) << 1) | (wide.to(gl.int32) << 2)
    big = dense & (flags >= 2)
    order = dense.to(gl.int32) + (big.to(gl.int32) << 11) + ((dense & wide).to(gl.int32) << 22)
    return m, order, meta, flags, split, active, big, sparse.to(gl.int32)

@gluon.jit
def _offsets(C, Work, tiles):
    Counts = C + 512
    Flags = C + 4608
    Cells = Work + 2080
    Runs = Work + 4132
    nb = gl.load(Flags)
    b = _idx(2048, 2)
    valid = b < nb
    m, order, meta, flags, split, active, big, sparse = _classify(Counts, Cells, nb, b, tiles)
    a = _scan(m) - m
    rank = _scan(order)
    count = gl.sum(order, 0)
    src = gl.where(meta >= 65536, ~a, a)
    meta = meta & 65535
    r = gl.atomic_add(Flags + 4 + b * 0, gl.full_like(b, 1), split, sem="relaxed")
    gl.store(Runs + 174080 + r, b, split)
    nw = (count >> 22) & 1023
    nh = ((count >> 11) & 2047) - nw
    w = (rank >> 22) & 1023
    h = ((rank >> 11) & 2047) - w
    jw = w - 1 + gl.minimum(nh, ((w - 1) * 3) // 2)
    jh = h - 1 + gl.minimum(nw, (h * 2 + 2) // 3)
    j = gl.where(big, gl.where(flags >= 4, jw, jh), nw + nh + (rank & 2047) - w - h - 1)
    sp = _scan(sparse) - 1
    ns = gl.sum(sparse, 0)
    js = sp + gl.minimum(count & 2047, (sp + 1) * 2)
    j = gl.where(sparse != 0, js, j + gl.minimum(ns, j // 2))
    gl.store(Runs + b, src, valid)
    gl.store(Runs + 34816 + j, b | (flags << 16) | (sparse << 19), active)
    gl.store(Runs + 69632 + b, a, valid)
    grouped = (sparse != 0) & ((flags & 1) != 0)
    extra = gl.load(Counts + 2 * b + 2, grouped, 0) + gl.load(Counts + 2 * b + 3, grouped, 0)
    gl.store(Runs + 104448 + b, m + extra, valid)
    gl.store(Runs + 139264 + b, meta, valid)
    gl.store(Flags + 5, count & 2047)
    gl.store(Flags + 3, (count & 2047) + ns)

@gluon.jit
def _refine(X, State, Work, off, off2, tiles, Pool):
    X = X.to(gl.pointer_type(gl.int32))
    Tiles = Work + off
    Tmp = Work + off2
    Flags = State + 4608
    Runs = Work + 4132
    sm = gl.inline_asm_elementwise(".shared .align 128 .b8 subcounts[4096]; mov.u32 $0, subcounts;",
                                   "=r,r", [Pool], gl.int32, is_pure=False, pack=1)
    pid = gl.program_id(0)
    i = _idx(8192)
    t = _idx(1024)
    for r in range(pid, gl.load(Flags + 4), gl.num_programs(0)):
        b = gl.load(Runs + 174080 + r)
        m = gl.load(Runs + 104448 + b)
        meta = gl.load(Runs + 139264 + b)
        cell = meta & 32767
        a = gl.load(Runs + 69632 + b)
        Src = Tmp + gl.load(Runs + b)
        _collect(X, Tiles, tiles, b, Src, False)
        Aux = Tmp + Pool + a
        _write(sm + 4 * t, 0)
        gl.barrier()
        for p in range(0, m, 8192):
            k = gl.load(Src + p + i, p + i < m, 0)
            _sum_into(sm + 4 * ((k >> 17) & 63), (p + i < m).to(gl.int32))
        gl.barrier()
        cnt = _read(sm + 4 * t)
        start = _scan(cnt) - cnt
        _write(sm + 4 * t, start)
        gl.barrier()
        for p in range(0, m, 8192):
            k = gl.load(Src + p + i, p + i < m, 0)
            pos = _inc(sm + 4 * ((k >> 17) & 63), (p + i < m).to(gl.int32))
            gl.store(Aux + pos, k, p + i < m)
        gl.barrier()
        active = cnt > 0
        slot = 2048 + (cell & -64) + t
        job = gl.atomic_add(Flags + 3 + t * 0, gl.full_like(t, 1), active, sem="relaxed")
        gl.store(Runs + 34816 + job, slot | 524288, active)
        gl.store(Runs + slot, Pool + a + start, active)
        gl.store(Runs + 69632 + slot, a + start, active)
        gl.store(Runs + 104448 + slot, cnt, active)
        gl.store(Runs + 139264 + slot, slot - 2048, active)

@gluon.jit
def _ptr(addr):
    p = gl.inline_asm_elementwise("ld.shared.u64 $0, [$1];", "=l,r", [addr], gl.uint64, is_pure=False, pack=1)
    return p.to(gl.pointer_type(gl.int32))

@gluon.jit
def _finish(X, State, Work, Y, off, off2, tiles):
    X = X.to(gl.pointer_type(gl.int32))
    Y = Y.to(gl.pointer_type(gl.int32))
    Tiles = Work + off
    Tmp = Work + off2
    Flags = State + 4608
    Runs = Work + 4132
    pid = gl.program_id(0)
    buf, sm = _arena(164096)
    nb = gl.load(Flags + 3)
    gl.inline_asm_elementwise("""{
        .reg .u32 t;
        .reg .pred p;
        mov.u32 t, %tid.x;
        setp.eq.u32 p, t, 0;
        @p st.shared.u32 [$1+164000], $2;
        @p st.shared.u64 [$1+164008], $3;
        @p st.shared.u64 [$1+164016], $4;
        @p st.shared.u64 [$1+164024], $5;
        @p st.shared.u64 [$1+164032], $6;
        @p st.shared.u64 [$1+164040], $7;
        @p st.shared.u64 [$1+164048], $8;
        mov.u32 $0, 0;
    }""", "=r,r,r,l,l,l,l,l,l", [sm, nb, X, Tmp, Flags, Work, Tiles, Y], gl.int32, is_pure=False, pack=1)
    gl.barrier()
    job = pid
    while job < _read(sm + 164000):
        task = gl.load(Runs + 34816 + job)
        b = task & 65535
        if task < 524288:
            flags = task >> 16
            retry = _dense(sm, _ptr(sm + 164040), tiles, b, _ptr(sm + 164048), Runs, flags)
            if retry != 0:
                first = _read(sm + 163968) & 65535
                for side in range(2):
                    if (retry & (1 << side)) != 0:
                        j = first + side
                        q = gl.atomic_add(_ptr(sm + 164024) + 8, 1, sem="relaxed")
                        gl.store(_ptr(sm + 164032) + 180288 + q, j)
                        if q < 8:
                            h = _ptr(sm + 164032) + 182336 + q * 131328
                            gl.inline_asm_elementwise("""{
                                .reg .u32 i;
                                .reg .u64 p;
                                .reg .pred more;
                                mov.u32 i, %tid.x;
                                mad.wide.u32 p, i, 16, $1;
                            AGAIN:
                                st.global.v4.u32 [p], {0,0,0,0};
                                add.u64 p, p, 16384;
                                add.u32 i, i, 1024;
                                setp.lt.u32 more, i, 32768;
                                @more bra AGAIN;
                                setp.lt.u32 more, i, 32832;
                                @more st.global.v4.u32 [p], {0,0,0,0};
                                mov.u32 $0, 0;
                            }""", "=r,l", [h], gl.int32, is_pure=False, pack=1)
        else:
            cache = sm + 81920
            if b < 2048:
                _gather(cache, _ptr(sm + 164008), _ptr(sm + 164040), tiles, b, 1 + ((task >> 16) & 1))
            gl.inline_asm_elementwise("cp.async.wait_group 0; mov.u32 $0, 0;", "=r", [], gl.int32, is_pure=False, pack=1)
            gl.barrier()
            dst = _ptr(sm + 164048)
            pool = _ptr(sm + 164016)
            src = gl.load(Runs + b)
            a = gl.load(Runs + 69632 + b)
            m = gl.load(Runs + 104448 + b)
            base = ((gl.load(Runs + 139264 + b) & 32767) - 16384) << 17
            if (m > 4096) & (b >= 2048):
                _repair(sm, _ptr(sm + 164008), _ptr(sm + 164040), tiles, b, False, pool + src, dst + a, m, base)
            elif m <= 32:
                i = _idx(1024)
                x = _keys(pool + src, cache, b < 2048, i, m)
                gl.store(dst + a + i, _flip(_warp_order(x, False)), i < m)
            else:
                _sparse(sm, pool + src, dst + a, m, base, cache, b < 2048)
        gl.barrier()
        job = gl.num_programs(0) + gl.atomic_add(_ptr(sm + 164024) + 2, 1, sem="relaxed")
    buf._keep_alive()


@gluon.jit
def _count_retry(State, Work, off, tiles, X, off2, Y):
    X = X.to(gl.pointer_type(gl.int32))
    Y = Y.to(gl.pointer_type(gl.int32))
    Tiles = Work + off
    Tmp = Work + off2
    pid = gl.program_id(0)
    n = gl.load(State + 4616)
    buf, sm = _arena(164096)
    i = _idx(1024)
    for q in range(gl.minimum(n, 8)):
        b = gl.load(Work + 180288 + q)
        h = Work + 182336 + q * 131328
        _write(sm + i * 4, 0)
        gl.barrier()
        for p in range(pid * 32, tiles, gl.num_programs(0) * 32):
            t = p + (i >> 5)
            lo, mid, hi = _runs(Tiles, b, t, tiles)
            for r in range(0, gl.max(hi - lo, 0), 128):
                pos = lo + r + (i & 31)
                for k in gl.static_range(4):
                    at = pos + k * 32
                    take = at < hi
                    word = gl.load(Tiles + t * 18432 + 2048 + (at >> 1), take, 0)
                    key = ((word >> ((at & 1) << 4)) & 65535) | ((at >= mid).to(gl.int32) << 16)
                    gl.atomic_add(h + key, gl.full_like(key, 1), take, sem="relaxed")
                    _sum_into(sm + ((key >> 7) & 1020), take.to(gl.int32))
        gl.barrier()
        v = _read(sm + i * 4)
        gl.atomic_add(h + 131072 + i, v, (i < 256) & (v > 0), sem="relaxed")
        gl.barrier()
    Runs = Work + 4132
    for q in range(8 + pid, n, gl.num_programs(0)):
        b = gl.load(Work + 180288 + q)
        a = gl.load(Runs + 69632 + b)
        m = gl.load(Runs + 104448 + b)
        base = ((gl.load(Runs + 139264 + b) & 32767) - 16384) << 17
        _repair(sm, X, Tiles, tiles, b, True, Tmp + a, Y + a, m, base)
        gl.barrier()
    buf._keep_alive()

@gluon.jit
def _emit_retry(State, Work, Y):
    Y = Y.to(gl.pointer_type(gl.int32))
    pid = gl.program_id(0)
    n = gl.load(State + 4616)
    Runs = Work + 4132
    i = _idx(512)
    for q in range(gl.minimum(n, 8)):
        b = gl.load(Work + 180288 + q)
        h = Work + 182336 + q * 131328
        a = gl.load(Runs + 69632 + b)
        base = ((gl.load(Runs + 139264 + b) & 32767) - 16384) << 17
        cnt = gl.load(h + pid * 512 + i)
        start = a + gl.sum(gl.load(h + 131072 + i, i < pid, 0), 0)
        out = start + _scan(cnt) - cnt
        key = _flip(base | (pid << 9) | i)
        top = gl.max(cnt, 0)
        for k in range(gl.minimum(top, 32)):
            gl.store(Y + out + k, key, k < cnt)
        if top > 32:
            j = gl.min(gl.where(cnt > 32, i, 512), 0)
            while j < 512:
                length = gl.sum(gl.where(i == j, cnt, 0), 0)
                dst = gl.sum(gl.where(i == j, out, 0), 0)
                for k in range(32, length, 512):
                    gl.store(Y + dst + k + i, _flip(base | (pid << 9) | j), k + i < length)
                j = gl.min(gl.where((cnt > 32) & (i > j), i, 512), 0)

def custom_kernel(data):
    x, out = data
    n = x.numel()
    if n <= 4096:
        block = max(128, triton.next_power_of_2(n))
        _small[(1,)](x, out, n, block, num_warps=min(16, block // 32))
        return out
    device = x.device
    samples = ((n + 8191) // 8192) * 32
    tiles = (n + 32767) // 32768
    cut = (tiles // 108 - 1) * 108 * 32768 if tiles % 108 and tiles > 1 * 108 else n
    aligned = n % 4 == 0 and x.data_ptr() % 16 == 0
    state = torch.zeros(4608 + 10, dtype=torch.int32, device=device)
    off = (182336 + 131328 * 8 + 127) & -128
    off2 = off + tiles * 18432
    work = torch.empty(off2 + 2 * n, dtype=torch.int32, device=device)
    _sample[((samples + 4095) // 4096,)](x, state, work, n, 256, 4096, num_warps=16)
    _distribute[(min(108, tiles),)](x, work, n, off, state, cut, 32768, aligned, num_warps=32)
    _refine[(108,)](x, state, work, off, off2, tiles, n, num_warps=32)
    _finish[(108,)](x, state, work, out, off, off2, tiles, num_warps=32)
    _count_retry[(108,)](state, work, off, tiles, x, off2, out, num_warps=32)
    _emit_retry[(256,)](state, work, out, num_warps=16)
    return out
