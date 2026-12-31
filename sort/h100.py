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
def _release():
    gl.inline_asm_elementwise("griddepcontrol.launch_dependents; mov.u32 $0, 0;", "=r,r",
                              [gl.program_id(0)], gl.int32, is_pure=False, pack=1)


@gluon.jit
def _wait_grid():
    gl.inline_asm_elementwise("griddepcontrol.wait; mov.u32 $0, 0;", "=r,r",
                              [gl.program_id(0)], gl.int32, is_pure=False, pack=1)


@gluon.jit
def _sample(X, C, Work, n, STEP: gl.constexpr, TILE: gl.constexpr):
    _release()
    _wait_grid()
    X = X.to(gl.pointer_type(gl.int32))
    pid = gl.program_id(0)
    buf, sm = _arena(131072)
    _clear(sm)
    j = pid * TILE + _idx(TILE, 4)
    i = (j & -32) * STEP + (j & 31)
    k = _flip(gl.load(X + i, i < n, 0))
    _sum_into(sm + 4 * ((k >> 17) + 16384), (i < n).to(gl.int32))
    gl.barrier()
    c = _idx(32768, 4)
    cnt = _read(sm + 4 * c)
    gl.atomic_add(C + c, cnt, cnt != 0, sem="relaxed")
    L: gl.constexpr = gl.BlockedLayout([1], [32], [16], [0])
    mass = gl.convert_layout(gl.sum(gl.reshape(cnt, (512, 64)), 1), L)
    gl.atomic_add(C + 36869 + _idx(512), mass, mass != 0, sem="relaxed")
    gl.barrier()
    last = gl.atomic_add(C + 36865, 1, sem="acq_rel")
    if last == gl.num_programs(0) - 1:
        _plan(C, Work)
        gl.barrier()
        _rank_plan(C, Work)
    buf._keep_alive()


@gluon.jit
def _shift(mass):
    scaled = (mass + (mass >> 2)) | 16
    zeros = gl.inline_asm_elementwise("clz.b32 $0, $1;", "=r,r", [scaled], gl.int32, is_pure=True, pack=1)
    return gl.maximum(0, zeros - 21)


@gluon.jit
def _plan(State, Work):
    Table = Work.to(gl.pointer_type(gl.int16))
    Cells = Work + 2080
    i = _idx(512)
    mass = gl.load(State + 36869 + i)
    score = (mass << 9) | i
    neg = gl.max(gl.where(i < 256, score, 0), 0) & 511
    pos = gl.max(gl.where(i >= 256, score, 0), 0) & 511
    left = gl.minimum(29, gl.maximum(0, (neg >> 3) - 1))
    right = gl.minimum(61, gl.maximum(32, (pos >> 3) - 1))
    gl.store(Work + 4130, 16384 - left * 512)
    gl.store(Work + 4131, 16384 - right * 512)
    region = i >> 3
    distance = region - gl.where(i < 256, left, right)
    fine = (distance >= 0) & (distance < 3)
    shift = _shift(mass)
    width = gl.where(fine, 64 >> shift, ((i & 7) == 0).to(gl.int32))
    wide = gl.sum(width, 0) >= 2048
    width = gl.where(wide, gl.minimum(width, 16), width)
    shift = gl.maximum(shift, gl.where(wide, 2, 0))
    first = _scan(width) - width
    gl.store(Table + 3072 + region, (2 * first).to(gl.int16), (i & 7) == 0)
    gl.store(Cells + first, 32768 + i * 64, ~fine & ((i & 7) == 0))
    coarse = first - ((i & 7) != 0).to(gl.int32)
    gl.atomic_add(State + 37381 + coarse, mass, ~fine & (mass != 0), sem="relaxed")
    nb = gl.sum(width, 0)
    gl.store(Cells + nb, 32768)
    gl.store(State + 36864, nb)
    S: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    codes = gl.allocate_shared_memory(gl.int32, [512], S, (first << 4) | shift)
    j = _idx(4096)
    c = gl.where(j < 1536, left * 512 + j, right * 512 + j - 1536)
    code = codes.gather((c >> 6) & 511, 0)
    bits = code & 7
    b = (code >> 4) + ((c & 63) >> bits)
    head = (c & ((1 << bits) - 1)) == 0
    v = gl.load(State + c, j < 3072, 0)
    gl.atomic_add(State + 37381 + b, v, (bits != 0) & (v != 0), sem="relaxed")
    gl.store(Table + j, (2 * b + (bits == 0).to(gl.int32)).to(gl.int16), j < 3072)
    gl.store(Cells + b, c | gl.where(bits == 0, 65536, 32768), head & (j < 3072))


@gluon.jit
def _rank_plan(State, Work):
    b = _idx(2048, 2)
    valid = b < gl.load(State + 36864)
    sparse = valid & (gl.load(Work + 2080 + b, valid, 0) < 65536)
    count = gl.where(sparse, gl.load(State + 37381 + b), -1)
    cut = 0
    if gl.sum((count > 0).to(gl.int32), 0) >= 256:
        for k in range(15):
            probe = cut | (16384 >> k)
            above = gl.sum((count >= probe).to(gl.int32), 0)
            cut = gl.where(above >= 256, probe, cut)
    higher = gl.sum((count > cut).to(gl.int32), 0)
    take = (count > cut) | ((count == cut) & (_scan((count == cut).to(gl.int32)) <= 256 - higher))
    slot = _scan(take.to(gl.int32)) - 1
    Table = Work.to(gl.pointer_type(gl.int16))
    gl.store(Table + 3136 + slot, (2 * b).to(gl.int16), take)
    gl.store(Table + 3136 + b, 4094, (b >= gl.sum(take.to(gl.int32), 0)) & (b < 256))
    S: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    codes = gl.allocate_shared_memory(gl.int32, [2048], S, gl.where(take, 4096 + slot * 2, 0))
    j = _idx(4096, 4)
    tag = gl.load(Table + j, j < 3136, 0).to(gl.int32)
    code = codes.gather(tag >> 1, 0)
    gl.store(Table + j, gl.where(code != 0, code, tag).to(gl.int16), j < 3136)


@gluon.jit
def _bulk(sm, bar, X, p, n, TILE: gl.constexpr):
    size = gl.minimum(n - p, TILE) * 4
    gl.inline_asm_elementwise("""{
        .reg .u32 t;
        .reg .pred lead;
        .reg .u64 pol;
        mov.u32 t, %tid.x;
        setp.eq.u32 lead, t, 0;
        createpolicy.fractional.L2::evict_first.b64 pol, 1.0;
        @lead mbarrier.arrive.expect_tx.shared::cta.b64 _, [$4], $3;
        @lead cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [$1], [$2], $3, [$4], pol;
        mov.u32 $0, 0;
    }""", "=r,r,l,r,r", [sm, X + p, size, bar], gl.int32, is_pure=False, pack=1)


@gluon.jit
def _wait(bar, phase):
    gl.inline_asm_elementwise("""{
        .reg .u32 t;
        .reg .pred ok;
        mov.u32 t, %tid.x;
        setp.ne.u32 ok, t, 0;
        @ok bra READY;
        .reg .u64 limit, now;
        mov.u64 limit, %globaltimer;
        add.u64 limit, limit, 1000000000;
    POLL:
        mbarrier.try_wait.parity.shared::cta.b64 ok, [$1], $2;
        @ok bra READY;
        mov.u64 now, %globaltimer;
        setp.ge.u64 ok, now, limit;
        @ok trap;
        bra POLL;
    READY:
        mov.u32 $0, 0;
    }""", "=r,r,r", [bar, phase], gl.int32, is_pure=False, pack=1)


@gluon.constexpr_function
def _directory_ptx():
    scan = "\n".join(f"shfl.sync.up.b32 z|ok, x, {k}, 0, -1; @ok add.u32 x, x, z;" for k in (1, 2, 4, 8, 16))
    return f"""{{
        .reg .u32 tid,ptr,loc,lane,w,sums,c0,c1,c2,c3,x,z,p,q,r,t;
        .reg .pred ok;
        mov.u32 tid, %tid.x;
        and.b32 lane, tid, 31;
        shr.u32 w, tid, 5;
        mad.lo.u32 ptr, tid, 16, $2;
        ld.shared.v4.u32 {{c0,c1,c2,c3}}, [ptr];
        add.u32 $0, c0, c1;
        add.u32 $1, c2, c3;
        add.u32 x, $0, $1;
        {scan}
        add.u32 sums, $2, 23184;
        mad.lo.u32 loc, w, 4, sums;
        setp.eq.u32 ok, lane, 31;
        @ok st.shared.u32 [loc], x;
        sub.u32 t, x, c3;
        bar.sync 0;
        mad.lo.u32 loc, lane, 4, sums;
        ld.shared.u32 x, [loc];
        setp.lt.u32 ok, lane, w;
        selp.u32 x, x, 0, ok;
        redux.sync.add.u32 x, x, -1;
        add.u32 t, t, x;
        sub.u32 r, t, c2;
        sub.u32 q, r, c1;
        sub.u32 p, q, c0;
        st.shared.v4.u32 [ptr], {{p,q,r,t}};
        add.u32 loc, $2, -73728;
        mad.lo.u32 loc, tid, 8, loc;
        mad.lo.u32 x, q, 65536, p;
        mad.lo.u32 z, t, 65536, r;
        st.shared.v2.u32 [loc], {{x,z}};
    }}"""


@gluon.constexpr_function
def _tag(tail):
    code = """{
            .reg .u32 c, tag, addr, lo, v, band, bias;
            .reg .pred hot, minus, packed, pad;
            shr.u32 band, $1, 26;
            xor.b32 band, band, 3104;
            shr.s32 c, $1, 17;
            setp.lt.s32 minus, c, 0;
            selp.u32 bias, $7, $8, minus;
            add.u32 v, c, bias;
            setp.lt.u32 hot, v, 1536;
            @!minus add.u32 v, v, 1536;
            selp.u32 v, v, band, hot;
            mad.lo.u32 addr, v, 2, $2;
            ld.shared.u16 tag, [addr];
            .reg .u32 rank, slot, rec;
            .reg .u64 ptr;
            setp.ge.s32 pad, $3, $4;
            setp.ge.or.u32 packed, tag, 8192, pad;
            @!packed bra SPARSE;
            shr.u32 v, $1, 14;
            or.b32 v, v, -5;
            and.b32 addr, tag, v;
            @pad add.u32 addr, $5, -180228;
            red.shared.add.u32 [addr+196608], 1;
            mov.u32 lo, $1;
            bra SAVED;
        SPARSE:
            setp.ge.u32 hot, tag, 4096;
            sub.u32 lo, tag, 4096;
            add.u32 addr, lo, $2;
            @hot ld.shared.u16 tag, [addr+6272];
            mad.lo.u32 addr, tag, 4, $5;
            atom.shared.add.u32 rank, [addr], 1;
            setp.lt.and.u32 hot, rank, 4, hot;
            mad.lo.u32 slot, lo, 2, rank;
            mad.lo.u32 v, slot, 4, $5;
            mov.u32 lo, 0;
            @hot st.shared.u32 [v+23504], $1;
            @hot bra SAVED;
            atom.shared.add.u32 slot, [$5+23176], 1;
            mad.lo.u32 rec, tag, 65536, rank;
            setp.lt.u32 hot, slot, 24;
            mad.lo.u32 v, slot, 8, $5;
            @hot st.shared.v2.u32 [v+23312], {$1,rec};
            @hot bra SAVED;
            mad.wide.u32 ptr, slot, 8, $6;
            st.global.v2.u32 [ptr], {$1,rec};
        SAVED:
            prmt.b32 $0, lo, addr, 0x5410;
        }"""
    if tail:
        return code
    return code.replace("setp.ge.s32 pad, $3, $4;", "").replace("setp.ge.or.u32 packed, tag, 8192, pad;", "setp.ge.u32 packed, tag, 8192;").replace("@pad add.u32 addr, $5, -180228;", "")


@gluon.jit
def _piece(X, Tiles, Side, Tmp, Zero, n, full, chunk, tiles, root, bar, sm, table, left, right,
           sums, phase, tile, p, length, TILE: gl.constexpr, WIDTH: gl.constexpr, BATCH: gl.constexpr,
           STRIDE: gl.constexpr, ALIGNED: gl.constexpr, TAIL: gl.constexpr):
    bins = _idx(4096, 4)
    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    _write(sm + 4 * bins, 0)
    gl.inline_asm_elementwise("""{
        .reg .u32 t;
        .reg .pred p;
        mov.u32 t, %tid.x;
        setp.eq.u32 p, t, 0;
        @p st.shared.u32 [$1+227976], $2;
        mov.u32 $0, 0;
    }""", "=r,r,r", [root, Zero], gl.int32, is_pure=False, pack=1)
    if ALIGNED:
        _wait(bar, phase)
        gl.inline_asm_elementwise("fence.proxy.async.shared::cta; mov.u32 $0, 0;", "=r", [], gl.int32, is_pure=False, pack=1)
    gl.barrier()
    batches = ()
    for group in gl.static_range(WIDTH // BATCH):
        i = group * BATCH + _idx(BATCH)
        if ALIGNED:
            pos = gl.where(i < length, i, 0) if TAIL else i
            k = _flip(_read(root + 4 * pos))
        else:
            k = _flip(gl.load(X + p + i, i < length, 0))
        tagged = gl.inline_asm_elementwise(_tag(TAIL), "=r,r,r,r,r,r,l,r,r", [k, table, i, length, sm, Tmp + 2 * p, left, right], gl.int32, is_pure=False, pack=1)
        batches += (tagged,)
    gl.inline_asm_elementwise("cp.async.bulk.wait_group 0; fence.proxy.async.shared::cta; mov.u32 $0, 0;",
                              "=r", [], gl.int32, is_pure=False, pack=1)
    gl.barrier()
    if ALIGNED and not TAIL:
        nxt = tile + grid
        if nxt < full:
            _bulk(root, bar, X, nxt * TILE, n, TILE)
        elif nxt < tiles:
            start = full * TILE + pid * chunk
            _bulk(root, bar, X, start, gl.minimum(n, start + chunk), TILE)
    sums += gl.inline_asm_elementwise(_directory_ptx(), "=r,=r,r,r", [sm + sums * 0],
                                      gl.int32, is_pure=False, pack=2)
    gl.barrier()
    gl.inline_asm_elementwise("""{
        .reg .u32 t,limit,a,key,rec,tag,rank;
        .reg .u64 ptr;
        .reg .pred done,inbuf;
        mov.u32 t, %tid.x;
        ld.shared.u32 limit, [$1+227976];
        .reg .u32 b,r,pos,lo,hi;
        shr.u32 b, t, 2;
        and.b32 r, t, 3;
        mad.lo.u32 a, b, 2, $1;
        ld.shared.u16 b, [a+227456];
        mad.lo.u32 a, b, 2, $1;
        ld.shared.u32 rec, [a+131072];
        and.b32 lo, rec, 65535;
        shr.u32 hi, rec, 16;
        add.u32 pos, lo, r;
        setp.lt.u32 inbuf, pos, hi;
        mad.lo.u32 a, t, 4, $1;
        @inbuf ld.shared.u32 key, [a+228304];
        @inbuf mad.wide.u32 ptr, pos, 4, $3;
        @inbuf st.global.u32 [ptr], key;
    LOOP:
        setp.ge.u32 done, t, limit;
        @done bra FIN;
        setp.lt.u32 inbuf, t, 24;
        mad.lo.u32 a, t, 8, $1;
        @inbuf ld.shared.v2.u32 {key,rec}, [a+228112];
        @!inbuf mad.wide.u32 ptr, t, 8, $2;
        @!inbuf ld.global.v2.u32 {key,rec}, [ptr];
        shr.u32 tag, rec, 16;
        mad.lo.u32 a, tag, 2, $1;
        ld.shared.u16 rank, [a+131072];
        add.u32 rank, rec, rank;
        and.b32 rank, rank, 65535;
        mad.wide.u32 ptr, rank, 4, $3;
        st.global.u32 [ptr], key;
        add.u32 t, t, 1024;
        bra LOOP;
    FIN:
        mov.u32 $0, 0;
    }""", "=r,r,l,l", [root, Tmp + 2 * p, Side + tile * 32800], gl.int32, is_pure=False, pack=1)
    for group in gl.static_range(WIDTH // BATCH):
        gl.inline_asm_elementwise("""{
            .reg .u32 a, r;
            shr.u32 a, $1, 16;
            atom.shared.add.u32 r, [a+196608], 1;
            mad.lo.u32 a, r, 2, $2;
            st.shared.u16 [a+139264], $1;
            mov.u32 $0, 0;
        }""", "=r,r,r", [batches[group], root], gl.int32, is_pure=False, pack=1)
    gl.inline_asm_elementwise("""{
        .reg .pred lead;
        .reg .u32 t;
        fence.proxy.async.shared::cta;
        bar.sync 0;
        mov.u32 t, %tid.x;
        setp.eq.u32 lead, t, 0;
        mov.u32 t, $3;
        @lead cp.async.bulk.global.shared::cta.bulk_group [$1], [$2], t;
        cp.async.bulk.commit_group;
        mov.u32 $0, 0;
    }""", "=r,l,r,r", [Tiles + tile * STRIDE, root + 131072, 8192 + WIDTH * 2], gl.int32, is_pure=False, pack=1)
    return sums


@gluon.jit
def _distribute(X, Work, n, Tiles, Counts, Side, Tmp, Zero, full, chunk, tiles, CAP: gl.constexpr, TILE: gl.constexpr, BATCH: gl.constexpr, STRIDE: gl.constexpr, ALIGNED: gl.constexpr):
    _release()
    X = X.to(gl.pointer_type(gl.int32))
    Table = Work.to(gl.pointer_type(gl.int16))
    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    buf, root = _arena(232400)
    bar = root + 227968
    sm = root + 204800
    if ALIGNED:
        gl.inline_asm_elementwise("""{
            .reg .u32 t;
            .reg .pred lead;
            mov.u32 t, %tid.x;
            setp.eq.u32 lead, t, 0;
            @lead mbarrier.init.shared::cta.b64 [$1], 1;
            @lead fence.proxy.async.shared::cta;
            mov.u32 $0, 0;
        }""", "=r,r", [bar], gl.int32, is_pure=False, pack=1)
        if full > 0:
            _bulk(root, bar, X, pid * TILE, n, TILE)
        else:
            _bulk(root, bar, X, pid * chunk, gl.minimum(n, (pid + 1) * chunk), TILE)
    _wait_grid()
    bins = _idx(2048, 2)
    table = root + 221184
    left = gl.load(Work + 4130)
    right = gl.load(Work + 4131)
    z = _idx(4096)
    tags = gl.load(Table + z, z < 3392, 0).to(gl.int32)
    tags = gl.where((tags & 1) != 0, sm - 196608 + 4 * tags, tags)
    gl.inline_asm_elementwise("""{
        .reg .pred valid;
        setp.lt.u32 valid, $3, 3392;
        @valid st.shared.u16 [$1], $2;
        mov.u32 $0, 0;
    }""", "=r,r,r,r", [table + z * 2, tags, z], gl.int32, is_pure=False, pack=1)
    sums = bins * 0
    phase = 0
    for tile in range(pid, full, grid):
        sums = _piece(X, Tiles, Side, Tmp, Zero, n, full, chunk, tiles, root, bar, sm, table, left, right,
                      sums, phase, tile, tile * TILE, TILE, TILE, TILE, BATCH, STRIDE, ALIGNED, False)
        phase ^= 1
    if full + pid < tiles:
        start = full * TILE + pid * chunk
        sums = _piece(X, Tiles, Side, Tmp, Zero, n, full, chunk, tiles, root, bar, sm, table, left, right,
                      sums, phase, full + pid, start, gl.minimum(chunk, n - start), TILE, CAP,
                      CAP if CAP < BATCH else BATCH, STRIDE, ALIGNED, True)
    gl.inline_asm_elementwise("cp.async.bulk.wait_group 0; mov.u32 $0, 0;", "=r", [], gl.int32, is_pure=False, pack=1)
    gl.atomic_add(Counts + bins, sums, sums != 0, sem="relaxed")
    buf._keep_alive()


@gluon.jit
def _radix(sm, key, B: gl.constexpr, bits):
    i = _idx(B)
    tmp = sm + 4 * B
    scan = sm + 4 * (_idx(B, 4) if B == 8192 else i)
    for s in range(0, bits, 5):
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
        gl.barrier()
        count = _read(scan)
        _write(scan, _scan(count) - count)
        gl.barrier()
        _write(tmp + 4 * (_read(addr) + rank), key)
        gl.barrier()
        key = _read(tmp + 4 * i)
        gl.barrier()
    return key


@gluon.jit
def _small(X, Y, n, B: gl.constexpr):
    _release()
    _wait_grid()
    sm = gl.inline_asm_elementwise(".shared .align 128 .b8 work[32768]; mov.u32 $0, work;",
                                   "=r,r", [n], gl.int32, is_pure=False, pack=1)
    i = _idx(B)
    k = _flip(gl.load(X + i, i < n, 0x7fffffff))
    gl.store(Y + i, _flip(_radix(sm, k, B, 32)), i < n)


@gluon.constexpr_function
def _network(first, last):
    code = [".reg .b32 x, y, a, b, lane, bit;", ".reg .pred high;", "mov.u32 lane, %laneid;", "mov.b32 x, $1;"]
    for level in range(first, last + 1):
        for step in range(level - 1, -1, -1):
            stride = 1 << step
            peer = 2 * stride - 1 if step == level - 1 else stride
            code.extend([f"shfl.sync.bfly.b32 y, x, {peer}, 31, -1;",
                         f"and.b32 bit, lane, {stride};", "setp.ne.u32 high, bit, 0;",
                         "min.s32 a, x, y;", "max.s32 b, x, y;", "selp.b32 x, b, a, high;"])
    return "{\n" + "\n".join(code) + "\nmov.b32 $0, x;\n}"


@gluon.jit
def _sparse(sm, Src, Y, m, base, mask, extra):
    i = _idx(8192)
    part = gl.load(Src + i, i < m, 0)
    key = gl.where(i < m, (base & ~mask) | (part & mask), 0x7fffffff)
    rel = gl.where(i < m, key - base, 0)
    shift = 4 + extra
    tmp = sm + 32768
    _write(sm + i * 4, 0)
    gl.barrier()
    a = sm + 4 * (rel >> shift)
    rank = _inc(gl.where(i < m, a, sm + 4 * i), (i < m).to(gl.int32))
    gl.barrier()
    w = _idx(8192, 8)
    cnt = _read(sm + 4 * w)
    largest = gl.max(cnt, 0)
    if largest > 32:
        ordered = _radix(sm, gl.where(i < m, rel, 0x7fffffff), 8192, 17 + extra) + base
    else:
        _write(tmp + 4 * w, _scan(cnt) - cnt)
        gl.barrier()
        lo = _read(a + 32768)
        stage = tmp + 32768
        _write(stage + 4 * gl.where(i < m, lo + rank, i), key)
        gl.barrier()
        t = _idx(1024)
        for p in range(0, m, 1024):
            j = t + p
            x = _read(stage + 4 * j)
            v = gl.inline_asm_elementwise(_network(1, 5), "=r,r", [x], gl.int32, is_pure=True, pack=1)
            _write(sm + 4 * j, v)
        gl.barrier()
        for p in range(0, m + 16, 1024):
            j = t + p - 16
            x = _read(sm + 4 * (j & 8191))
            v = gl.where(j < 0, -2147483648, gl.where(j < m, x, 0x7fffffff))
            val = gl.inline_asm_elementwise(_network(5, 5), "=r,r", [v], gl.int32, is_pure=True, pack=1)
            _write(stage + 4 * (j + 16), val)
        gl.barrier()
        ordered = _read(stage + 4 * (i + 16))
        if largest > 16:
            ordered = gl.inline_asm_elementwise(_network(5, 5), "=r,r", [ordered], gl.int32, is_pure=True, pack=1)
    gl.store(Y + i, _flip(ordered), i < m)



@gluon.constexpr_function
def _expand_ptx(nibble, compact=False):
    scan = "\n".join(f"shfl.sync.up.b32 t|ok, sum, {d}, 0, -1; @ok add.u32 sum, sum, t;"
                     for d in (1, 2, 4, 8, 16))
    init = ""
    extra = ""
    advance = f"""
        add.u32 ptr, ptr, {128 if nibble else 256};
        add.u32 id, id, 256;"""
    if compact:
        init = """
        .reg .u32 list, used, lower, slot, nz, rank;
        add.u32 list, $1, 66688;
        mad.lo.u32 list, warp, 2048, list;
        mov.u32 lower, %lanemask_lt;
        mov.u32 used, 0;"""
        extra = """
        mad.lo.u32 ptr, warp, 2048, $1;
        mov.u32 slot, lane;"""
    select = """
        setp.ne.u32 ok, w0, 0;
        vote.sync.ballot.b32 nz, ok, -1;
        and.b32 rank, nz, lower;
        popc.b32 rank, rank;
        add.u32 rank, rank, used;
        mad.lo.u32 at, rank, 2, list;
        add.u32 slot, lane, {offset};
        @ok st.shared.u16 [at], slot;
        popc.b32 nz, nz;
        add.u32 used, used, nz;
""" if compact else ""
    if nibble:
        sums = "\n".join(f"""
            ld.shared.u32 w0, [ptr+{128*j}];{select.format(offset=32*j)}
            shr.u32 w1, w0, 4;
            and.b32 w1, w1, 0x0f0f0f0f;
            and.b32 w0, w0, 0x0f0f0f0f;
            dp4a.u32.u32 part, w0, 0x01010101, part;
            dp4a.u32.u32 sum, w1, 0x01010101, sum;""" for j in range(16))
    else:
        sums = "\n".join(f"""
            ld.shared.v2.u32 {{w0,w1}}, [ptr+{256*j}];
            dp4a.u32.u32 part, w0, 0x01010101, part;
            dp4a.u32.u32 sum, w1, 0x01010101, sum;""" for j in range(16))
    if nibble:
        mark = "mov.u32 anchor, pos; mov.u32 prev, 0;"
        for j in range(8):
            mark += f"""
        prmt.b32 t, {"w0" if j & 1 else "w1"}, 0, {0x4440 + j // 2};
        setp.ne.u32 ok, t, prev;
        add.u32 pos, anchor, prev;
        mad.lo.u32 at, pos, 4, marks;
        add.u32 v, id, {j};
        @ok st.shared.u32 [at], v;
        mov.u32 prev, t;"""
    else:
        mark = "\n".join(f"""
        bfe.u32 t, w{j//4}, {j%4*8}, 8;
        setp.ne.u32 ok, t, 0;
        mad.lo.u32 at, pos, 4, marks;
        add.u32 v, id, {j};
        @ok st.shared.u32 [at], v;
        add.u32 pos, pos, t;""" for j in range(8))
    page = 256 if compact else 512
    bounded = mark.replace("mad.lo.u32 at,", f"setp.lt.and.u32 ok, pos, {page}, ok; mad.lo.u32 at,")
    if nibble:
        mark = mark.replace("mov.u32 anchor, pos;", "mad.lo.u32 anchor, pos, 4, marks;")
        mark = mark.replace("add.u32 pos, anchor, prev;", "").replace("at, pos, 4, marks;", "at, prev, 4, anchor;")
    emit = "\n".join(f"""
        max.u32 last, last, m{j};
        mad.lo.u32 v{j}, last, flip, base;""" for j in range(4))
    edge = "\n".join(f"""
        add.u32 at, outpos, {j};
        setp.ge.u32 ok, at, start;
        setp.lt.and.u32 ok, at, end, ok;
        @ok st.global.u32 [dst+{4*j}], v{j};""" for j in range(4))
    chunk = f"""        ld.shared.v4.u32 {{m0,m1,m2,m3}}, [here];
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
    emit_pages = "".join(chunk.replace("[here]", f"[here+{512*k}]").replace("STORED", f"STORED{k}")
                         for k in range(2 if compact else 4))
    if compact:
        load = """
        setp.lt.u32 ok, slot, used;
        mad.lo.u32 at, slot, 2, list;
        mov.u32 w0, 0;
        mov.u32 id, 0;
        @ok ld.shared.u16 id, [at];
        mad.lo.u32 at, id, 4, ptr;
        @ok ld.shared.u32 w0, [at];
        mad.lo.u32 id, id, 8, 1;
"""
        advance = "add.u32 slot, slot, 32;"
    else:
        load = "ld.shared.u32 w0, [ptr];"
    regs = ".reg .u32 anchor, prev;" if nibble else ""
    if nibble:
        prefix = """
        shr.u32 w1, w0, 4;
        and.b32 w1, w1, 0x0f0f0f0f;
        and.b32 w0, w0, 0x0f0f0f0f;
        add.u32 w0, w0, w1;
        mul.lo.u32 w0, w0, 0x01010101;
        sub.u32 w1, w0, w1;"""
        regs += """
        .reg .u32 high, low, id2, begin2, next2;
        .reg .pred second;"""
        if compact:
            load += """
        add.u32 t, slot, 32;
        setp.lt.u32 ok, t, used;
        mad.lo.u32 at, t, 2, list;
        mov.u32 high, 0;
        mov.u32 id2, 0;
        @ok ld.shared.u16 id2, [at];
        mad.lo.u32 at, id2, 4, ptr;
        @ok ld.shared.u32 high, [at];
        mad.lo.u32 id2, id2, 8, 1;"""
            advance = "add.u32 slot, slot, 64;"
        else:
            load += """
        ld.shared.u32 high, [ptr+128];
        add.u32 id2, id, 256;"""
            advance = """
        add.u32 ptr, ptr, 256;
        add.u32 id, id, 256;"""
        load += prefix + prefix.replace("w0", "high").replace("w1", "low")
        walk = f"""{load}
        prmt.b32 part, w0, high, 0x0703;
        and.b32 part, part, 0x00ff00ff;
        mov.u32 sum, part;
        {scan}
        sub.u32 part, sum, part;
        shfl.sync.idx.b32 sum, sum, 31, 31, -1;
        and.b32 begin, part, 65535;
        add.u32 begin, begin, next;
        and.b32 t, sum, 65535;
        add.u32 next, next, t;
        shr.u32 begin2, part, 16;
        add.u32 begin2, begin2, next;
        shr.u32 next2, sum, 16;
        add.u32 next2, next2, next;
        setp.eq.u32 second, lane, lane;
    GROUP:
"""
        advance = """
        @!second bra STEP;
        mov.u32 w0, high;
        mov.u32 w1, low;
        mov.u32 begin, begin2;
        mov.u32 next, next2;
        mov.u32 id, id2;
        setp.ne.u32 second, lane, lane;
        bra GROUP;
    STEP:
""" + advance
    else:
        load = """
        ld.shared.v2.u32 {w0,w1}, [ptr];
        dp4a.u32.u32 part, w0, 0x01010101, 0;
        dp4a.u32.u32 part, w1, 0x01010101, part;"""
        walk = f"""{load}
        mov.u32 sum, part;
        {scan}
        add.u32 sum, sum, next;
        sub.u32 begin, sum, part;
        shfl.sync.idx.b32 next, sum, 31, 31, -1;
"""
    clear = "" if compact else """
        st.shared.v4.u32 [here+1024], {0,0,0,0};
        st.shared.v4.u32 [here+1536], {0,0,0,0};"""
    return f"""{{
        .reg .u32 tid, lane, warp, ptr, sums, part, w0, w1, t, sum, total, start, begin, end, base, flip;
        .reg .u32 marks, here, id, page, next, pos, at, v, carry, m<4>, v<4>, last, mask, outpos;
        .reg .u64 dst, y;
        .reg .pred ok, more;
        {regs}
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
        mad.lo.u32 marks, warp, 2048, sums;
        add.u32 marks, marks, 128;
        mad.lo.u32 here, lane, 16, marks;
        st.shared.v4.u32 [here+0], {{0,0,0,0}};
        st.shared.v4.u32 [here+512], {{0,0,0,0}};
        {clear}
        bar.warp.sync -1;
        and.b32 page, start, -4;
        mov.u32 next, start;
        mad.lo.u32 id, lane, 8, 1;
        mov.u32 carry, 0;
        {extra}
    LOAD:
{walk}        add.u32 t, page, {page};
        setp.gt.u32 ok, next, t;
        @ok bra MARK;
        setp.lt.u32 more, next, t;
        setp.lt.and.u32 more, next, end, more;
        sub.u32 pos, begin, page;
        {mark}
        @more bra ADVANCE;
        bra EMIT;
    MARK:
        sub.u32 pos, begin, page;
        {bounded}
        add.u32 t, page, {page};
        setp.lt.u32 more, next, t;
        setp.lt.and.u32 more, next, end, more;
        @more bra ADVANCE;
    EMIT:
        bar.warp.sync -1;
        {emit_pages}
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
def _collect(Side, Tiles, tiles, b, Dst, PACK: gl.constexpr):
    base = 0
    for p in range(0, tiles, 1024):
        t = p + _idx(1024)
        lo, mid, hi = _runs(Tiles, b, t, tiles)
        size = hi - lo
        first = base + _scan(size) - size
        base += gl.sum(size, 0)
        for j in range(gl.max(size, 0)):
            if PACK:
                raw = gl.load(Tiles + t * 18432 + 2048 + ((lo + j) >> 1), j < size, 0)
                val = (raw >> (((lo + j) & 1) * 16)) & 65535
                key = val | (((lo + j) >= mid).to(gl.int32) << 16)
            else:
                key = gl.load(Side + t * 32800 + lo + j, j < size, 0)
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
    fetch = """
        setp.lt.and.u32 ok, future, $4, copy;
        setp.ge.and.u32 missing, future, $4, copy;
        @ok cp.async.cg.shared.global [writer], [desc], 16;
        @missing st.shared.v4.u32 [writer], {0,0,0,0};
        cp.async.commit_group;
        add.u32 future, future, 256;
        add.u64 desc, desc, 18874368;
        add.u32 writer, writer, 4096;
        add.u32 stage, stage, 1;
        setp.eq.u32 ok, stage, 4;
        @ok sub.u32 writer, writer, 16384;
        @ok mov.u32 stage, 0;"""
    loads = "".join(f"""
        add.u32 i, pos, {32*j};
        setp.lt.u32 ok, i, last;
        @ok ld.global.v4.u32 {{v{4*j},v{4*j+1},v{4*j+2},v{4*j+3}}}, [ptr+{64*j}];""" for j in range(3))
    front, loads = loads.split("        add.u32 i, pos, 64;", 1)
    loads = "        add.u32 i, pos, 64;" + loads
    count = ""
    for j in range(3):
        count += """
        sub.s32 i, mid, pos;
        max.s32 i, i, 0;
        add.u32 i, i, i;
        shl.b32 tags, 0x55555555, i;
        sub.s32 i, hi, pos;
        max.s32 i, i, 0;
        add.u32 i, i, i;
        shl.b32 addr, 0x55555555, i;
        add.u32 tags, tags, addr;
        sub.s32 i, mid2, pos;
        max.s32 i, i, 0;
        add.u32 i, i, i;
        shl.b32 addr, 0x55555555, i;
        add.u32 tags, tags, addr;
        sub.u32 offset, pos, lo;
        sub.u32 size, last, lo;"""
        count += "".join(f"""
        add.u32 i, offset, {k};
        shl.b32 addr, tags, {16-2*k};
        prmt.b32 key, v{4*j+k//2}, addr, {0x7632 if k%2 else 0x7610};
        shr.u32 addr, key, 1;
        and.b32 addr, addr, 131068;
        add.u32 addr, addr, $1;
        shl.b32 bit, key, 2;
        shf.l.wrap.b32 bit, 0, 1, bit;
        setp.lt.u32 ok, i, size;
        selp.u32 bit, bit, 0, ok;
        red.shared.add.u32 [addr], bit;""" for k in range(8))
        count += """
        add.u32 pos, pos, 32;
        setp.ge.u32 ok, pos, last;
        @ok bra DONE;"""
    return f"""{{
        .reg .u32 pos,i,key,addr,bit,tags,offset,size,v<12>;
        .reg .u32 tid,lane,row,future,stage,reader,writer,lo,mid,hi,mid2,last;
        .reg .u64 payload,desc,ptr;
        .reg .pred ok,upper,single,hint,copy,missing,cross_hi,cross_last;
        mov.u32 tid, %tid.x;
        and.b32 lane, tid, 3;
        shr.u32 row, tid, 2;
        mad.wide.u32 payload, row, 73728, $2;
        and.b32 i, $3, -4;
        mad.lo.u32 i, lane, 4, i;
        mad.wide.u32 desc, i, 4, payload;
        add.u64 payload, payload, 8192;
        add.u32 addr, $1, 131072;
        mad.lo.u32 reader, row, 16, addr;
        mad.lo.u32 writer, lane, 16384, reader;
        and.b32 i, $3, 3;
        mad.lo.u32 reader, i, 4, reader;
        setp.eq.u32 cross_hi, i, 3;
        setp.ge.u32 cross_last, i, 2;
        selp.u32 addr, 2, 1, cross_last;
        setp.lt.u32 copy, lane, addr;
        mov.u32 stage, 0;
        mov.u32 future, row;
        and.b32 i, $5, 1;
        setp.eq.u32 single, i, 0;
        setp.ge.u32 hint, $5, 4;
        {fetch * 3}
        cp.async.wait_group 1;
        bar.warp.sync -1;
    BATCH:
        {fetch.replace("cp.async.commit_group;", "")}
        add.u32 i, reader, 4096;
        setp.ge.u32 ok, stage, 3;
        @ok sub.u32 i, i, 16384;

        ld.shared.u16 pos, [i];
        add.u32 addr, i, 16368;
        selp.u32 key, addr, i, cross_last;
        ld.shared.u16 last, [key+8];
        selp.u32 key, addr, i, cross_hi;
        @single ld.shared.u16 last, [key+4];
        setp.lt.u32 ok, pos, last;
        and.b32 pos, pos, -8;
        selp.u32 key, 32, 8, hint;
        mad.lo.u32 pos, lane, key, pos;
        setp.lt.and.u32 ok, pos, last, ok;
        mad.wide.u32 ptr, pos, 2, payload;
        and.pred upper, ok, hint;
        @upper prefetch.global.L2 [ptr+18874368];
        @hint bra NO_HINT;
        and.b32 key, row, 256;
        mad.lo.u32 addr, key, 128, $1;
        mad.lo.u32 addr, tid, 16, addr;
        add.u32 addr, addr, 163840;
        @ok cp.async.cg.shared.global [addr], [ptr+18874368], 16;
        add.u32 pos, pos, 32;
        setp.lt.and.u32 ok, pos, last, ok;
        @ok cp.async.cg.shared.global [addr+16384], [ptr+18874432], 16;
        add.u32 pos, pos, 32;
        setp.lt.and.u32 ok, pos, last, ok;
        @ok prefetch.global.L2 [ptr+18874496];
    NO_HINT:
        cp.async.commit_group;
        cp.async.wait_group 1;
        bar.warp.sync -1;
        ld.shared.u32 lo, [reader];
        add.u32 addr, reader, 16368;
        selp.u32 pos, addr, reader, cross_hi;
        ld.shared.u32 hi, [pos+4];
        selp.u32 pos, addr, reader, cross_last;
        ld.shared.u32 last, [pos+8];
        mov.u32 reader, i;
        shr.u32 mid, lo, 16;
        shr.u32 mid2, hi, 16;
        and.b32 lo, lo, 65535;
        and.b32 hi, hi, 65535;
        and.b32 last, last, 65535;
        @single mov.u32 last, hi;
        @single mov.u32 mid2, hi;
        and.b32 pos, lo, -8;
        mad.lo.u32 pos, lane, 8, pos;
        setp.ge.u32 ok, pos, last;
        setp.eq.or.u32 ok, lo, last, ok;
        @ok bra DONE;
        setp.ge.and.u32 upper, row, 256, !hint;
    MORE:
        mad.wide.u32 ptr, pos, 2, payload;
        @!upper bra GLOBAL;
        and.b32 key, row, 256;
        xor.b32 key, key, 256;
        mad.lo.u32 addr, key, 128, $1;
        mad.lo.u32 addr, tid, 16, addr;
        add.u32 addr, addr, 163840;
        ld.shared.v4.u32 {{v0,v1,v2,v3}}, [addr];
        add.u32 i, pos, 32;
        setp.lt.u32 ok, i, last;
        @ok ld.shared.v4.u32 {{v4,v5,v6,v7}}, [addr+16384];
        setp.ne.u32 upper, row, row;
        bra REMAIN;
    GLOBAL:
        {front}
    REMAIN:
        {loads}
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
        add.u64 payload, payload, 18874368;
        add.u32 row, row, 256;
        and.b32 i, row, -256;
        setp.lt.u32 ok, i, $4;
        @ok bra BATCH;
        cp.async.wait_group 0;
        mov.u32 $0, 0;
    }}"""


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
def _dense(sm, Side, Tiles, tiles, b, packed, Src, Y, m, base, Runs, flags):
    pair = flags & 1
    small = (flags & 2) != 0
    if packed:
        gl.inline_asm_elementwise(_gather_ptx(), "=r,r,l,r,r,r",
                                  [sm, Tiles, b, tiles, flags], gl.int32, is_pure=False, pack=1)
    else:
        for p in range(0, m, 8192):
            i = p + _idx(8192)
            key = gl.load(Src + i, i < m, 0)
            _sum_into(sm + ((key & 131064) >> 1), (i < m).to(gl.int32) << ((key & 7) * 4))
    gl.barrier()
    retry = 0
    if pair != 0:
        m2 = gl.load(Runs + 104449 + b)
        base2 = ((gl.load(Runs + 139265 + b) & 32767) - 16384) << 17
        n2 = _expand(sm + 65536, Y + m, base2, m2, small)
        gl.barrier()
        retry = (n2 != m2).to(gl.int32)
    total = _expand(sm, Y, base, m, small)
    gl.barrier()
    if (total != m) | (retry != 0):
        for side in range(pair + 1):
            offset = gl.where(side == 0, 0, m)
            length = gl.load(Runs + 104448 + b + side)
            startkey = ((gl.load(Runs + 139264 + b + side) & 32767) - 16384) << 17
            redo = gl.where(side == 0, total != m, retry != 0)
            if redo & packed:
                redo = _recount(sm, Tiles, tiles, b + side, Y + offset, length, startkey) != length
            if redo:
                if packed:
                    _collect(Side, Tiles, tiles, b + side, Src + offset, True)
                start = 0
                for q in range(4):
                    _clear(sm)
                    for p in range(0, length, 8192):
                        i = p + _idx(8192)
                        k = gl.load(Src + offset + i, i < length, 0)
                        take = (i < length) & (((k >> 15) & 3) == q)
                        _sum_into(sm + 4 * (k & 32767), take.to(gl.int32))
                    gl.barrier()
                    for block in range(0, 32768, 8192):
                        word = sm + 4 * (block + _idx(8192, 8))
                        counts = _read(word)
                        _write(word, start + _scan(counts) - counts)
                        start += gl.sum(counts, 0)
                    gl.barrier()
                    for p in range(0, length, 8192):
                        i = p + _idx(8192)
                        k = gl.load(Src + offset + i, i < length, 0)
                        take = (i < length) & (((k >> 15) & 3) == q)
                        dest = _inc(sm + 4 * (k & 32767), take.to(gl.int32))
                        gl.store(Y + offset + dest, _flip(startkey | (k & 131071)), take)
                    gl.barrier()


@gluon.jit
def _offsets(C, Work, sms, tiles):
    _release()
    _wait_grid()
    Counts = C + 32768
    Flags = C + 36864
    Cells = Work + 2080
    Runs = Work + 4132
    b = _idx(2048, 2)
    valid = b < gl.load(Flags)
    meta = gl.load(Cells + b, valid, 0)
    cell = meta & 32767
    m = gl.where(valid, gl.load(Counts + b), 0)
    a = _scan(m) - m
    src = gl.where(meta >= 65536, ~a, a)
    meta = meta & 65535
    stop = gl.load(Cells + b + 1, valid, 0) & 32767
    width = gl.where(stop == 0, 32768, stop) - cell
    single = (src < 0) | (width == 1)
    active = (m > 0) & ((m <= 8192) | single)
    split = (m > 8192) & ~single
    other = b ^ 1
    neighbor = gl.load(Cells + other, other < gl.load(Flags), 0)
    length = gl.load(Counts + other)
    pair = (src < 0) & (neighbor >= 65536) & (length > 0) & (m > 0)
    share = gl.sum(m, 0) // sms
    work = m + length
    pair = pair & ~((work > tiles * 48) & (work > (share * 7 >> 3)))
    active = active & (~pair | ((b & 1) == 0))
    r = gl.atomic_add(Flags + 4 + b * 0, gl.full_like(b, 1), split, sem="relaxed")
    gl.store(Runs + 174080 + r, b, split)
    copy = active & (src >= 0)
    packed = active & (src < 0)
    keys = m + gl.where(pair, length, 0)
    large = packed & (keys > (share >> 3))
    compact = packed & (keys <= 1024 * 8 * 3)
    hint = packed & (keys > tiles * (4 * 8 * 3 // 2))
    order = packed.to(gl.int32) + (large.to(gl.int32) << 16)
    rank = _scan(order)
    count = gl.sum(order, 0)
    idx = _scan(copy.to(gl.int32)) - 1
    copies = gl.sum(copy.to(gl.int32), 0)
    gl.store(Work + 180260 + 2 * idx, b, copy)
    gl.store(Work + 180261 + 2 * idx, a, copy)
    gl.store(Work + 184356, copies)
    front = gl.where(large, rank >> 16, (count >> 16) + (rank & 65535) - (rank >> 16)) - 1
    j = gl.where(copy, (count & 65535) + idx, front)
    gl.store(Runs + b, src, valid)
    flags = pair.to(gl.int32) | (compact.to(gl.int32) << 1) | (hint.to(gl.int32) << 2)
    extra = 32 - gl.inline_asm_elementwise("clz.b32 $0, $1;", "=r,r", [width - 1], gl.int32, is_pure=True, pack=1)
    flags = gl.where(copy, extra << 3, flags)
    gl.store(Runs + 34816 + j, b | (flags << 16), active)
    gl.store(Runs + 69632 + b, a, valid)
    gl.store(Runs + 104448 + b, m, valid)
    gl.store(Runs + 139264 + b, meta, valid)
    gl.store(C + 41477, count & 65535)
    gl.store(Flags + 3, (count & 65535) + copies)


@gluon.jit
def _copy(Src, Dst, size):
    gl.inline_asm_elementwise("""{
        .reg .u32 a,b,c,d,i;
        .reg .u64 src,dst;
        .reg .pred p,q,r,s;
        mov.u64 src, $1;
        mov.u64 dst, $2;
        mov.s32 i, $3;
    MORE:
        setp.gt.s32 p, i, 0;
        setp.gt.s32 q, i, 1;
        setp.gt.s32 r, i, 2;
        setp.gt.s32 s, i, 3;
        @p ld.global.u32 a, [src];
        @q ld.global.u32 b, [src+4];
        @r ld.global.u32 c, [src+8];
        @s ld.global.u32 d, [src+12];
        @p st.global.u32 [dst], a;
        @q st.global.u32 [dst+4], b;
        @r st.global.u32 [dst+8], c;
        @s st.global.u32 [dst+12], d;
        add.u64 src, src, 16;
        add.u64 dst, dst, 16;
        sub.s32 i, i, 4;
        setp.gt.s32 p, i, 0;
        @p bra MORE;
        mov.u32 $0, 0;
    }""", "=r,l,l,r", [Src, Dst, size], gl.int32, is_pure=False, pack=1)


@gluon.jit
def _relocate(Side, State, Work, Tiles, Tmp, tiles, pid, t):
    count = gl.load(Work + 184356)
    for start in range(0, count, 256):
        j = start + (t & 255)
        bucket = gl.load(Work + 180260 + 2 * j, j < count, 0)
        base = gl.load(Work + 180261 + 2 * j, j < count, 0)
        tile = pid * 16 + (t >> 8)
        parts = ()
        total = t * 0
        for k in gl.static_range(4):
            u = tile + 4 * k
            pair = gl.load(Tiles + u * 18432 + bucket, (u < tiles) & (j < count), 0)
            lo = pair & 65535
            size = ((pair >> 16) & 65535) - lo
            parts += ((Side + u * 32800 + lo, total, size),)
            total += size
        pos = gl.atomic_add(State + 39429 + bucket, total, total > 0, sem="relaxed")
        for k in gl.static_range(4):
            ptr, offset, size = parts[k]
            _copy(ptr, Tmp + base + pos + offset, size)


@gluon.jit
def _refine(Side, State, Work, Tiles, Tmp, tiles, Pool):
    _release()
    _wait_grid()
    Flags = State + 36864
    Runs = Work + 4132
    sm = gl.inline_asm_elementwise(".shared .align 128 .b8 subcounts[4096]; mov.u32 $0, subcounts;",
                                   "=r,r", [Pool], gl.int32, is_pure=False, pack=1)
    pid = gl.program_id(0)
    i = _idx(8192)
    t = _idx(1024)
    _relocate(Side, State, Work, Tiles, Tmp, tiles, pid, t)
    for r in range(pid, gl.load(Flags + 4), gl.num_programs(0)):
        b = gl.load(Runs + 174080 + r)
        m = gl.load(Runs + 104448 + b)
        meta = gl.load(Runs + 139264 + b)
        cell = meta & 32767
        mask = gl.where(meta >= 32768, 0x3ffffff, 0xfffff)
        prefix = ((cell - 16384) << 17) & ~mask
        a = gl.load(Runs + 69632 + b)
        Src = Tmp + gl.load(Runs + b)
        _collect(Side, Tiles, tiles, b, Src, False)
        Aux = Tmp + Pool + a
        _write(sm + 4 * t, 0)
        gl.barrier()
        for p in range(0, m, 8192):
            k = prefix | (gl.load(Src + p + i, p + i < m, 0) & mask)
            _sum_into(sm + 4 * ((k >> 17) & 511), (p + i < m).to(gl.int32))
        gl.barrier()
        cnt = _read(sm + 4 * t)
        start = _scan(cnt) - cnt
        _write(sm + 4 * t, start)
        gl.barrier()
        for p in range(0, m, 8192):
            k = prefix | (gl.load(Src + p + i, p + i < m, 0) & mask)
            pos = _inc(sm + 4 * ((k >> 17) & 511), (p + i < m).to(gl.int32))
            gl.store(Aux + pos, k, p + i < m)
        gl.barrier()
        active = cnt > 0
        slot = 2048 + (cell & -512) + t
        job = gl.atomic_add(Flags + 3 + t * 0, gl.full_like(t, 1), active, sem="relaxed")
        gl.store(Runs + 34816 + job, slot, active)
        gl.store(Runs + slot, Pool + a + start, active)
        gl.store(Runs + 69632 + slot, a + start, active)
        gl.store(Runs + 104448 + slot, cnt, active)
        gl.store(Runs + 139264 + slot, slot - 2048, active)


@gluon.jit
def _finish(Side, State, Work, Y, Tiles, Tmp, tiles):
    _release()
    Y = Y.to(gl.pointer_type(gl.int32))
    Flags = State + 36864
    Runs = Work + 4132
    pid = gl.program_id(0)
    buf, sm = _arena(229376)
    _clear(sm)
    _wait_grid()
    nb = gl.load(State + 41477)
    job = pid
    while job < nb:
        task = gl.load(Runs + 34816 + job)
        b = task & 65535
        a = gl.load(Runs + 69632 + b)
        m = gl.load(Runs + 104448 + b)
        meta = gl.load(Runs + 139264 + b)
        base = ((meta & 32767) - 16384) << 17
        if job != pid:
            _clear(sm)
        _dense(sm, Side, Tiles, tiles, b, True, Tmp + a, Y + a, m, base, Runs, task >> 16)
        gl.barrier()
        job = gl.num_programs(0) + gl.atomic_add(Flags + 2, 1, sem="relaxed")
    end = gl.load(Flags + 3)
    job = nb + gl.atomic_add(State + 41478, 1, sem="relaxed")
    while job < end:
        task = gl.load(Runs + 34816 + job)
        b = task & 65535
        src = gl.load(Runs + b)
        a = gl.load(Runs + 69632 + b)
        m = gl.load(Runs + 104448 + b)
        meta = gl.load(Runs + 139264 + b)
        base = ((meta & 32767) - 16384) << 17
        mask = gl.where(meta >= 32768, 0x3ffffff, 0xfffff)
        if m > 8192:
            _clear(sm)
            _dense(sm, Side, Tiles, tiles, b, False, Tmp + src, Y + a, m, base, Runs, 0)
        elif m <= 32:
            i = _idx(1024)
            part = gl.load(Tmp + src + i, i < m, 0)
            key = gl.where(i < m, (base & ~mask) | (part & mask), 0x7fffffff)
            val = gl.inline_asm_elementwise(_network(1, 5), "=r,r", [key], gl.int32, is_pure=True, pack=1)
            gl.store(Y + a + i, _flip(val), i < m)
        else:
            _sparse(sm, Tmp + src, Y + a, m, base, mask, task >> 19)
        gl.barrier()
        job = nb + gl.atomic_add(State + 41478, 1, sem="relaxed")
    buf._keep_alive()


def custom_kernel(data):
    x, out = data
    n = x.numel()
    if n <= 4096:
        src, dst = x.view(torch.int32), out.view(torch.int32)
        block = max(128, triton.next_power_of_2(n))
        _small[(1,)](src, dst, n, block, launch_pdl=True, num_warps=min(16, block // 32))
    else:
        device = x.device
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        samples = ((n + 8191) // 8192) * 32
        grid = min(sms, (n + 32767) // 32768)
        rounds, rest = divmod(n, grid * 32768)
        full = rounds * grid
        chunk = ((rest + grid * 4 - 1) // (grid * 4)) * 4
        tiles = full + ((rest + chunk - 1) // chunk if rest else 0)
        cap = triton.next_power_of_2(max(chunk, 1024))
        aligned = n % 4 == 0 and x.data_ptr() % 16 == 0
        work = torch.empty(184357, dtype=torch.int32, device=device)
        buf = torch.empty(tiles * 18432, dtype=torch.int32, device=device)
        side = torch.empty(tiles * 32800, dtype=torch.int32, device=device)
        tmp = torch.empty(2 * n, dtype=torch.int32, device=device)
        state = torch.zeros(41479, dtype=torch.int32, device=device)
        _sample[((samples + 8191) // 8192,)](x, state, work, n, 256, 8192, launch_pdl=True, num_warps=16)
        _distribute[(grid,)](x, work, n, buf, state[32768:36864], side, tmp, 0, full, chunk, tiles, cap, 32768, 8192, 18432, aligned, launch_pdl=True, num_warps=32)
        _offsets[(1,)](state, work, sms, tiles, launch_pdl=True, num_warps=32)
        _refine[((tiles + 15) // 16,)](side, state, work, buf, tmp, tiles, n, launch_pdl=True, num_warps=32)
        _finish[(sms,)](side, state, work, out, buf, tmp, tiles, launch_pdl=True, num_warps=32)
    return out
