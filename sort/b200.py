import torch
import triton
from triton.experimental import gluon
import triton.experimental.gluon.language as gl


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
def _prefix(P, ticket, value):
    gl.atomic_xchg(P + ticket, value + 1, sem="relaxed")
    j = _idx(1024)
    before = 0
    ready = 0
    start = gl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,r", [ticket], gl.int64, is_pure=False, pack=1)
    while ready == 0:
        gl.inline_asm_elementwise("""{
            .reg .u64 now;
            .reg .pred expired;
            mov.u64 now, %globaltimer;
            sub.u64 $0, now, $1;
            setp.gt.u64 expired, $0, 1000000000;
            @expired trap;
        }""", "=l,l", [start], gl.int64, is_pure=False, pack=1)
        state = gl.inline_asm_elementwise("""{
            .reg .pred active;
            setp.lt.u32 active, $2, $3;
            mov.u32 $0, 0;
            @active ld.relaxed.gpu.global.u32 $0, [$1];
        }""", "=r,l,r,r", [P + j, j, ticket], gl.int32, is_pure=False, pack=1)
        last = gl.max(gl.where(state >= 1073741824, j, -1), 0)
        live = (j >= last) & (j < ticket)
        before = gl.sum(gl.where(live, gl.where(state == 0, -1048576, (state & 1073741823) - 1), 0), 0)
        ready = (before >= 0).to(gl.int32)
    gl.atomic_xchg(P + ticket, 1073741825 + before + value, sem="relaxed")
    return before


@gluon.jit
def _plane(b):
    return (b & 1024) | ((b & 3) << 8) | ((b >> 2) & 255)


@gluon.constexpr_function
def _prime(tile, aligned, stride):
    capacity = (tile+2047)//2048*2048
    step = 8 if aligned else 1
    fill = ""
    for q in range((capacity+8191)//8192):
        if (q+1)*8192 > capacity:
            fill += f"setp.ge.u32 p, off, {capacity-q*8192}; @p bra FILLED;"
        for j in range(0,8,step):
            vec = "{k0,k1,k2,k3,k4,k5,k6,k7}" if aligned else f"k{j}"
            fill += "".join(f"mov.u32 k{i}, 0;" for i in range(j,j+step))
            fill += f"""
        add.u32 ix, off, {8192*q+j};
        setp.lt.u32 p, ix, live;
        @p ld.global.L1::no_allocate.{'v8.' if aligned else ''}u32 {vec}, [src+{4*(8192*q+j)}];"""
        for j in range(8):
            fill += f"""
        shr.s32 t, k{j}, 31;
        shr.u32 t, t, 1;
        xor.b32 k{j}, k{j}, t;"""
        fill += f"""
        tcgen05.st.sync.aligned.32x32b.x8.b32 [ta+{64*q}], {{k0,k1,k2,k3,k4,k5,k6,k7}};"""
        for j in range(0,8,stride):
            fill += f"""
        add.u32 ix, off, {8192*q+j};
        setp.lt.u32 p, ix, live;
        shr.s32 t, k{j}, 17;
        mad.lo.u32 a, t, 4, center;
        @p red.shared.add.u32 [a], 1;"""
    merge = "".join(f"""
        ld.shared.v2.u32 {{u{j},v{j}}}, [a+{8192*j}];""" for j in range(4))
    for j in range(4):
        merge += f"""
        setp.ne.u32 p, u{j}, 0;
        @p red.relaxed.gpu.global.add.u32 [fine+{8192*j}], u{j};
        setp.ne.u32 p, v{j}, 0;
        @p red.relaxed.gpu.global.add.u32 [fine+{8192*j+4}], v{j};
        add.u32 t, u{j}, v{j};
        redux.sync.add.u32 t, t, -1;
        setp.ne.u32 p, t, 0;
        and.pred p, p, leader;
        @p red.relaxed.gpu.global.add.u32 [coarse+{128*j}], t;"""
    def wait(i):
        return f"""
        bar.sync 0;
        setp.ne.u32 p, th, 0;
        @p bra DONE{i};
        atom.acq_rel.gpu.global.add.u32 t, [$3+{20+4*i}], 1;
        mov.u64 start, %globaltimer;
    POLL{i}:
        ld.acquire.gpu.global.u32 t, [$3+{20+4*i}];
        setp.eq.u32 p, t, blocks;
        @p bra DONE{i};
        mov.u64 now, %globaltimer;
        sub.u64 now, now, start;
        setp.ge.u64 p, now, 100000000;
        @p trap;
        bra POLL{i};
    DONE{i}:
        bar.sync 0;"""
    def scan(x):
        return "".join(f"""
        shfl.sync.up.b32 t|p, {x}, {j}, 0, -1;
        @p add.u32 {x}, {x}, t;""" for j in (1,2,4,8,16))
    pair = scan("sum")+scan("extra")
    def publish(j):
        return f"""
        add.u32 b, first, {j};
        setp.gt.u32 p, b, last;
        @p bra SKIP{j};
        add.u32 ix, idx, {j};
        shl.b32 ix, ix, shift;
        @excess mov.u32 ix, 0;
        add.u32 ix, ix, cell;
        mad.lo.u32 a, ix, 4, $1;
        ld.shared.u32 t, [a];
        add.u32 t, t, origin;
        shl.b32 a, b, 13;
        mad.lo.u32 t, t, $8, a;
        and.b32 t, t, -128;
        mad.wide.u32 dst, b, 4, $6;
        st.global.u32 [dst], t;
        st.global.u32 [dst+8196], ix;
        and.b32 a, b, 3;
        shr.u32 z, b, 2;
        and.b32 z, z, 255;
        mad.lo.u32 z, a, 256, z;
        and.b32 a, b, 1024;
        add.u32 a, a, z;
        mad.wide.u32 dst, a, 4, $3;
        sub.u64 dst, dst, 8192;
        st.global.u32 [dst], t;
    SKIP{j}:"""
    return f"""{{
        .reg .u32 th, pid, blocks, lane, warp, off, live, ix, t, a, z, ta, center, slot, k<8>, u<4>, v<4>;
        .reg .u32 own, shift, count, sum, extra, high, origin, raw, first, last, b, row, cell, idx, low;
        .reg .u64 src, fine, coarse, start, now, dst, hist, groups;
        .reg .pred p, leader, excess;
        mov.u32 th, %tid.x;
        mov.u32 pid, %ctaid.x;
        mov.u32 blocks, %nctaid.x;
        and.b32 lane, th, 31;
        shr.u32 warp, th, 5;
        add.u32 slot, $1, 157856;
        setp.lt.u32 p, th, 32;
        @p tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [slot], 512;
        @p tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
        mad.lo.u32 a, th, 16, $1;
        {"".join(f"st.shared.v4.u32 [a+{j*16384}], {{0,0,0,0}};" for j in range(8))}
        bar.sync 0;
        ld.shared.u32 ta, [slot];
        and.b32 t, th, 96;
        shl.b32 t, t, 16;
        add.u32 ta, ta, t;
        shr.u32 t, th, 7;
        mad.lo.u32 ta, t, 8, ta;
        shl.b32 off, th, 3;
        add.u32 ix, off, $5;
        mad.wide.u32 src, ix, 4, $2;
        sub.s32 live, $4, $5;
        max.s32 live, live, 0;
        min.u32 live, live, {tile};
        add.u32 center, $1, 65536;
        tcgen05.fence::after_thread_sync;
        {fill}
    FILLED:
        tcgen05.wait::st.sync.aligned;
        tcgen05.fence::before_thread_sync;
        bar.sync 0;
        sub.u64 hist, $3, 139264;
        sub.u64 groups, hist, 2048;
        mad.wide.u32 fine, th, 8, hist;
        mad.wide.u32 coarse, warp, 4, groups;
        mad.lo.u32 a, th, 8, $1;
        setp.eq.u32 leader, lane, 31;
        mov.u32 ix, 4;
    MERGE:
        {merge}
        add.u32 a, a, 32768;
        add.u64 fine, fine, 32768;
        add.u64 coarse, coarse, 512;
        sub.u32 ix, ix, 1;
        setp.ne.u32 p, ix, 0;
        @p bra MERGE;
        {wait(0)}
        setp.ge.u32 p, th, 512;
        @p bra HEADERS;
        mad.wide.u32 src, th, 4, groups;
        ld.global.cg.u32 own, [src];
        mul.lo.u32 t, own, $8;
        div.u32 t, t, 384;
        or.b32 t, t, 8;
        clz.b32 shift, t;
        sub.s32 shift, shift, 22;
        max.s32 shift, shift, 0;
        mov.u32 count, 64;
        shr.u32 count, count, shift;
        sub.u32 extra, count, 1;
        mov.u32 sum, own;
        {pair}
        mad.lo.u32 a, warp, 8, $1;
        @leader st.shared.v2.u32 [a+131072], {{sum,extra}};
        sub.u32 low, sum, own;
        sub.u32 high, extra, count;
        add.u32 high, high, 1;
        barrier.sync 2, 512;
        mad.lo.u32 a, lane, 8, $1;
        mov.u32 sum, 0;
        mov.u32 extra, 0;
        setp.lt.u32 p, lane, 16;
        @p ld.shared.v2.u32 {{sum,extra}}, [a+131072];
        mov.u32 u0, sum;
        mov.u32 v0, extra;
        {pair}
        sub.u32 sum, sum, u0;
        sub.u32 extra, extra, v0;
        shfl.sync.idx.b32 sum, sum, warp, 31, -1;
        shfl.sync.idx.b32 extra, extra, warp, 31, -1;
        add.u32 origin, low, sum;
        add.u32 raw, high, extra;
        mad.lo.u32 a, th, 16, $1;
        st.shared.v4.u32 [a+131200], {{origin,raw,shift,count}};
        setp.eq.u32 p, pid, 0;
        setp.eq.and.u32 p, th, 511, p;
        @!p bra HEADERS;
        add.u32 b, raw, count;
        min.u32 b, b, 1536;
        add.u32 b, b, 511;
        add.u32 t, origin, own;
        shl.b32 a, b, 13;
        mad.lo.u32 t, t, $8, a;
        and.b32 t, t, -128;
        mad.wide.u32 dst, b, 4, $6;
        st.global.u32 [dst], t;
        st.global.u32 [dst+8196], 32768;
        st.global.u32 [$3], b;
    HEADERS:
        bar.sync 0;
        mad.lo.u32 row, warp, blocks, pid;
    ROW:
        setp.ge.u32 p, row, 512;
        @p bra PUBLISHED;
        shl.b32 cell, row, 6;
        mad.lo.u32 ix, lane, 2, cell;
        mad.wide.u32 src, ix, 4, hist;
        ld.global.cg.v2.u32 {{u0,v0}}, [src];
        mad.lo.u32 a, row, 16, $1;
        ld.shared.v4.u32 {{origin,raw,shift,count}}, [a+131200];
        add.u32 sum, u0, v0;
        {scan("sum")}
        sub.u32 high, sum, v0;
        sub.u32 low, high, u0;
        mad.lo.u32 a, ix, 4, $1;
        st.shared.v2.u32 [a], {{low,high}};
        bar.warp.sync -1;
        add.u32 t, raw, count;
        setp.gt.u32 excess, t, 1536;
        min.u32 last, t, 1536;
        add.u32 last, last, row;
        sub.u32 last, last, 1;
        min.u32 first, raw, 1535;
        add.u32 first, first, row;
        selp.u32 b, last, first, excess;
        selp.u32 a, 6, shift, excess;
        sub.u32 t, cell, 16384;
        shr.s32 t, t, a;
        sub.u32 t, b, t;
        add.u32 a, a, 17;
        mad.lo.u32 t, t, 256, a;
        mad.wide.u32 dst, row, 4, $7;
        @leader st.global.u32 [dst], t;
        add.u32 first, first, lane;
        mov.u32 idx, lane;
        {publish(0)}
        {publish(32)}
        mad.lo.u32 row, blocks, 32, row;
        bra ROW;
    PUBLISHED:
        {wait(1)}
        mov.u32 $0, 0;
    }}"""


@gluon.constexpr_function
def _pipeline(tile, aligned):
    capacity = (tile + 2047) // 2048 * 2048
    step = 8 if aligned else 1
    producer = ""
    burst = 5 if capacity % (5*3072) == 0 else 2
    for q in range(burst):
        if burst == 5 and q == 3:
            producer += "bar.warp.sync -1;"
        if capacity % (burst*3072):
            producer += f"""
        add.u32 ix, off, {3072*q};
        setp.ge.u32 skip, ix, {capacity};
        @skip bra NOFILL{q};"""
        for j in range(0, 8, step):
            vec = "{k0,k1,k2,k3,k4,k5,k6,k7}" if aligned else f"k{j}"
            producer += "".join(f"mov.u32 k{i}, 0;" for i in range(j, j+step))
            producer += f"""
        add.u32 ix, off, {3072*q+j};
        setp.lt.u32 ok, ix, live;
        @ok ld.global.L1::no_allocate.{'v8.' if aligned else ''}u32 {vec}, [src+{4*(3072*q+j)}];"""
        for j in range(8):
            producer += f"""
        shr.s32 v, k{j}, 31;
        shr.u32 v, v, 1;
        xor.b32 k{j}, k{j}, v;"""
        producer += f"""
        tcgen05.st.sync.aligned.32x32b.x8.b32 [rd+{24*q}], {{k0,k1,k2,k3,k4,k5,k6,k7}};"""
        if capacity % (burst*3072):
            producer += f"\n    NOFILL{q}:\n"
    def part(phase):
        code = ""
        for q in range((capacity+5119)//5120):
            base = q*5120
            if base+5120 > capacity:
                code += f"""
        setp.ge.u32 skip, th, {(capacity-base)//8};
        @skip bra END{phase};"""
            code += f"""
        tcgen05.ld.sync.aligned.32x32b.x8.b32 {{k0,k1,k2,k3,k4,k5,k6,k7}}, [rd+{base//128}];"""
            code += "tcgen05.wait::ld.sync.aligned;"
            for j in range(8):
                tag = 4*q+j//2
                if phase:
                    code += f"""
        bfe.u32 u, id{tag}, {16*(j%2)}, 16;
        mad.lo.u32 ad, u, 4, $1;
        atom.shared.add.u32 v, [ad], 4;
        st.shared.u32 [v], k{j};"""
                else:
                    guard = f"""
        add.u32 ix, off, {base+j};
        setp.ge.u32 skip, ix, live;
        @skip mov.u32 v, 2047;""" if capacity != tile else ""
                    code += f"""
        shr.s32 u, k{j}, 23;
        mad.lo.u32 ad, u, 4, $1;
        ld.shared.u32 v, [ad+17536];
        and.b32 u, v, 31;
        shr.s32 u, k{j}, u;
        shr.s32 v, v, 8;
        add.u32 v, v, u;
        {guard}
        mad.lo.u32 ad, v, 4, $1;
        red.shared.add.u32 [ad], 1;"""
                    if j%2:
                        code += f"mad.lo.u32 id{tag}, v, 65536, id{tag};"
                    else:
                        code += f"mov.u32 id{tag}, v;"
        return code+f"\n    END{phase}:"
    def tail(phase):
        op = """
        @!skip atom.shared.add.u32 v, [ad], 4;
        @!skip st.shared.u32 [v], k{};""" if phase else "@!skip red.shared.add.u32 [ad], 1;"
        keys = "".join(f"""
        shr.s32 u, k{j}, 23;
        mad.lo.u32 ad, u, 4, $1;
        ld.shared.u32 v, [ad+17536];
        and.b32 u, v, 31;
        shr.s32 u, k{j}, u;
        shr.s32 v, v, 8;
        add.u32 v, v, u;
        mad.lo.u32 ad, v, 4, $1;
        add.u32 ix, off, {j};
        setp.ge.u32 skip, ix, live;
        {op.format(j)}""" for j in range(8))
        return f"""
        shl.b32 off, th, 3;
        mad.lo.u32 rd, bank, 256, ta;
    CHUNK{phase}:
        and.b32 ix, off, -256;
        setp.ge.u32 skip, ix, live;
        @skip bra FINISH{phase};
        tcgen05.ld.sync.aligned.32x32b.x8.b32 {{k0,k1,k2,k3,k4,k5,k6,k7}}, [rd];
        tcgen05.wait::ld.sync.aligned;
        {keys}
        add.u32 rd, rd, 40;
        add.u32 off, off, 5120;
        bra CHUNK{phase};
    FINISH{phase}:"""
    scan = "".join(f"shfl.sync.up.b32 z|ok, x, {j}, 0, -1; @ok add.u32 x, x, z;" for j in (1,2,4,8,16))
    atom = "".join(f"""
        mov.u32 d{j}, 0;
        setp.ne.u32 ok, c{j}, 0;
        @ok atom.global.add.u32 d{j}, [g+{133120+1024*j}], c{j};""" for j in range(8))
    commit = "".join(f"""
        add.u32 u, d{j}, c{j};
        setp.le.u32 ok, u, lim{j};
        @ok bra FIT{j};
        atom.global.add.u32 u, [$4+141316], 1;
        mad.lo.u32 z, u, 4, $5;
        mad.wide.u32 dst, z, 4, $3;
        mad.lo.u32 u, tid, 4, {1024*(j//4)+j%4};
        mov.u32 z, d{j};
        add.u32 d{j}, p, $6;
        add.u32 d{j}, d{j}, a{j};
        st.global.v4.u32 [dst], {{u,z,d{j},c{j}}};
    FIT{j}:
        sub.u32 d{j}, d{j}, a{j};""" for j in range(8))
    emit = ""
    for j in range(3):
        if tile % 3072 and j >= ((tile+1023)//1024-1)%3:
            emit += f"""
        setp.ge.s32 skip, begin, {tile-j*1024};
        @skip bra EMITTED;"""
        emit += f"""
        add.u32 ix, begin, {1024*j};
        setp.ge.u32 skip, ix, live;
        @skip bra EMITTED;
        ld.shared.u32 key, [rd+{4096*j}];
        shr.s32 u, key, 23;
        mad.lo.u32 ad, u, 4, $1;
        ld.shared.u32 v, [ad+17536];
        and.b32 u, v, 31;
        shr.s32 u, key, u;
        shr.s32 v, v, 8;
        add.u32 v, v, u;
        setp.ge.u32 skip, ix, live;
        mad.lo.u32 ad, v, 4, $1;
        ld.shared.u32 u, [ad+8192];
        add.u32 ix, ix, u;
        mad.wide.u32 dst, ix, 4, $3;
        @!skip st.global.cs.u32 [dst+18944], key;"""
    return f"""{{
        .reg .u32 th, tid, bank, iter, p, slot, addr, inputpos, live, ix, off, rd, u, v, ad, ta;
        .reg .u32 k<8>, id<28>, c<8>, d<8>, lim<8>, a<8>, ptr, w, lane, x, z, sums, here, begin, key;
        .reg .u64 src, dst, g;
        .reg .pred ok, skip, worker;
        mov.u32 th, %tid.x;
        add.u32 slot, $1, 157856;
        bar.sync 0;
        ld.shared.u32 addr, [slot];
        mov.u32 p, $8;
        mov.u32 iter, 0;
        setp.ge.u32 skip, p, $7;
        @skip bra JOIN;
        and.b32 ta, th, 96;
        shl.b32 ta, ta, 16;
        add.u32 ta, ta, addr;
        sub.u32 tid, th, 640;
        shr.u32 w, th, 7;
        setp.ge.u32 worker, th, 640;
        @worker sub.u32 w, w, 5;
        mad.lo.u32 ta, w, 8, ta;
        mad.lo.u32 ptr, th, 16, $1;
        @worker sub.u32 ptr, ptr, 2048;
        bra NEXT;
    STAGE:
        add.u32 inputpos, p, $9;
        setp.ge.u32 skip, inputpos, $7;
        @skip bra DELEGATE;
        xor.b32 rd, rd, 256;
    FILL:
        tcgen05.fence::after_thread_sync;
        sub.u32 live, $7, inputpos;
        min.u32 live, live, {tile};
        shl.b32 off, tid, 3;
        add.u32 ix, off, inputpos;
        mad.wide.u32 src, ix, 4, $2;
        mov.u32 lane, 0;
    LOAD:
        {producer}
        add.u32 lane, lane, {burst*3072};
        add.u32 off, off, {burst*3072};
        add.u64 src, src, {burst*12288};
        add.u32 rd, rd, {burst*24};
        setp.lt.u32 ok, lane, {capacity};
        @ok bra LOAD;
        tcgen05.wait::st.sync.aligned;
        tcgen05.fence::before_thread_sync;
    DELEGATE:
        setp.ge.u32 skip, tid, 256;
        @skip bra EMIT;
        mad.wide.u32 g, tid, 4, $4;
        barrier.sync 3, 768;
        ld.shared.v4.u32 {{c0,a0,c1,a1}}, [ptr+0];
        ld.shared.v4.u32 {{c2,a2,c3,a3}}, [ptr+149760];
        ld.shared.v4.u32 {{c4,a4,c5,a5}}, [ptr+4096];
        ld.shared.v4.u32 {{c6,a6,c7,a7}}, [ptr+153856];
        {atom}
        ld.shared.v4.u32 {{lim0,lim1,lim2,lim3}}, [ptr+141440];
        ld.shared.v4.u32 {{lim4,lim5,lim6,lim7}}, [ptr+145536];
        {commit}
        st.shared.v4.u32 [ptr+0], {{d0,d1,d2,d3}};
        st.shared.v4.u32 [ptr+4096], {{d4,d5,d6,d7}};
        bra EMIT;
    NEXT:
        and.b32 bank, iter, 1;
        mad.lo.u32 rd, bank, 256, ta;
        @worker bra STAGE;
        shl.b32 off, th, 3;
        sub.u32 live, $7, p;
        min.u32 live, live, {tile};
        setp.lt.u32 ok, th, 512;
        @ok st.shared.v4.u32 [ptr], {{0,0,0,0}};
        barrier.sync 1, 640;
        tcgen05.fence::after_thread_sync;
        setp.lt.u32 skip, live, {tile};
        @skip bra LAST;
        {part(0)}
        barrier.sync 1, 640;
        setp.ge.u32 skip, th, 512;
        @skip bra RESERVED;
        ld.shared.v4.u32 {{c0,c1,c2,c3}}, [ptr];
        add.u32 x, c0, c1;
        add.u32 z, c2, c3;
        add.u32 x, x, z;
        and.b32 lane, th, 31;
        shr.u32 w, th, 5;
        redux.sync.add.u32 u, x, -1;
        add.u32 sums, $1, 16384;
        mad.lo.u32 here, w, 4, sums;
        setp.eq.u32 ok, lane, 0;
        @ok st.shared.u32 [here], u;
        barrier.sync 2, 512;
        mad.lo.u32 here, lane, 4, sums;
        setp.lt.u32 ok, lane, w;
        mov.u32 u, 0;
        @ok ld.shared.u32 u, [here];
        {scan}
        redux.sync.add.u32 u, u, -1;
        sub.u32 a3, x, c3;
        add.u32 a3, a3, u;
        sub.u32 a2, a3, c2;
        sub.u32 a1, a2, c1;
        sub.u32 a0, a1, c0;
        add.u32 sums, $1, 18560;
        mad.lo.u32 x, a0, 4, sums;
        mad.lo.u32 z, a1, 4, sums;
        mad.lo.u32 u, a2, 4, sums;
        mad.lo.u32 v, a3, 4, sums;
        st.shared.v4.u32 [ptr], {{x,z,u,v}};
        st.shared.v4.u32 [ptr+8192], {{c0,a0,c1,a1}};
        st.shared.v4.u32 [ptr+157952], {{c2,a2,c3,a3}};
        barrier.arrive 3, 768;
    RESERVED:
        barrier.sync 1, 640;
        {part(1)}
        tcgen05.fence::before_thread_sync;
        bra EMIT;
    LAST:
        {tail(0)}
        barrier.sync 1, 640;
        setp.ge.u32 skip, th, 512;
        @skip bra TRESERVED;
        ld.shared.v4.u32 {{c0,c1,c2,c3}}, [ptr];
        add.u32 x, c0, c1;
        add.u32 z, c2, c3;
        add.u32 x, x, z;
        and.b32 lane, th, 31;
        shr.u32 w, th, 5;
        redux.sync.add.u32 u, x, -1;
        add.u32 sums, $1, 16384;
        mad.lo.u32 here, w, 4, sums;
        setp.eq.u32 ok, lane, 0;
        @ok st.shared.u32 [here], u;
        barrier.sync 2, 512;
        mad.lo.u32 here, lane, 4, sums;
        setp.lt.u32 ok, lane, w;
        mov.u32 u, 0;
        @ok ld.shared.u32 u, [here];
        {scan}
        redux.sync.add.u32 u, u, -1;
        sub.u32 a3, x, c3;
        add.u32 a3, a3, u;
        sub.u32 a2, a3, c2;
        sub.u32 a1, a2, c1;
        sub.u32 a0, a1, c0;
        add.u32 sums, $1, 18560;
        mad.lo.u32 x, a0, 4, sums;
        mad.lo.u32 z, a1, 4, sums;
        mad.lo.u32 u, a2, 4, sums;
        mad.lo.u32 v, a3, 4, sums;
        st.shared.v4.u32 [ptr], {{x,z,u,v}};
        st.shared.v4.u32 [ptr+8192], {{c0,a0,c1,a1}};
        st.shared.v4.u32 [ptr+157952], {{c2,a2,c3,a3}};
        barrier.arrive 3, 768;
    TRESERVED:
        barrier.sync 1, 640;
        {tail(1)}
        tcgen05.fence::before_thread_sync;
    EMIT:
        bar.sync 0;
        sub.u32 live, $7, p;
        min.u32 live, live, {tile};
        mov.u32 begin, th;
        mad.lo.u32 rd, th, 4, $1;
        add.u32 rd, rd, 18560;
    STORE:
        {emit}
        add.u32 rd, rd, {3*4096};
        add.u32 begin, begin, {3*1024};
        setp.lt.u32 skip, begin, {tile};
        @skip bra STORE;
    EMITTED:
        bar.sync 0;
        add.u32 iter, iter, 1;
        add.u32 p, p, $9;
        setp.lt.u32 ok, p, $7;
        @ok bra NEXT;
    JOIN:
        bar.sync 0;
        setp.lt.u32 ok, th, 32;
        @ok tcgen05.dealloc.cta_group::1.sync.aligned.b32 addr, 512;
        mov.u32 $0, 0;
    }}"""


@gluon.jit
def _distribute(X, Table, State, Offset, Pool, n, Scale, TILE: gl.constexpr, ALIGNED: gl.constexpr):
    Bounds, Flags = Table + 512, State + 35328
    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    t = _idx(1024)
    sm = gl.inline_asm_elementwise(".shared .align 128 .b8 bins[166144]; mov.u32 $0, bins;",
                                   "=r,r", [pid], gl.int32, is_pure=False, pack=1)
    zero = gl.inline_asm_elementwise(_prime(TILE, ALIGNED, 1), "=r,r,l,l,r,r,l,l,r",
                                       [sm, X, Flags, n, pid * TILE, Bounds, Table, Scale], gl.int32, is_pure=False, pack=1)
    nb = gl.load(Flags + zero)
    bins = _idx(2048, 2)
    _write(sm + 149632 + bins * 4, gl.load(Bounds + zero + bins + 1, bins < nb, 2147483647))
    gl.inline_asm_elementwise("""{
        .reg .pred yes;
        setp.lt.u32 yes, $3, 512;
        @yes st.shared.u32 [$1], $2;
        mov.u32 $0, 0;
    }""", "=r,r,r,r", [sm + 16512 + t * 4, gl.load(Table + zero + t, t < 512, 0), t], gl.int32, is_pure=False, pack=1)
    gl.inline_asm_elementwise(_pipeline(TILE, ALIGNED), "=r,r,l,l,l,r,r,r,r,r",
                              [sm, X, Table, State, Offset, Pool, n, pid * TILE, grid * TILE], gl.int32, is_pure=False, pack=1)


@gluon.jit
def _tiles(sm, Src, Y, m, base, shift, T: gl.constexpr):
    lane = _idx(T)
    j = _idx(1024)
    addr = sm + 4 * j
    _write(addr + 143360, 0)
    _write(addr, 0)
    gl.barrier()
    for t in range(0, m, T):
        i = t + lane
        key = gl.load(Src + i, i < m, 0x7fffffff)
        rel = gl.where(i < m, key - base, 0)
        group = rel >> shift
        cell = sm + 4 * (group >> 3)
        digit = (group & 7) * 4
        one = 1 << digit
        old = _inc(gl.where(i < m, cell, sm + 4 * (i & 1023)), gl.where(i < m, one, 0))
        rank = (old >> digit) & 15
        tag = gl.inline_asm_elementwise("mad.lo.u32 $0, $1, 16, $2;", "=r,r,r", [rel, rank], gl.int32, is_pure=True, pack=1)
        gl.inline_asm_elementwise("""{
            .reg .u32 t, v;
            .reg .pred p;
            redux.sync.max.s32 v, $2, -1;
            mov.u32 t, %laneid;
            setp.eq.u32 p, t, 0;
            @p red.shared.max.s32 [$1], v;
            mov.u32 $0, 0;
        }""", "=r,r,r", [sm + 143360 + (i & 0), gl.where(i < m, tag & 15, 0)], gl.int32, is_pure=False, pack=1)
        _write(sm + 69632 + 4 * i, tag)
        _write(sm + 102400 + 4 * i, group)
    gl.barrier()
    largest = _read(sm + 143360)
    if (largest >= 15) & (shift > 4):
        _write(addr + 135168, 2147483647)
        _write(addr + 139264, 0)
        gl.barrier()
        for t in range(0, m, T):
            i = t + lane
            rel = gl.load(Src + i, i < m, base) - base
            gl.inline_asm_elementwise("""{
                .reg .u32 v, t;
                .reg .pred p;
                mov.u32 t, %laneid;
                setp.eq.u32 p, t, 0;
                redux.sync.min.s32 v, $2, -1;
                @p red.shared.min.s32 [$1+135168], v;
                redux.sync.max.s32 v, $3, -1;
                @p red.shared.max.s32 [$1+139264], v;
                mov.u32 $0, 0;
            }""", "=r,r,r,r", [sm + (i & 0), gl.where(i < m, rel, 2147483647), rel], gl.int32, is_pure=False, pack=1)
        gl.barrier()
        low = _read(sm + 135168)
        high = _read(sm + 139264)
        factor = gl.inline_asm_elementwise("div.u32 $0, 0xffffffff, $1;", "=r,r", [high - low + 1], gl.int32, is_pure=True, pack=1)
        _write(addr + 143360, 0)
        _write(addr, 0)
        gl.barrier()
        for t in range(0, m, T):
            i = t + lane
            key = gl.load(Src + i, i < m, 0x7fffffff)
            rel = gl.where(i < m, key - base, 0)
            group = gl.inline_asm_elementwise("""{
                .reg .u32 p;
                mul.lo.u32 p, $1, $2;
                shr.u32 $0, p, 19;
            }""", "=r,r,r", [gl.where(i < m, rel - low, 0), factor], gl.int32, is_pure=True, pack=1)
            cell = sm + 4 * (group >> 3)
            digit = (group & 7) * 4
            one = 1 << digit
            old = _inc(gl.where(i < m, cell, sm + 4 * (i & 1023)), gl.where(i < m, one, 0))
            rank = (old >> digit) & 15
            tag = gl.inline_asm_elementwise("mad.lo.u32 $0, $1, 16, $2;", "=r,r,r", [rel, rank], gl.int32, is_pure=True, pack=1)
            gl.inline_asm_elementwise("""{
                .reg .u32 t, v;
                .reg .pred p;
                redux.sync.max.s32 v, $2, -1;
                mov.u32 t, %laneid;
                setp.eq.u32 p, t, 0;
                @p red.shared.max.s32 [$1], v;
                mov.u32 $0, 0;
            }""", "=r,r,r", [sm + 143360 + (i & 0), gl.where(i < m, tag & 15, 0)], gl.int32, is_pure=False, pack=1)
            _write(sm + 69632 + 4 * i, tag)
            _write(sm + 102400 + 4 * i, group)
        gl.barrier()
        largest = _read(sm + 143360)
    if largest >= 15:
        scan = sm + 4 * _idx(2048, 2)
        for t in range(0, (m + T - 1) & -T, T):
            i = t + lane
            _write(sm + 32768 + 4 * i, gl.where(i < m, gl.load(Src + i, i < m, base) - base, 2147483647))
        gl.barrier()
        for s in range(0, 24, 3):
            _write(scan, 0)
            gl.barrier()
            for t in range(0, (m + T - 1) & -T, T):
                i = t + lane
                key = _read(sm + 32768 + 4 * i)
                digit = (key >> s) & 7
                binaddr = sm + 4 * (digit * 256 + (i >> 5))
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
                }""", "=r,r,r", [digit, binaddr], gl.int32, is_pure=False, pack=1)
                _write(sm + 69632 + 4 * i, (binaddr << 5) | rank)
            gl.barrier()
            count = _read(scan)
            _write(scan, _scan(count) - count)
            gl.barrier()
            for t in range(0, (m + T - 1) & -T, T):
                i = t + lane
                token = _read(sm + 69632 + 4 * i)
                dest = _read(token >> 5) + (token & 31)
                _write(sm + 102400 + 4 * dest, _read(sm + 32768 + 4 * i))
            gl.barrier()
            for t in range(0, (m + T - 1) & -T, T):
                i = t + lane
                _write(sm + 32768 + 4 * i, _read(sm + 102400 + 4 * i))
            gl.barrier()
        for t in range(0, m, T):
            i = t + lane
            gl.store(Y + i, _flip(_read(sm + 32768 + 4 * i) + base), i < m)
    else:
        cnt = _digits(_read(addr))
        _write(addr + 4096, _scan(cnt) - cnt)
        gl.barrier()
        for t in range(0, m, T):
            i = t + lane
            tag = _read(sm + 69632 + 4 * i)
            group = _read(sm + 102400 + 4 * i)
            cell = sm + 4 * (group >> 3)
            one = 1 << ((group & 7) * 4)
            rank = tag & 15
            lo = _read(cell + 4096) + _digits(_read(cell) & (one - 1))
            _write(sm + 32768 + 4 * gl.where(i < m, lo + rank, i), gl.where(i < m, tag, 2147483647))
            _write(sm + 102400 + 4 * i, lo)
        _write(sm + 32768 + 4 * (((m + T - 1) & -T) + j), 2147483647)
        gl.barrier()
        for t in range(0, m, T):
            i = t + lane
            tag = _read(sm + 69632 + 4 * i)
            lo = _read(sm + 102400 + 4 * i)
            pos = lo
            for k in range(0, largest + 1, 2):
                x = _read(sm + 32768 + 4 * (lo + k))
                y = _read(sm + 32768 + 4 * (lo + k + 1))
                pos += (x < tag).to(gl.int32) + (y < tag).to(gl.int32)
            _write(sm + 4 * gl.where(i < m, pos, i), (tag >> 4) + base)
        gl.barrier()
        for t in range(0, m, T):
            i = t + lane
            gl.store(Y + i, _flip(_read(sm + 4 * i)), i < m)


@gluon.jit
def _pair_scan(sm, x):
    return gl.inline_asm_elementwise("""{
        .reg .u32 a, b, t, w, p, lane, warp;
        .reg .pred ok;
        mov.u32 lane, %laneid;
        mov.u32 warp, %tid.x;
        shr.u32 warp, warp, 5;
        add.u32 a, $2, $3;
        mov.u32 b, a;
        shfl.sync.up.b32 t|ok, b, 1, 0, -1;
        @ok add.u32 b, b, t;
        shfl.sync.up.b32 t|ok, b, 2, 0, -1;
        @ok add.u32 b, b, t;
        shfl.sync.up.b32 t|ok, b, 4, 0, -1;
        @ok add.u32 b, b, t;
        shfl.sync.up.b32 t|ok, b, 8, 0, -1;
        @ok add.u32 b, b, t;
        shfl.sync.up.b32 t|ok, b, 16, 0, -1;
        @ok add.u32 b, b, t;
        mad.lo.u32 p, warp, 4, $4;
        setp.eq.u32 ok, lane, 31;
        @ok st.shared.u32 [p], b;
        bar.sync 0;
        mad.lo.u32 p, lane, 4, $4;
        ld.shared.u32 w, [p];
        shfl.sync.up.b32 t|ok, w, 1, 0, -1;
        @ok add.u32 w, w, t;
        shfl.sync.up.b32 t|ok, w, 2, 0, -1;
        @ok add.u32 w, w, t;
        shfl.sync.up.b32 t|ok, w, 4, 0, -1;
        @ok add.u32 w, w, t;
        shfl.sync.up.b32 t|ok, w, 8, 0, -1;
        @ok add.u32 w, w, t;
        shfl.sync.up.b32 t|ok, w, 16, 0, -1;
        @ok add.u32 w, w, t;
        shfl.sync.idx.b32 t, w, 31, 31, -1;
        mov.u32 p, %tid.x;
        setp.eq.u32 ok, p, 0;
        @ok st.shared.u32 [$4+448], t;
        bar.sync 0;
        shfl.sync.idx.b32 w, w, warp, 31, -1;
        shfl.sync.idx.b32 t, b, 31, 31, -1;
        sub.u32 w, w, t;
        add.u32 b, b, w;
        sub.u32 $0, b, $3;
        mov.u32 $1, b;
    }""", "=r,=r,r,r,r,r", [x, sm + (x & 0)], gl.int32, is_pure=False, pack=2)


@gluon.constexpr_function
def _workers():
    n = 512
    terms=1024//n
    warps=n//32
    count=''
    scatter=''
    for first in range(0,8192,1024):
        if first:
            for label in ['count','scatter']:
                code=f'''
        setp.le.u32 p, m, {first};
        @p bra END{label};'''
                if label=='count':count+=code
                else:scatter+=code
        for k in range(first//n,(first+1024)//n):
            count+=f'''
        add.u32 i, tid, {k*n};
        setp.lt.u32 p, i, m;
        mov.u32 h{k}, base;
        @p ld.global.u32 h{k}, [x+{4*k*n}];'''
        for k in range(first//n,(first+1024)//n):
            count+=f'''
        add.u32 i, tid, {k*n};
        setp.lt.u32 p, i, m;
        sub.u32 h{k}, h{k}, base;
        shr.u32 cell, h{k}, shift;
        shr.u32 a, cell, 3;
        mad.lo.u32 a, a, 4, sm;
        and.b32 bit, cell, 7;
        shl.b32 bit, bit, 2;
        shl.b32 one, 1, bit;
        mov.u32 old, 0;
        @p atom.shared.add.u32 old, [a], one;
        shr.u32 old, old, bit;
        and.b32 old, old, 15;
        max.u32 peak, peak, old;
        mad.lo.u32 h{k}, h{k}, 16, old;'''
            scatter+=f'''
        shr.u32 cell, h{k}, widened;
        shr.u32 a, cell, 3;
        mad.lo.u32 a, a, 4, sm;
        ld.shared.u32 old, [a];
        ld.shared.u32 pos, [a+4096];
        and.b32 bit, cell, 7;
        shl.b32 bit, bit, 2;
        shl.b32 one, 1, bit;
        sub.u32 one, one, 1;
        and.b32 old, old, one;
        shr.u32 t, old, 4;
        and.b32 t, t, 0x0f0f0f0f;
        and.b32 old, old, 0x0f0f0f0f;
        add.u32 t, t, old;
        dp4a.u32.u32 pos, t, 0x01010101, pos;
        and.b32 t, h{k}, 15;
        add.u32 pos, pos, t;
        mad.lo.u32 a, pos, 4, sm;
        add.u32 i, tid, {k*n};
        setp.lt.u32 p, i, m;
        @p st.shared.u32 [a+8192], h{k};'''
    scan='\n'.join(f'        shfl.sync.up.b32 t|p, sum, {d}, 0, -1; @p add.u32 sum, sum, t;' for d in [1,2,4,8,16])
    prefix=''
    output=''
    for k in range(terms):
        prefix+=f'''
        ld.shared.u32 r{k}, [ptr+{4*k}];
        shr.u32 t, r{k}, 4;
        and.b32 t, t, 0x0f0f0f0f;
        and.b32 r{k}, r{k}, 0x0f0f0f0f;
        add.u32 r{k}, r{k}, t;
        dp4a.u32.u32 r{k}, r{k}, 0x01010101, 0;
        add.u32 sum, sum, r{k};'''
        output+=f'''
        st.shared.u32 [ptr+{4096+4*k}], off;
        add.u32 off, off, r{k};'''
    return f"""{{
        .reg .u32 th, tid, part, bid, sm, ctrl, warp, lane, job, m, start, out, info, base, shift, widened;
        .reg .u32 peak, t, a, ptr, i, cell, one, bit, old, pos, sum, off, subtotal, tag, lo, key, k, val, v;
        .reg .u32 retry, mn, mx, extent, span, step, unit, gap, peer, right;
        .reg .u32 h<{8192//n}>, r<{terms}>;
        .reg .u64 x, y, dst;
        .reg .pred p, first, active, head;
        mov.u32 th, %tid.x;
        and.b32 tid, th, {n-1};
        shr.u32 part, th, {n.bit_length()-1};
        add.u32 bid, part, 1;
        mad.lo.u32 sm, part, 40960, $1;
        mad.lo.u32 ctrl, part, 32, $1;
        add.u32 ctrl, ctrl, 163840;
        and.b32 lane, tid, 31;
        shr.u32 warp, tid, 5;
        setp.eq.u32 first, tid, 0;
        setp.eq.u32 head, lane, 0;
        mov.u32 job, $5;
        setp.eq.u32 p, part, 0;
        @p bra CHECKJOB;
    CLAIM:
        @first atom.relaxed.gpu.global.add.u32 job, [$4+800], 1;
        @first add.u32 job, job, 148;
        @first st.shared.u32 [ctrl], job;
        barrier.sync bid, {n};
        ld.shared.u32 job, [ctrl];
    CHECKJOB:
        setp.ge.u32 p, job, $6;
        @p bra EXITJOBS;
    DESC:
        mad.lo.u32 a, job, 16, $1;
        ld.shared.v4.u32 {{start,m,out,info}}, [a+163968];
        mad.wide.u32 x, start, 4, $2;
        mad.wide.u32 x, tid, 4, x;
        mad.wide.u32 y, out, 4, $3;
        shl.b32 base, info, 6;
        and.b32 base, base, 0xfffe0000;
        sub.u32 base, base, 0x80000000;
        shr.u32 shift, info, 26;
        clz.b32 shift, shift;
        sub.u32 shift, 36, shift;
        mov.u32 retry, 0;
    RECOUNT:
        add.u32 widened, shift, 4;
        mov.u32 peak, 0;
        @first st.shared.u32 [ctrl+4], 0;
        mad.lo.u32 ptr, tid, {4*terms}, sm;
        st.shared.v{terms}.u32 [ptr], {{{','.join('0' for _ in range(terms))}}};
        barrier.sync bid, {n};
        {count}
    ENDcount:
        redux.sync.max.u32 peak, peak, -1;
        @head red.shared.max.u32 [ctrl+4], peak;
        barrier.sync bid, {n};
        ld.shared.u32 peak, [ctrl+4];
        setp.ge.u32 p, peak, 15;
        @p bra REPAIR;
        mov.u32 sum, 0;
        {prefix}
        mov.u32 subtotal, sum;
        {scan}
        sub.u32 off, sum, subtotal;
        mad.lo.u32 a, warp, 4, sm;
        setp.eq.u32 p, lane, 31;
        @p st.shared.u32 [a+8192], sum;
        barrier.sync bid, {n};
        mov.u32 sum, 0;
        mad.lo.u32 a, lane, 4, sm;
        setp.lt.u32 p, lane, {warps};
        @p ld.shared.u32 sum, [a+8192];
        mov.u32 subtotal, sum;
        {scan}
        sub.u32 sum, sum, subtotal;
        shfl.sync.idx.b32 t, sum, warp, 31, -1;
        add.u32 off, off, t;
        {output}
        barrier.sync bid, {n};
        {scatter}
    ENDscatter:
        barrier.sync bid, {n};
        mov.u32 i, tid;
    EMIT:
        setp.lt.u32 active, i, m;
        mad.lo.u32 a, i, 4, sm;
        mov.u32 tag, 0;
        @active ld.shared.u32 tag, [a+8192];
        and.b32 t, tag, 15;
        sub.u32 lo, i, t;
        mov.u32 pos, lo;
        mad.lo.u32 a, lo, 4, sm;
        mov.u32 k, 0;
    COMPARE:
        add.u32 t, lo, k;
        setp.lt.and.u32 p, t, m, active;
        mov.u32 val, -1;
        @p ld.shared.u32 val, [a+8192];
        setp.lt.u32 p, val, tag;
        @p add.u32 pos, pos, 1;
        add.u32 a, a, 4;
        add.u32 k, k, 1;
        setp.le.u32 p, k, peak;
        @p bra COMPARE;
        shr.u32 key, tag, 4;
        add.u32 key, key, base;
        shr.s32 t, key, 31;
        and.b32 t, t, 0x7fffffff;
        xor.b32 key, key, t;
        mad.wide.u32 dst, pos, 4, y;
        @active st.global.u32 [dst], key;
        add.u32 i, i, {n};
        sub.u32 t, i, tid;
        setp.lt.u32 p, t, m;
        @p bra EMIT;
        bra RETIRE;
    REPAIR:
        setp.ne.u32 p, retry, 0;
        @p bra NETWORK;
        @first st.shared.u32 [ctrl+8], 0xffffffff;
        @first st.shared.u32 [ctrl+12], 0;
        mov.u32 mn, -1;
        mov.u32 mx, 0;
        mov.u32 k, 0;
    RANGE:
        add.u32 i, k, tid;
        mad.wide.u32 dst, k, 4, x;
        setp.lt.u32 active, i, m;
        @active ld.global.u32 key, [dst];
        @active sub.u32 key, key, base;
        @active min.u32 mn, mn, key;
        @active max.u32 mx, mx, key;
        add.u32 k, k, {n};
        setp.lt.u32 p, k, m;
        @p bra RANGE;
        redux.sync.min.u32 mn, mn, -1;
        redux.sync.max.u32 mx, mx, -1;
        barrier.sync bid, {n};
        @head red.shared.min.u32 [ctrl+8], mn;
        @head red.shared.max.u32 [ctrl+12], mx;
        barrier.sync bid, {n};
        ld.shared.u32 mn, [ctrl+8];
        ld.shared.u32 mx, [ctrl+12];
        sub.u32 span, mx, mn;
        add.u32 base, base, mn;
        setp.eq.u32 p, span, 0;
        @p bra CONSTANT;
        clz.b32 t, span;
        sub.s32 shift, 19, t;
        max.s32 shift, shift, 0;
        mov.u32 retry, 1;
        bra RECOUNT;
    CONSTANT:
        shr.s32 t, base, 31;
        and.b32 t, t, 0x7fffffff;
        xor.b32 key, base, t;
        mov.u32 k, 0;
    FILL:
        add.u32 i, k, tid;
        mad.wide.u32 dst, i, 4, y;
        setp.lt.u32 p, i, m;
        @p st.global.u32 [dst], key;
        add.u32 k, k, {n};
        setp.lt.u32 p, k, m;
        @p bra FILL;
        bra RETIRE;
    NETWORK:
        sub.u32 t, m, 1;
        clz.b32 t, t;
        sub.u32 t, 32, t;
        shl.b32 extent, 1, t;
        shr.u32 unit, extent, 1;
        mov.u32 k, 0;
    SEED:
        add.u32 i, k, tid;
        mad.wide.u32 dst, k, 4, x;
        mov.u32 key, 0x7fffffff;
        setp.lt.u32 p, i, m;
        @p ld.global.u32 key, [dst];
        mad.lo.u32 a, i, 4, sm;
        setp.lt.u32 p, i, extent;
        @p st.shared.u32 [a+8192], key;
        add.u32 k, k, {n};
        setp.lt.u32 p, k, extent;
        @p bra SEED;
        barrier.sync bid, {n};
        mov.u32 step, 2;
    LEVEL:
        shr.u32 gap, step, 1;
    PAIRS:
        mov.u32 k, 0;
    EXCHANGE:
        add.u32 i, k, tid;
        setp.lt.u32 active, i, unit;
        sub.u32 t, gap, 1;
        and.b32 t, i, t;
        shl.b32 i, i, 1;
        sub.u32 i, i, t;
        add.u32 peer, i, gap;
        mad.lo.u32 a, i, 4, sm;
        mad.lo.u32 right, peer, 4, sm;
        @active ld.shared.s32 key, [a+8192];
        @active ld.shared.s32 val, [right+8192];
        and.b32 t, i, step;
        setp.eq.u32 p, t, 0;
        @active min.s32 mn, key, val;
        @active max.s32 mx, key, val;
        @active selp.b32 key, mn, mx, p;
        @active selp.b32 val, mx, mn, p;
        @active st.shared.s32 [a+8192], key;
        @active st.shared.s32 [right+8192], val;
        add.u32 k, k, {n};
        setp.lt.u32 p, k, unit;
        @p bra EXCHANGE;
        barrier.sync bid, {n};
        shr.u32 gap, gap, 1;
        setp.ne.u32 p, gap, 0;
        @p bra PAIRS;
        shl.b32 step, step, 1;
        setp.le.u32 p, step, extent;
        @p bra LEVEL;
        mov.u32 k, 0;
    COPY:
        add.u32 i, k, tid;
        mad.lo.u32 a, i, 4, sm;
        setp.lt.u32 active, i, m;
        @active ld.shared.u32 key, [a+8192];
        @active shr.s32 t, key, 31;
        @active and.b32 t, t, 0x7fffffff;
        @active xor.b32 key, key, t;
        mad.wide.u32 dst, i, 4, y;
        @active st.global.u32 [dst], key;
        add.u32 k, k, {n};
        setp.lt.u32 p, k, m;
        @p bra COPY;
    RETIRE:
        barrier.sync bid, {n};
    NEXTJOB:
        bra CLAIM;
    EXITJOBS:
        mov.u32 $0, 0;
    }}"""


@gluon.jit
def _handoff(Work, State, Y, Offset, Backup):
    Tmp, Bounds, Cells, Log = Work + 4736, Work + 512, Work + 2561, Work + Offset
    Front, Flags = State + 33280, State + 35328
    Y = Y.to(gl.pointer_type(gl.int32))
    pid = gl.program_id(0)
    sm = gl.inline_asm_elementwise(".shared .align 128 .b8 jobsbuf[196864]; mov.u32 $0, jobsbuf;",
                                   "=r,r", [pid], gl.int32, is_pure=False, pack=1)
    nb = gl.load(Flags)
    slots = _idx(2048, 2)
    valid = slots < nb
    lo = gl.load(Bounds + slots, valid, 0)
    hi = gl.load(Bounds + slots + 1, valid, 0)
    end = gl.load(Front + _plane(slots), valid, 0)
    job = pid
    lengths = gl.where(valid, end - lo, 0)
    offsets = _pair_scan(sm + 8192, lengths) - lengths
    cell = gl.load(Cells + slots, valid, 0)
    width = gl.load(Cells + slots + 1, valid, 0) - cell
    single = width == 1
    ready = (lengths > 0) & ((lengths <= 8192) | single) & (end <= hi)
    dense = lengths > 8192
    record = sm + 32768 + 16 * slots
    gl.inline_asm_elementwise("st.shared.v4.u32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;",
                              "=r,r,r,r,r,r", [record, lo, lengths, offsets, ((width - 1) << 26) | (cell << 11) | slots], gl.int32, is_pure=False, pack=1)
    share = _read(sm + 8640) // 148
    priority = gl.where(dense, lengths > share >> 3, lengths > share >> 8)
    code = gl.where(ready, gl.where(dense, 65536, 1), 0)
    high = gl.where(priority, code, 0)
    prefix = _pair_scan(sm + 8320, code)
    front = _pair_scan(sm + 8448, high)
    total = _read(sm + 8768)
    rank = gl.where(priority, front, _read(sm + 8896) + prefix - front)
    pos = gl.where(dense, rank >> 16, (total >> 16) + (rank & 65535)) - 1
    pending = gl.sum(((lengths > 0) & ~ready).to(gl.int32), 0)
    if (job == 0) & (pending != 0):
        gl.atomic_add(Flags + 2249, 1, sem="relaxed")
    records = gl.load(Flags + 1)
    if pid < records:
        _write(sm + 4 * slots, _read(record + 8))
        gl.barrier()
        for r in range(pid, records, gl.num_programs(0)):
            run_b = gl.load(Log + 4 * r)
            start = gl.load(Log + 4 * r + 1)
            off = gl.load(Log + 4 * r + 2)
            size = gl.load(Log + 4 * r + 3)
            run_lo = gl.load(Bounds + run_b)
            run_hi = gl.load(Bounds + run_b + 1)
            dst = Backup + _read(sm + 4 * run_b)
            i = _idx(1024)
            for p in range(0, size, 1024):
                j = p + i
                gl.store(Tmp + dst + (start - run_lo) + j, gl.load(Tmp + off + j, j < size, 0), j < size)
            if start <= run_hi:
                for p in range(0, start - run_lo, 1024):
                    j = p + i
                    gl.store(Tmp + dst + j, gl.load(Tmp + run_lo + j, j < start - run_lo, 0), j < start - run_lo)
        gl.barrier()
    gl.inline_asm_elementwise("""{
        .reg .pred p;
        .reg .u32 t;
        mov.u32 t, %tid.x;
        setp.lt.u32 p, t, 32;
        @p tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$1], 256;
        @p tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
        mov.u32 $0, 0;
    }""", "=r,r", [sm + 196736], gl.int32, is_pure=False, pack=1)
    lo, lengths, offsets, info = gl.inline_asm_elementwise(
        "ld.shared.v4.u32 {$0,$1,$2,$3}, [$4];", "=r,=r,=r,=r,r", [record],
        (gl.int32, gl.int32, gl.int32, gl.int32), is_pure=False, pack=1)
    jobs = sm + 163968
    gl.inline_asm_elementwise("""{
        .reg .pred valid;
        setp.ne.u32 valid, $6, 0;
        @valid st.shared.v4.u32 [$1], {$2,$3,$4,$5};
        mov.u32 $0, 0;
    }""", "=r,r,r,r,r,r,r", [jobs + 16 * pos, lo, lengths, offsets, info, code],
                              gl.int32, is_pure=False, pack=1)
    gl.barrier()
    while job < (total >> 16):
        start, m, offset, tag = gl.inline_asm_elementwise(
            "ld.shared.v4.u32 {$0,$1,$2,$3}, [$4];", "=r,=r,=r,=r,r", [jobs + 16 * job],
            (gl.int32, gl.int32, gl.int32, gl.int32), is_pure=False, pack=1)
        bucket = tag & 2047
        base = ((tag >> 11) - 16384) << 17
        out = Y + offset
        made = _count_expand(sm, Tmp + gl.multiple_of(start, 4), out, m, base, True)
        if made != m:
            gl.store(Flags + 201 + bucket, 1)
            gl.atomic_add(Flags + 2249, 1, sem="relaxed")
        job = gl.num_programs(0) + gl.atomic_add(Flags + 200, 1, sem="relaxed")
    gl.inline_asm_elementwise("""{
        .reg .pred p;
        .reg .u32 t, a;
        bar.sync 0;
        ld.shared.u32 a, [$1];
        mov.u32 t, %tid.x;
        setp.lt.u32 p, t, 32;
        @p tcgen05.dealloc.cta_group::1.sync.aligned.b32 a, 256;
        mov.u32 $0, 0;
    }""", "=r,r", [sm + 196736], gl.int32, is_pure=False, pack=1)
    gl.inline_asm_elementwise(_workers(), "=r,r,l,l,l,r,r", [sm, Tmp, Y, Flags, job, (total >> 16) + (total & 65535)],
                              gl.int32, is_pure=False, pack=1)


@gluon.jit
def _radix(sm, key, B: gl.constexpr):
    i = _idx(B)
    tmp = sm + 4 * B
    scan = sm + 4 * (_idx(B, 4) if B == 8192 or (B == 4096 and gl.num_warps() == 32) else i)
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
    sm = gl.inline_asm_elementwise(".shared .align 128 .b8 work[32768]; mov.u32 $0, work;",
                                   "=r,r", [n], gl.int32, is_pure=False, pack=1)
    i = _idx(B)
    k = _flip(gl.load(X + i, i < n, 0x7fffffff))
    gl.store(Y + i, _flip(_radix(sm, k, B)), i < n)


@gluon.jit
def _digits(x):
    v = (x & 0x0f0f0f0f) + ((x >> 4) & 0x0f0f0f0f)
    return gl.inline_asm_elementwise("dp4a.u32.u32 $0, $1, 0x01010101, 0;", "=r,r", [v], gl.int32, is_pure=True, pack=1)


@gluon.constexpr_function
def _partial(n, op):
    code = f"""{{
        .reg .u32 v, p, t;
        .reg .pred first;
        mov.u32 v, ${n};
    """
    for j in range(1, n):
        code += f"{op}.s32 v, v, ${n+j};\n"
    code += f"""
        redux.sync.{op}.s32 v, v, -1;
        mov.u32 t, %tid.x;
        shr.u32 p, t, 5;
        mad.lo.u32 p, p, 4, ${2*n};
        and.b32 t, t, 31;
        setp.eq.u32 first, t, 0;
        @first st.shared.u32 [p], v;
    """
    for j in range(n):
        code += f"mov.u32 ${j}, 0;\n"
    return code + "}"


@gluon.jit
def _extreme(x, buf, N: gl.constexpr, OP: gl.constexpr):
    gl.inline_asm_elementwise(_partial(N, OP), "=r," * N + "r," * (2*N-1) + "r",
                              [x, buf + (x & 0)], gl.int32, is_pure=False, pack=N)
    gl.barrier()
    return gl.inline_asm_elementwise("""{
        .reg .u32 a;
        mov.u32 a, %laneid;
        mad.lo.u32 a, a, 4, $1;
        ld.shared.u32 a, [a];
        redux.sync.""" + OP + """.s32 $0, a, -1;
    }""", "=r,r", [buf], gl.int32, is_pure=False, pack=1)


@gluon.jit(noinline=True)
def _rank(sm, Src, Y, m, base, shift, B: gl.constexpr):
    i = _idx(B)
    key = gl.load(Src + i, i < m, 0x7fffffff)
    rel = gl.where(i < m, key - base, 0)
    group = rel >> shift
    j = _idx(1024, 1)
    addr = sm + 4 * j
    gl.inline_asm_elementwise("""{
        .reg .u32 t;
        .reg .pred first;
        mov.u32 t, %tid.x;
        setp.eq.u32 first, t, 0;
        @first st.shared.u64 [$1], $2;
        mov.u32 $0, 0;
    }""", "=r,r,l", [sm + 132096, Y], gl.int32, is_pure=False, pack=1)
    _write(addr, 0)
    gl.barrier()
    cell = sm + 4 * (group >> 3)
    digit = (group & 7) * 4
    one = 1 << digit
    old = _inc(gl.where(i < m, cell, sm + 4 * (i & 1023)), gl.where(i < m, one, 0))
    rank = (old >> digit) & 15
    tag = gl.inline_asm_elementwise("mad.lo.u32 $0, $1, 16, $2;", "=r,r,r", [rel, rank], gl.int32, is_pure=True, pack=1)
    largest = _extreme(gl.where(i < m, tag & 15, 0), sm + 131072, B // 1024, "max")
    if (largest >= 15) & (shift > 4):
        low = _extreme(gl.where(i < m, rel, 2147483647), sm + 131200, B // 1024, "min")
        high = _extreme(rel, sm + 131328, B // 1024, "max")
        factor = gl.inline_asm_elementwise("div.u32 $0, 0xffffffff, $1;", "=r,r", [high - low + 1], gl.int32, is_pure=True, pack=1)
        group = gl.inline_asm_elementwise("""{
            .reg .u32 p;
            mul.lo.u32 p, $1, $2;
            shr.u32 $0, p, 19;
        }""", "=r,r,r", [gl.where(i < m, rel - low, 0), factor], gl.int32, is_pure=True, pack=1)
        _write(addr, 0)
        gl.barrier()
        cell = sm + 4 * (group >> 3)
        digit = (group & 7) * 4
        one = 1 << digit
        old = _inc(gl.where(i < m, cell, sm + 4 * (i & 1023)), gl.where(i < m, one, 0))
        rank = (old >> digit) & 15
        tag = gl.inline_asm_elementwise("mad.lo.u32 $0, $1, 16, $2;", "=r,r,r", [rel, rank], gl.int32, is_pure=True, pack=1)
        largest = _extreme(gl.where(i < m, tag & 15, 0), sm + 131456, B // 1024, "max")
    if largest >= 15:
        key = gl.load(Src + i, i < m, 0x7fffffff)
        ordered = _radix(sm, key, B)
    else:
        hist = _read(addr)
        cnt = _digits(hist)
        _write(addr + 4096, _scan(cnt) - cnt)
        gl.barrier()
        cell = gl.inline_asm_elementwise("shr.u32 $0, $1, 3;", "=r,r", [group], gl.int32, is_pure=True, pack=1)
        cell = sm + 4 * cell
        digit = gl.inline_asm_elementwise("bfe.u32 $0, $1, 0, 3;", "=r,r", [group], gl.int32, is_pure=True, pack=1) * 4
        one = 1 << digit
        rank = tag & 15
        word = _read(cell)
        lo = _read(cell + 4096) + _digits(word & (one - 1))
        stage = sm + 32768
        _write(stage + 4 * gl.where(i < m, lo + rank, i), gl.where(i < m, tag, 2147483647))
        gl.inline_asm_elementwise("""{
            .reg .pred first;
            setp.lt.u32 first, $2, 16;
            @first st.shared.u32 [$1], 2147483647;
            mov.u32 $0, 0;
        }""", "=r,r,r", [stage + 4 * (B + j), j], gl.int32, is_pure=False, pack=1)
        gl.barrier()
        pos = lo
        for k in range(0, largest + 1, 2):
            x = _read(stage + 4 * (lo + k))
            y = _read(stage + 4 * (lo + k + 1))
            pos += (x < tag).to(gl.int32) + (y < tag).to(gl.int32)
        _write(sm + 4 * gl.where(i < m, pos, i), (tag >> 4) + base)
        gl.barrier()
        ordered = _read(sm + 4 * i)
    Y = gl.inline_asm_elementwise("ld.shared.u64 $0, [$1];", "=l,r", [sm + 132096], gl.int64, is_pure=False, pack=1).to(Y.dtype)
    gl.store(Y + i, _flip(ordered), i < m)


@gluon.jit
def _sparse(sm, Src, Y, m, base, shift):
    if m <= 1024:
        _rank(sm, Src, Y, m, base, shift, 1024)
    elif m <= 4096:
        _rank(sm, Src, Y, m, base, shift, 4096)
    else:
        _rank(sm, Src, Y, m, base, shift, 8192)


@gluon.constexpr_function
def _expand_ptx(retain=False):
    start = """
        .reg .u32 bank, u;
        tcgen05.fence::after_thread_sync;
        ld.shared.u32 bank, [$1+196736];
        and.b32 u, tid, 96;
        shl.b32 u, u, 16;
        add.u32 bank, bank, u;
        shr.u32 u, tid, 7;
        mad.lo.u32 bank, u, 32, bank;""" if retain else ""
    finish = "tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;" if retain else ""
    resume = "tcgen05.fence::after_thread_sync;" if retain else ""
    release = "tcgen05.fence::before_thread_sync;" if retain else ""
    clear = """
        mad.lo.u32 marks, warp, 4096, $1;
        mad.lo.u32 here, lane, 16, marks;
        st.shared.v4.u32 [here+0], {0,0,0,0};
        st.shared.v4.u32 [here+512], {0,0,0,0};
        st.shared.v4.u32 [here+1024], {0,0,0,0};
        st.shared.v4.u32 [here+1536], {0,0,0,0};
        st.shared.v4.u32 [here+2048], {0,0,0,0};
        st.shared.v4.u32 [here+2560], {0,0,0,0};
        mad.lo.u32 here, lane, 8, marks;
        bar.warp.sync -1;
"""
    early_clear = clear.replace("here, lane, 8, marks;", "here, lane, 16, marks;") if retain else ""
    late_clear = "" if retain else clear
    groups = 6
    sums = "\n".join(f"""
        ld.shared.v4.u32 {{c{4*j},c{4*j+1},c{4*j+2},c{4*j+3}}}, [ptr+{512*j}];
        dp4a.u32.u32 part, c{4*j}, 0x01010101, part;
        dp4a.u32.u32 t, c{4*j+1}, 0x01010101, t;
        dp4a.u32.u32 part, c{4*j+2}, 0x01010101, part;
        dp4a.u32.u32 t, c{4*j+3}, 0x01010101, t;""" for j in range(groups))
    sums += "\n".join(f"""
        ld.shared.v4.u32 {{q0,q1,q2,q3}}, [ptr+{512*j}];
        dp4a.u32.u32 part, q0, 0x01010101, part;
        dp4a.u32.u32 t, q1, 0x01010101, t;
        dp4a.u32.u32 part, q2, 0x01010101, part;
        dp4a.u32.u32 t, q3, 0x01010101, t;""" for j in range(groups,8))
    targets = ",".join(f"FETCH{j}" for j in range(8))
    fetch = "\n".join(f"""
    FETCH{j}:
        mov.u32 q0, c{4*j};
        mov.u32 q1, c{4*j+1};
        mov.u32 q2, c{4*j+2};
        mov.u32 q3, c{4*j+3};
        bra SCAN;""" for j in range(groups))
    fetch += "\n".join(f"""
    FETCH{j}:
        ld.shared.v4.u32 {{q0,q1,q2,q3}}, [ptr+{512*j}];
        bra SCAN;""" for j in range(groups,8))
    if retain:
        def vec(i, n):
            return "{" + ",".join(f"h{j}" for j in range(i, i+n)) + "}"
        def reduce_words(n):
            return "\n".join(f"dp4a.u32.u32 {v}, h{j}, 0x01010101, {v};" for j in range(n) for v in ["t" if j%2 else "part"])
        sums = ".reg .u32 h<16>;\n"
        for i in range(0, 32, 16):
            for j in range(0, 16, 4):
                sums += f"ld.shared.v4.u32 {vec(j,4)}, [ptr+{128*(i+j)}];\n"
            sums += f"tcgen05.st.sync.aligned.32x32b.x16.b32 [bank+{i}], {vec(0,16)};\n"
            sums += reduce_words(16) + "\n"
    if retain:
        lookup = """
        mad.lo.u32 u, index, 4, bank;
        tcgen05.ld.sync.aligned.32x32b.x4.b32 {q0,q1,q2,q3}, [u];
        tcgen05.wait::ld.sync.aligned;"""
    else:
        lookup = f"""
    TABLE: .branchtargets {targets};
        brx.idx.uni index, TABLE;
        {fetch}"""
    scan = "\n".join(f"shfl.sync.up.b32 t|ok, sum, {d}, 0, -1; @ok add.u32 sum, sum, t;"
                     for d in (1, 2, 4, 8, 16))
    mark = "\n".join(f"""
        bfe.u32 t, q{j//4}, {j%4*8}, 8;
        setp.ne.u32 ok, t, 0;
        {{guard}}
        mad.lo.u32 at, pos, 2, marks;
        add.u32 v, id, {j};
        @ok st.shared.u16 [at], v;
        add.u32 pos, pos, t;""" for j in range(8))
    latter = mark.replace("q0,", "q2,").replace("q1,", "q3,").replace("v, id,", "v, upper,")
    mark += "\n        sub.u32 pos, begin, page; add.u32 pos, pos, halfsum; add.u32 upper, id, 8;"+latter
    if retain:
        mark = """
        dp4a.u32.u32 low, q0, 0x01010101, pos;
        add.u32 high, pos, halfsum;
        dp4a.u32.u32 upper, q2, 0x01010101, high;"""
        for i in range(4):
            for j, loc in enumerate(("pos","low","high","upper")):
                mark += f"""
        bfe.u32 t, q{j}, {8*i}, 8;
        setp.ne.u32 ok, t, 0;
        {{guard}}
        mad.lo.u32 at, {loc}, 2, marks;
        add.u32 v, id, {4*j+i};
        @ok st.shared.u16 [at], v;
        add.u32 {loc}, {loc}, t;"""
    quick = mark.format(guard="")
    guarded = mark.format(guard="setp.lt.and.u32 ok, pos, 1536, ok;")
    if retain:
        for loc in ("low","high","upper"):
            guarded = guarded.replace("ok, pos, 1536, ok;\n        mad.lo.u32 at, "+loc+",", "ok, "+loc+", 1536, ok;\n        mad.lo.u32 at, "+loc+",")
    if retain:
        quick = """
        mad.lo.u32 pos, pos, 2, marks;
        dp4a.u32.u32 low, q0, 0x02020202, pos;
        mad.lo.u32 high, halfsum, 2, pos;
        dp4a.u32.u32 upper, q2, 0x02020202, high;"""
        for i in range(4):
            for j,loc in enumerate(("pos","low","high","upper")):
                if i:
                    quick += f"""
        dp4a.u32.u32 at, q{j}, {0x02020202 & ((1 << (8*i))-1)}, {loc};"""
                quick += f"""
        and.b32 t, q{j}, {255 << (8*i)};
        setp.ne.u32 ok, t, 0;
        add.u32 v, id, {4*j+i};
        @ok st.shared.u16 [{("at" if i else loc)}], v;"""
        guarded = quick
        for loc in ("pos","low","high","upper","at"):
            guarded = guarded.replace(f"@ok st.shared.u16 [{loc}], v;", f"sub.u32 t, {loc}, marks; setp.lt.and.u32 ok, t, 3072, ok; @ok st.shared.u16 [{loc}], v;")
    quarters_reg = ".reg .u32 low, high;" if retain else ""
    if retain:
        emit = "\n".join(f"""
            max.u32 v{j}, last, m{j};
            mad.lo.u32 v{j}, v{j}, flip, base;""" for j in range(8))
        edge = "\n".join(f"""
            add.u32 at, outpos, {j};
            setp.ge.u32 ok, at, start;
            setp.lt.and.u32 ok, at, end, ok;
            @ok st.global.u32 [dst+{4*j}], v{j};""" for j in range(8))
        chunk = f"""        ld.shared.v4.u32 {{m1,m3,m5,m7}}, [here];
            and.b32 m0, m1, 65535;
            shr.u32 m1, m1, 16;
            and.b32 m2, m3, 65535;
            shr.u32 m3, m3, 16;

            and.b32 m4, m5, 65535;
            shr.u32 m5, m5, 16;
            and.b32 m6, m7, 65535;
            shr.u32 m7, m7, 16;
            max.u32 m1, m0, m1;
            max.u32 m3, m2, m3;
            max.u32 m5, m4, m5;
            max.u32 m7, m6, m7;
            max.u32 m2, m1, m2;
            max.u32 m3, m1, m3;
            max.u32 m6, m5, m6;
            max.u32 m7, m5, m7;
            max.u32 m4, m3, m4;
            max.u32 m5, m3, m5;
            max.u32 m6, m3, m6;
            max.u32 m7, m3, m7;
            mov.u32 t, m7;
            setp.gt.u32 ok, t, carry;
            vote.sync.ballot.b32 mask, ok, -1;
            mov.u32 last, %lanemask_lt;
            and.b32 mask, mask, last;
            bfind.u32 last, mask;
            shfl.sync.idx.b32 last, t, last, 31, -1;
            setp.eq.u32 ok, mask, 0;
            selp.u32 last, carry, last, ok;
            redux.sync.max.u32 t, t, -1;
            max.u32 carry, carry, t;
            {emit}
            mad.lo.u32 outpos, lane, 8, page;
            mad.wide.u32 dst, outpos, 4, y;
            setp.ge.u32 ok, outpos, start;
            add.u32 t, outpos, 8;
            setp.le.and.u32 ok, t, end, ok;
            @ok st.global.v8.u32 [dst], {{v0,v1,v2,v3,v4,v5,v6,v7}};
            @ok bra STORED;
            {edge}
        STORED:
            add.u32 page, page, 256;
            setp.ge.u32 ok, page, end;
            @ok bra DONE;
    """
        blocks = "".join(chunk.replace("[here]", f"[here+{512*j}]").replace("STORED", f"STORED{j}") for j in range(2))
    else:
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
            redux.sync.max.u32 t, t, -1;
            max.u32 carry, carry, t;
            {emit}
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
        blocks = "".join(chunk.replace("[here]", f"[here+{256*j}]").replace("STORED", f"STORED{j}") for j in range(4))
    return f"""{{
        .reg .u32 upper, halfsum, stop, tid, lane, warp, ptr, sums, part, c<24>, q<4>, index, t, sum, total, start, begin, end, base, flip;
        .reg .u32 marks, here, id, page, next, pos, at, v, carry, m<{8 if retain else 4}>, v<{8 if retain else 4}>, last, mask, outpos;
        .reg .u64 dst, y;
        .reg .pred ok, more;
        mov.u32 tid, %tid.x;
        and.b32 lane, tid, 31;
        shr.u32 warp, tid, 5;
        mad.lo.u32 ptr, warp, 4096, $1;
        mad.lo.u32 ptr, lane, 16, ptr;
        mov.u32 part, 0;
        mov.u32 t, 0;
        {quarters_reg}
        {start}
        {sums}
        {finish}
        {early_clear}
        add.u32 part, part, t;
        redux.sync.add.u32 part, part, -1;
        add.u32 sums, $1, 131072;
        mad.lo.u32 t, warp, 4, sums;
        setp.eq.u32 ok, lane, 0;
        @ok st.shared.u32 [t], part;
        bar.sync 0;
        {resume}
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
        and.b32 t, t, {7 if retain else 3};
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
        {late_clear}
        and.b32 page, start, {-8 if retain else -4};
        mov.u32 next, start;
        mad.lo.u32 id, lane, 16, 1;
        mov.u32 carry, 0;
        mov.u32 index, 0;
    LOAD:
        {lookup}
    SCAN:
        dp4a.u32.u32 part, q0, 0x01010101, 0;
        dp4a.u32.u32 halfsum, q1, 0x01010101, part;
        dp4a.u32.u32 part, q2, 0x01010101, 0;
        dp4a.u32.u32 part, q3, 0x01010101, part;
        add.u32 part, part, halfsum;
        mov.u32 sum, part;
        {scan}
        add.u32 sum, sum, next;
        sub.u32 begin, sum, part;
        shfl.sync.idx.b32 next, sum, 31, 31, -1;
        add.u32 t, page, 1536;
        setp.gt.u32 ok, next, t;
        @ok bra MARK;
        sub.u32 pos, begin, page;
        {quick}
        bra CHECK;
    MARK:
        sub.u32 pos, begin, page;
        {guarded}
    CHECK:
        add.u32 t, page, 1536;
        setp.lt.u32 more, next, t;
        setp.lt.and.u32 more, next, end, more;
        @more bra ADVANCE;
        bar.warp.sync -1;
        add.u32 stop, page, 1536;
    SLICE:
        {blocks}
        add.u32 here, here, 1024;
        setp.lt.u32 ok, page, stop;
        @ok bra SLICE;
        sub.u32 here, here, 3072;
        bar.warp.sync -1;
        setp.gt.u32 ok, next, page;
        @ok bra MARK;
    ADVANCE:
        add.u32 index, index, 1;
        add.u32 id, id, 512;
        bra LOAD;
    DONE:
        {release}
        mov.u32 $0, total;
    }}"""


@gluon.jit
def _count_expand(sm, Src, Y, m, base, RETAIN: gl.constexpr = False):
    if RETAIN:
        head = gl.load(Src + _idx(8192, 4), eviction_policy="evict_first")
    _clear(sm)
    if RETAIN:
        _sum_into(sm + (head & 131068), 1 << ((head & 3) * 8))
        Src += 8192
        remaining = m - 8192
    else:
        remaining = m
    for p in range(remaining // 16384):
        i = p * 16384 + _idx(16384, 4)
        key = gl.load(Src + i, eviction_policy="evict_first")
        addr = sm + (key & 131068)
        gl.inline_asm_elementwise("""{
            .reg .pred same;
            .reg .u32 inc;
            setp.eq.u32 same, $2, $3;
            selp.u32 inc, $5, 0, same;
            add.u32 inc, inc, $4;
            red.shared.add.u32 [$2], inc;
            @!same red.shared.add.u32 [$3], $5;
            mov.u32 $0, 0;
            mov.u32 $1, 0;
        }""", "=r,=r,r,r,r,r", [addr, 1 << ((key & 3) * 8)], gl.int32, is_pure=False, pack=2)
    for p in range((remaining // 16384) * 16384, remaining, 8192):
        i = p + _idx(8192, 4)
        stop = gl.multiple_of(remaining & -4, 4)
        key = gl.load(Src + i, i < stop, 0, eviction_policy="evict_first")
        j = stop + _idx(1024)
        edge = (j < remaining) & (stop < p + 8192)
        last = gl.load(Src + j, edge, 0, eviction_policy="evict_first")
        _sum_into(sm + (key & 131068), (i < stop).to(gl.int32) << ((key & 3) * 8))
        _sum_into(sm + (last & 131068), edge.to(gl.int32) << ((last & 3) * 8))
    gl.barrier()
    total = gl.inline_asm_elementwise(_expand_ptx(RETAIN), "=r,r,l,r,r", [sm, Y, base, m],
                                       gl.int32, is_pure=False, pack=1)
    gl.barrier()
    return total


@gluon.jit
def _dense(sm, Src, Y, m, base):
    total = _count_expand(sm, Src, Y, m, base)
    if total != m:
        start = 0
        for q in range(4):
            _clear(sm)
            for p in range(0, m, 8192):
                i = p + _idx(8192)
                k = gl.load(Src + i, i < m, 0)
                take = (i < m) & (((k >> 15) & 3) == q)
                _sum_into(sm + 4 * (k & 32767), take.to(gl.int32))
            gl.barrier()
            for offset in range(0, 32768, 8192):
                word = sm + 4 * (offset + _idx(8192, 8))
                counts = _read(word)
                _write(word, start + _scan(counts) - counts)
                start += gl.sum(counts, 0)
            gl.barrier()
            for p in range(0, m, 8192):
                i = p + _idx(8192)
                k = gl.load(Src + i, i < m, 0)
                take = (i < m) & (((k >> 15) & 3) == q)
                dest = _inc(sm + 4 * (k & 32767), take.to(gl.int32))
                gl.store(Y + dest, _flip(base | (k & 131071)), take)
            gl.barrier()


@gluon.jit
def _late_bucket(sm, Src, Y, m, base, width):
    if m > 8192:
        _dense(sm, Src, Y, m, base)
    else:
        zeros = gl.inline_asm_elementwise("clz.b32 $0, $1;", "=r,r", [width - 1], gl.int32, is_pure=True, pack=1)
        _sparse(sm, Src, Y, m, base, 36 - zeros)
    gl.barrier()


@gluon.jit
def _late_split(sm, Src, Aux, m):
    i = _idx(8192)
    t = _idx(1024)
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
    ends = sm + 172160
    _write(ends + 4 * t, start + cnt)
    gl.barrier()


@gluon.jit
def _finish(Work, State, Y, Pool, Backup):
    Tmp, Bounds, Cells = Work + 4736, Work + 512, Work + 2561
    Front, Flags = State + 33280, State + 35328
    Y = Y.to(gl.pointer_type(gl.int32))
    pid = gl.program_id(0)
    if gl.load(Flags + 2249) == 0:
        return
    sm = gl.inline_asm_elementwise(".shared .align 128 .b8 scratch[176256]; mov.u32 $0, scratch;",
                                   "=r,r", [pid], gl.int32, is_pure=False, pack=1)
    nb = gl.load(Flags)
    slots = _idx(2048, 2)
    valid = slots < nb
    lengths = gl.load(Front + _plane(slots), valid, 0) - gl.load(Bounds + slots, valid, 0)
    _write(sm + 163968 + 4 * slots, _scan(lengths) - lengths)
    gl.barrier()
    for b in range(pid, nb, gl.num_programs(0)):
        lo = gl.load(Bounds + b)
        hi = gl.load(Bounds + b + 1)
        end = gl.load(Front + _plane(b))
        m = end - lo
        cell = gl.load(Cells + b)
        width = gl.load(Cells + b + 1) - cell
        split = (m > 8192) & (width != 1)
        if (m > 0) & ((end > hi) | split | (gl.load(Flags + 201 + b) != 0)):
            a = _read(sm + 163968 + 4 * b)
            Src = Tmp + gl.where(end > hi, Backup + a, lo)
            if split:
                _late_split(sm, Src, Tmp + Pool + a, m)
                Src = Tmp + Pool + a
                cell = cell & -64
                width = 1
            first = 0
            for q in range(gl.where(split, 64, 1)):
                last = m
                if split:
                    last = _read(sm + 172160 + 4 * q)
                if last > first:
                    base = (cell + q - 16384) << 17
                    _late_bucket(sm, Src + first, Y + a + first, last - first, base, width)
                first = last


def custom_kernel(data):
    x, out = data
    n = x.numel()
    if n <= 4096:
        block = max(128, triton.next_power_of_2(n))
        _small[(1,)](x.view(torch.int32), out.view(torch.int32), n, block, num_warps=min(16, block // 32))
    else:
        device = x.device
        state = torch.zeros(37578, dtype=torch.int32, device=device)
        aligned = n % 8 == 0 and x.data_ptr() % 32 == 0
        rounds = (n - 1) // (148 * 32768) + 2
        align = 8 if aligned else 1
        tile = align * ((n - 1) // (align * 148 * rounds) + 1)
        tiles = (n - 1) // tile + 1
        scale = (rounds * 3 + 1) // 2
        pool = 2048 * 8192 + 148 * tile * scale
        backup = pool + n
        offset = 4736 + ((backup + n + 127) & -128)
        work = torch.empty(offset + tiles * 8192, dtype=torch.int32, device=device)
        _distribute[(148,)](x, work, state, offset, pool, n, scale, tile, aligned,
                            num_warps=32, launch_cooperative_grid=True)
        _handoff[(148,)](work, state, out, offset, backup, num_warps=32)
        _finish[(148,)](work, state, out, pool, backup, num_warps=32)
    return out
