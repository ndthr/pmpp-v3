import torch
import triton
import triton.language as tl
from triton._C.libtriton import ir
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource, GluonJITFunction
from triton.experimental.gluon.language.nvidia.hopper import mbarrier


class _TileSource(GluonASTSource):
    def make_ir(self, target, options, codegen_fns, module_map, context):
        mod = super().make_ir(target, options, codegen_fns, module_map, context)
        count = ir.builder(context).get_int32_attr(17)
        mod.set_attr("ttg.num-warps", count)
        mod.set_attr("ttg.total-num-warps", count)
        return mod


class _TileKernel(GluonJITFunction):
    def create_binder(self):
        binder = super().create_binder()
        self.ASTSource = _TileSource
        return binder


def _scan(*regs, width=32):
    return "".join(f"""
        shfl.sync.up.b32 tmp|valid, {v}, {d}, {(32-width)<<8}, 0xffffffff;
        @valid add.rn.f32 {v}, {v}, tmp;"""
        for d in (1, 2, 4, 8, 16) if d < width for v in regs)


def _vec(i):
    return "{" + ",".join(f"r{j}" for j in range(i, i+4)) + "}"


def _loads(hint):
    op, pol = (".L2::cache_hint", ", policy") if hint else ("", "")
    return "".join(f"""
        cp.async.cg.shared.global{op} [stripe+{k*512}], [xs+{k*512}], 16{pol};"""
        for k in range(13)) + "\n        cp.async.commit_group;" + "".join(f"""
        ld.global.nc{op}.v4.f32 {_vec(4*k)}, [xr+{k*512}]{pol};""" for k in range(3))


def _stores(hint):
    op, pol = (".L2::cache_hint", ", policy") if hint else ("", "")
    code = ""
    for k in range(16):
        i, j, ptr, delta = (4*k, k, "yr", "addR") if k < 3 else (12, k-3, "ys", "off")
        if k >= 3:
            code += f"""
        ld.shared.v4.f32 {_vec(i)}, [stripe+{j*512}];
        add.u32 t, lane, {j*32};
        div.u32 t, t, 13;
        mad.lo.u32 t, t, 4, lp;
        ld.shared.f32 off, [t];
        add.rn.f32 off, off, addS;"""
        for v in range(i, i+4):
            code += f"\n        add.rn.f32 r{v}, r{v}, {delta};"
        code += f"\n        st.global{op}.v4.f32 [{ptr}+{j*512}], {_vec(i)}{pol};"
    return code


def _data():
    code = f"""
        .reg .u32 groupBase, widx, stripe, localPtr, lp, laneBytes, t;
        .reg .u64 xs, xr, ys, yr, policy;
        .reg .f32 r<16>, run, wi, off, addS, addR;
        .reg .pred tail;
        shl.b32 groupBase, tile, 17;
        shr.u32 t, warp, 3;
        mad.lo.u32 groupBase, t, 65536, groupBase;
        shl.b32 laneBytes, lane, 4;
        add.u32 groupBase, groupBase, laneBytes;
        and.b32 widx, warp, 7;
        mad.lo.u32 t, widx, 6656, groupBase;
        cvt.u64.u32 xs, t;
        add.u64 ys, $2, xs;
        add.u64 xs, $1, xs;
        mad.lo.u32 t, widx, 1536, groupBase;
        add.u32 t, t, 53248;
        cvt.u64.u32 xr, t;
        add.u64 yr, $2, xr;
        add.u64 xr, $1, xr;
        mad.lo.u32 stripe, warp, 6656, sm;
        mad.lo.u32 localPtr, lane, 208, stripe;
        add.u32 stripe, stripe, laneBytes;
        setp.ge.u32 tail, tile, $4;
        @!tail bra.uni plainLoad;
        createpolicy.fractional.L2::evict_first.b64 policy, 0f3f800000;
        {_loads(True)}
        bra loaded;
    plainLoad:
        {_loads(False)}
    loaded:
        mov.f32 run, 0f00000000;"""
    for i in (0, 4, 8):
        for j in range(i+1, i+4):
            code += f"\n        add.rn.f32 r{j}, r{j-1}, r{j};"
        code += f"""
        mov.f32 wi, r{i+3};
        {_scan("wi")}
        sub.rn.f32 off, wi, r{i+3};
        add.rn.f32 off, run, off;
        shfl.sync.idx.b32 tmp, wi, 31, 31, 0xffffffff;
        add.rn.f32 run, run, tmp;"""
        for j in range(i, i+4):
            code += f"\n        add.rn.f32 r{j}, r{j}, off;"
    code += """
        cp.async.wait_group 0;
        bar.warp.sync 0xffffffff;
        mov.f32 wi, 0f00000000;"""
    for k in range(13):
        code += f"""
        ld.shared.v4.f32 {_vec(12)}, [localPtr+{k*16}];
        add.rn.f32 r12, wi, r12;
        add.rn.f32 r13, r12, r13;
        add.rn.f32 r14, r13, r14;
        add.rn.f32 r15, r14, r15;
        mov.f32 wi, r15;
        st.shared.v4.f32 [localPtr+{k*16}], {_vec(12)};"""
    return code + f"""
        {_scan("wi")}
        shfl.sync.idx.b32 tmp, wi, 31, 31, 0xffffffff;
        mad.lo.u32 addr, warp, 4, meta;
        @leader st.shared.f32 [addr], tmp;
        @leader st.shared.f32 [addr+64], run;
        barrier.cta.arrive 1, 544;
        shfl.sync.up.b32 tmp, wi, 1, 0, 0xffffffff;
        @leader mov.f32 tmp, 0f00000000;
        mad.lo.u32 lp, warp, 128, meta;
        add.u32 lp, lp, 256;
        mad.lo.u32 t, lane, 4, lp;
        st.shared.f32 [t], tmp;
        barrier.cta.sync 2, 544;
        ld.shared.f32 off, [meta+2304];
        ld.shared.f32 addS, [addr+128];
        ld.shared.f32 addR, [addr+192];
        add.rn.f32 addS, off, addS;
        add.rn.f32 addR, off, addR;
        @!tail bra.uni plainStore;
        createpolicy.fractional.L2::evict_last.b64 policy, 0f3f800000;
        {_stores(True)}
        bra endTile;
    plainStore:
        {_stores(False)}
        bra endTile;"""


def _recover():
    return f"""
        .reg .u32 w, j, groupBaseR, offsetR, subR;
        .reg .u64 rp;
        .reg .f32 q<4>, ss, rr, part;
        sub.u32 look, look, 1;
        mov.u32 w, 0;
        mov.f32 part, 0f00000000;
    recoverWarp:
        shl.b32 groupBaseR, look, 17;
        shr.u32 j, w, 3;
        mad.lo.u32 groupBaseR, j, 65536, groupBaseR;
        and.b32 subR, w, 7;
        mad.lo.u32 offsetR, subR, 6656, groupBaseR;
        mad.lo.u32 offsetR, lane, 208, offsetR;
        cvt.u64.u32 rp, offsetR;
        add.u64 rp, $1, rp;
        mov.f32 ss, 0f00000000;
        mov.u32 j, 13;
    recoverShared:
        ld.global.nc.v4.f32 {{q0,q1,q2,q3}}, [rp];
        add.rn.f32 ss, ss, q0;
        add.rn.f32 ss, ss, q1;
        add.rn.f32 ss, ss, q2;
        add.rn.f32 ss, ss, q3;
        add.u64 rp, rp, 16;
        sub.u32 j, j, 1;
        setp.ne.u32 p, j, 0;
        @p bra.uni recoverShared;
        {_scan("ss")}
        mad.lo.u32 offsetR, subR, 1536, groupBaseR;
        mad.lo.u32 offsetR, lane, 16, offsetR;
        cvt.u64.u32 rp, offsetR;
        add.u64 rp, $1, rp;
        mov.f32 rr, 0f00000000;
        mov.u32 j, 3;
    recoverRegisters:
        ld.global.nc.v4.f32 {{q0,q1,q2,q3}}, [rp+53248];
        add.rn.f32 q0, q0, q1;
        add.rn.f32 q0, q0, q2;
        add.rn.f32 q0, q0, q3;
        {_scan("q0")}
        add.rn.f32 rr, rr, q0;
        add.u64 rp, rp, 512;
        sub.u32 j, j, 1;
        setp.ne.u32 p, j, 0;
        @p bra.uni recoverRegisters;
        add.rn.f32 ss, ss, rr;
        shfl.sync.idx.b32 tmp, ss, 31, 31, 0xffffffff;
        setp.eq.u32 p, lane, w;
        @p mov.f32 part, tmp;
        add.u32 w, w, 1;
        setp.lt.u32 p, w, 16;
        @p bra.uni recoverWarp;
        {_scan("part")}
        shfl.sync.idx.b32 tmp, part, 15, 31, 0xffffffff;
        add.rn.f32 excl, excl, tmp;"""


def _tiles():
    reduce = "".join(f"""
        shfl.sync.bfly.b32 tmp, val, {d}, 31, 0xffffffff;
        add.rn.f32 val, val, tmp;""" for d in (16, 8, 4, 2, 1))
    return f"""
    {{
        .reg .u32 tid, warp, lane, tile, sm, meta, addr;
        .reg .f32 tmp;
        .reg .pred p, leader, valid;
        mov.u32 tid, %tid.x;
        mov.u32 lane, %laneid;
        shr.u32 warp, tid, 5;
        mov.u32 sm, global_smem;
        add.u32 meta, sm, 106496;
        mov.u32 tile, %ctaid.x;
        xor.b32 tile, tile, 1;
        setp.eq.u32 leader, lane, 0;
        setp.eq.u32 p, warp, 16;
        @p bra.uni resolve;
        {_data()}
    resolve:
        .reg .u32 look, idx, bits, flag, mask, stop, take, rounds;
        .reg .u64 ptr, own, raw, began;
        .reg .pred done, post, stall, active;
        .reg .f32 excl, val, v0, v1, a, b, inc, total, base;
        mov.f32 excl, 0f00000000;
        mov.u32 look, tile;
        mov.u32 rounds, 2;
        mad.wide.u32 own, tile, 128, $3;
        add.u64 own, own, 128;
        setp.eq.u32 done, tile, 0;
        @done bra totals;
    probe:
        sub.u32 idx, look, lane;
        setp.lt.u32 active, lane, 4;
        setp.gt.and.s32 p, idx, 0, active;
        selp.u32 flag, 2, 0, active;
        mov.f32 val, 0f00000000;
        mad.wide.u32 ptr, idx, 128, $3;
        @p ld.relaxed.gpu.global.u64 raw, [ptr];
        @p mov.b64 {{bits, flag}}, raw;
        @p mov.b32 val, bits;
        setp.ne.u32 p, flag, 1;
        vote.sync.ballot.b32 mask, p, 0xffffffff;
        brev.b32 mask, mask;
        clz.b32 stop, mask;
        shfl.sync.idx.b32 flag, flag, stop, 31, 0xffffffff;
        setp.eq.u32 done, flag, 2;
        selp.u32 take, 1, 0, done;
        add.u32 take, take, stop;
        setp.eq.u32 stall, take, 0;
        setp.eq.u32 post, rounds, 0;
        @stall bra blocked;
        setp.ge.u32 p, lane, take;
        @p mov.f32 val, 0f00000000;
        {reduce}
        add.rn.f32 excl, excl, val;
        sub.u32 look, look, take;
        @done bra resolved;
        @post bra probe;
        sub.u32 rounds, rounds, 1;
        setp.ne.u32 p, rounds, 0;
        @p bra probe;
        bra totals;
    blocked:
        @!post bra totals;
        mov.u64 raw, %clock64;
        sub.u64 raw, raw, began;
        setp.lt.u64 p, raw, 1000000;
        vote.sync.all.pred p, p, 0xffffffff;
        @p nanosleep.u32 128;
        @p bra.uni probe;
        {_recover()}
        bra probe;
    resolved:
        @post bra publish;
    totals:
        barrier.cta.sync 1, 544;
        mad.lo.u32 addr, lane, 4, meta;
        setp.lt.u32 active, lane, 16;
        mov.f32 v0, 0f00000000;
        mov.f32 v1, 0f00000000;
        @active ld.shared.f32 v0, [addr];
        @active ld.shared.f32 v1, [addr+64];
        add.rn.f32 inc, v0, v1;
        {_scan("inc")}
        shfl.sync.idx.b32 total, inc, 15, 31, 0xffffffff;
        shfl.sync.idx.b32 base, inc, 7, 31, 0xffffffff;
        setp.lt.u32 p, lane, 8;
        @p mov.f32 base, 0f00000000;
        mov.f32 a, v0;
        mov.f32 b, v1;
        {_scan("a", "b", width=8)}
        shfl.sync.idx.b32 tmp, a, 7, 6175, 0xffffffff;
        sub.rn.f32 a, a, v0;
        sub.rn.f32 b, b, v1;
        add.rn.f32 a, base, a;
        add.rn.f32 tmp, base, tmp;
        add.rn.f32 b, tmp, b;
        @active st.shared.f32 [addr+128], a;
        @active st.shared.f32 [addr+192], b;
        @done bra publish;
        mov.u32 flag, 1;
        mov.b32 bits, total;
        mov.b64 raw, {{bits, flag}};
        @leader st.relaxed.gpu.global.u64 [own], raw;
        mov.u64 began, %clock64;
        mov.u32 rounds, 0;
        bra probe;
    publish:
        add.rn.f32 total, excl, total;
        mov.u32 flag, 2;
        mov.b32 bits, total;
        mov.b64 raw, {{bits, flag}};
        @leader st.relaxed.gpu.global.u64 [own], raw;
        @leader st.shared.f32 [meta+2304], excl;
        barrier.cta.arrive 2, 544;
    endTile:
        mov.u32 $0, 0;
    }}
    """


_TILES = gl.constexpr(_tiles())


@_TileKernel
def _main(x, y, state, tail):
    buf = gl.allocate_shared_memory(gl.int64, [13601, 2], mbarrier.MBarrierLayout.multicta(2))
    mbarrier.wait(buf.index(13600), 0, pred=False)
    gl.inline_asm_elementwise(_TILES, constraints="=r,l,l,l,r",
                              args=[x.to(gl.uint64), y.to(gl.uint64), state.to(gl.uint64), tail],
                              dtype=gl.int32, is_pure=False, pack=1)


@triton.jit
def _view(x, y, sums, n, sx, sy, B: tl.constexpr, reduce: tl.constexpr):
    tile = tl.program_id(0)
    i = tile.to(tl.int64) * B + tl.arange(0, B)
    v = tl.load(x + i * sx, i < n, 0.).to(tl.float64)
    if reduce:
        tl.store(sums + tile + 1, tl.sum(v, 0))
    else:
        out = tl.inline_asm_elementwise("add.rn.f64 $0, $1, $2;", constraints="=d,d,d",
                                        args=[tl.cumsum(v, 0), tl.load(sums + tile)],
                                        dtype=tl.float64, is_pure=True, pack=1)
        tl.store(y + i * sy, out, i < n)


def _views(x, y):
    blocks = triton.cdiv(x.numel(), 4096)
    sums = torch.zeros(blocks + 1, dtype=torch.float64, device=x.device)
    args = x, y, sums, x.numel(), x.stride(0), y.stride(0), 4096
    if blocks > 1:
        _view[(blocks,)](*args, True)
        _views(sums[1:], sums[1:])
    _view[(blocks,)](*args, False)


def custom_kernel(data):
    x, y = data
    pairs, rem = divmod(x.numel(), 65536)
    if (0 < pairs <= 16384 and not rem and x.stride(0) == y.stride(0) == 1
            and (x.data_ptr() | y.data_ptr()) % 16 == 0):
        state = torch.zeros(32 * pairs + 1, dtype=torch.int64, device=x.device)
        _main[(pairs,)](x, y, state, max(0, 2 * pairs - 352), num_ctas=2, maxnreg=56)
    elif pairs or rem:
        _views(x, y)
    return y
