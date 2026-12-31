import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _gray(x, y):
    pid = gl.inline_asm_elementwise("mov.u32 $0, %ctaid.x;", "=r", [], gl.int32, True, 1)
    cut = gl.num_programs(0) * gl.num_ctas() - 3840
    r = pid % 160
    pid = gl.where(pid - r + 160 <= cut, pid - r + 5 * (r % 32) + r // 32, pid)
    gl.inline_asm_elementwise(
        """{
        .shared .align 128 .b8 tile[24576];
        .shared .align 8 .b64 ready;
        .reg .pred leader, tail, done;
        .reg .b32 t, sm, mb, pos;
        .reg .b64 outp, pol;
        .reg .f32 a<12>, v<4>;
        mov.u32 t, %tid.x;
        mov.u32 sm, tile;
        setp.ge.s32 tail, $3, $4;
        setp.eq.u32 leader, t, 0;
        @!leader bra publish;
        mov.u32 mb, ready;
        mbarrier.init.shared::cta.b64 [mb], 1;
        fence.proxy.async.shared::cta;
        mbarrier.arrive.expect_tx.shared::cta.b64 _, [mb], 24576;
        @tail createpolicy.fractional.L2::evict_first.b64 pol, 1.0;
        @!tail createpolicy.fractional.L2::evict_normal.b64 pol, 1.0;
        cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [sm], [$1], 24576, [mb], pol;
    wait_tile:
        mbarrier.try_wait.parity.shared::cta.b64 done, [mb], 0;
        @!done bra wait_tile;
    publish:
        bar.sync 0;
        mad.lo.u32 pos, t, 48, sm;
        ld.shared.v4.f32 {a0,a1,a2,a3}, [pos];
        ld.shared.v4.f32 {a4,a5,a6,a7}, [pos+16];
        ld.shared.v4.f32 {a8,a9,a10,a11}, [pos+32];
        mul.rn.f32 v0, a1, 0f3f1645a2;
        fma.rn.f32 v0, a0, 0f3e99096c, v0;
        fma.rn.f32 v0, a2, 0f3de978d5, v0;
        mul.rn.f32 v1, a4, 0f3f1645a2;
        fma.rn.f32 v1, a3, 0f3e99096c, v1;
        fma.rn.f32 v1, a5, 0f3de978d5, v1;
        mul.rn.f32 v2, a7, 0f3f1645a2;
        fma.rn.f32 v2, a6, 0f3e99096c, v2;
        fma.rn.f32 v2, a8, 0f3de978d5, v2;
        mul.rn.f32 v3, a10, 0f3f1645a2;
        fma.rn.f32 v3, a9, 0f3e99096c, v3;
        fma.rn.f32 v3, a11, 0f3de978d5, v3;
        mad.wide.u32 outp, t, 16, $2;
        @!tail st.global.v4.f32 [outp], {v0,v1,v2,v3};
        @tail createpolicy.fractional.L2::evict_last.b64 pol, 1.0;
        @tail st.global.L2::cache_hint.v4.f32 [outp], {v0,v1,v2,v3}, pol;
        mov.u32 $0, 0;
        }""",
        constraints="=r,l,l,r,r", args=[x + pid * 6144, y + pid * 2048, pid, cut],
        dtype=gl.int32, is_pure=False, pack=1,
    )

@triton.jit
def _plain(x, y, n, w, sh, sw, sc, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    m = i < n
    p = x + (i // w) * sh + (i % w) * sw
    r = tl.load(p, mask=m)
    g = tl.load(p + sc, mask=m)
    b = tl.load(p + 2 * sc, mask=m)
    tl.store(y + i, 0.2989 * r + 0.5870 * g + 0.1140 * b, mask=m)


def custom_kernel(data):
    x, y = data
    blocks, rem = divmod(y.numel(), 2048)
    if rem or not (x.is_contiguous() and y.is_contiguous()) or (x.data_ptr() | y.data_ptr()) & 15:
        w = y.shape[-1]
        _plain[(triton.cdiv(y.numel(), 1024),)](x, y, y.numel(), w, x.stride(-3), x.stride(-2), x.stride(-1), B=1024)
        return y
    ctas = 1 if blocks % 16 else 16
    _gray[(blocks // ctas,)](x, y, num_warps=16, maxnreg=32, num_ctas=ctas)
    return y
