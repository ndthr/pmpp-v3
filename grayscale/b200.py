import triton
import triton.language as tl


@triton.jit
def _gray(x, y):
    tl.inline_asm_elementwise(
        """
        {
            .shared .align 128 .b8 tile[24576];
            .shared .align 8 .b64 ready[4];
            .reg .pred worker, tail, done, drain;
            .reg .u32 t, i, left, ptr, barptr, offset, part, lane, count, bytes;
            .reg .u64 src, outptr, policy;
            .reg .f32 a<12>, v<4>;
            mov.u32 t, %tid.x;
            mov.u32 i, %ctaid.x;
            mov.u32 left, %nctaid.x;
            sub.u32 left, left, i;
            setp.le.u32 tail, left, 8192;
            setp.le.u32 drain, left, 592;
            selp.u32 count, 128, 256, drain;
            selp.u32 bytes, 6144, 12288, drain;
            selp.u32 part, 7, 8, drain;
            shr.u32 part, t, part;
            sub.u32 lane, count, 1;
            and.b32 lane, t, lane;
            mov.u32 barptr, ready;
            mad.lo.u32 barptr, part, 8, barptr;
            mov.u32 ptr, tile;
            mad.lo.u32 ptr, t, 48, ptr;
            mad.lo.u32 offset, i, 512, t;
            setp.ne.u32 worker, lane, 0;
            @worker bra setup;
            mbarrier.init.shared::cta.b64 [barptr], 1;
            fence.proxy.async.shared::cta;
            mad.wide.u32 src, offset, 48, $1;
            selp.b64 policy, 0x12f0000000000000, 0x16f0000000000000, tail;
            cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [ptr], [src], bytes, [barptr], policy;
            mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [barptr], bytes;
        setup:
            mad.wide.u32 outptr, offset, 16, $2;
            selp.b64 policy, 0x12f0000000000000, 0x14f0000000000000, tail;
            @worker bra consume;
        poll:
            mbarrier.test_wait.parity.shared::cta.b64 done, [barptr], 0;
            @!done bra poll;
        consume:
            barrier.cta.sync part, count;
            ld.shared.v4.f32 {a0,a1,a2,a3}, [ptr];
            ld.shared.v4.f32 {a4,a5,a6,a7}, [ptr+16];
            ld.shared.v4.f32 {a8,a9,a10,a11}, [ptr+32];
            mul.rn.f32 v0, a0, 0f3e99096c;
            fma.rn.f32 v0, a1, 0f3f1645a2, v0;
            fma.rn.f32 v0, a2, 0f3de978d5, v0;
            mul.rn.f32 v1, a3, 0f3e99096c;
            fma.rn.f32 v1, a4, 0f3f1645a2, v1;
            fma.rn.f32 v1, a5, 0f3de978d5, v1;
            mul.rn.f32 v2, a6, 0f3e99096c;
            fma.rn.f32 v2, a7, 0f3f1645a2, v2;
            fma.rn.f32 v2, a8, 0f3de978d5, v2;
            mul.rn.f32 v3, a9, 0f3e99096c;
            fma.rn.f32 v3, a10, 0f3f1645a2, v3;
            fma.rn.f32 v3, a11, 0f3de978d5, v3;
            st.global.cs.L2::cache_hint.v4.f32 [outptr], {v0,v1,v2,v3}, policy;
            mov.u32 $0, 0;
        }
        """,
        constraints="=r,l,l", args=[x.to(tl.uint64), y.to(tl.uint64)],
        dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def _plain(x, y, n, w, sh, sw, sc, yh, yw, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    m = i < n
    p = x + (i // w) * sh + (i % w) * sw
    r = tl.load(p, mask=m)
    g = tl.load(p + sc, mask=m)
    b = tl.load(p + 2 * sc, mask=m)
    tl.store(y + (i // w) * yh + (i % w) * yw, 0.2989 * r + 0.5870 * g + 0.1140 * b, mask=m)


def custom_kernel(data):
    x, y = data
    n = y.numel()
    a, b = x.data_ptr(), y.data_ptr()
    if not (n & 2047 | (a | b) & 15) and x.is_contiguous() and y.is_contiguous():
        _gray.run(a, b, grid=(n // 2048,), warmup=False, num_warps=16)
    else:
        w = y.shape[-1]
        _plain[(triton.cdiv(n, 1024),)](x, y, n, w, *x.stride(), *y.stride(), B=1024)
    return y
