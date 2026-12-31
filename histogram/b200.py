import triton
import triton.language as tl


@triton.constexpr_function
def _body(n):
    fast = n % 81920 == 0 and 0 < n <= 10485760
    vec = ["{" + ",".join(f"v{k}" for k in range(i, i + 4)) + "}" for i in range(0, 32, 4)]
    load = f"""
        mad.lo.u32 i, warp, 160, lane;
        mad.lo.u32 i, bid, 5120, i;
        mad.wide.u32 src, i, 16, $1;
        ld.global.nc.v4.u32 {vec[0]}, [src];
        ld.global.nc.v4.u32 {vec[1]}, [src+512];
        ld.global.nc.v4.u32 {vec[2]}, [src+1024];
        bar.sync 2;
        ld.global.nc.v4.u32 {vec[3]}, [src+1536];
        ld.global.nc.v4.u32 {vec[4]}, [src+2048];
    """ if fast else f"""
        mad.wide.u32 src, bid, 16384, $1;
        mad.wide.u32 src, tid, 16, src;
        setp.eq.u32 p, bid, {n // 16384};
        setp.ge.u32.and p, tid, {n % 16384 // 16}, p;
        @!p ld.global.nc.v4.u32 {vec[0]}, [src];
    """
    updates = "".join(f"dp4a.u32.u32 a, v{i}, {128 << j}, slot; atom.shared.add.u32 old, [a], 1;"
                      for i in range(20 if fast else 4) for j in (0, 8, 16, 24))
    rows = "".join(f"xor.b32 a, row, {j * 16}; ld.shared.v4.u32 {v}, [a];" for j, v in enumerate(vec))
    tree = "".join(f"add.u32 v{i}, v{i}, v{i+s};" for s in (16, 8, 4, 2, 1) for i in range(s))
    return f"""{{
        .shared .align 128 .b8 table[32768];
        .reg .pred p, active;
        .reg .u32 tid, bid, lane, warp, i, base, slot, zp, a, row, old, v<32>;
        .reg .u64 src, dst, word;
        mov.u32 tid, %tid.x;
        setp.lt.u32 active, tid, 256;
        mad.wide.u32 dst, tid, 8, $2;
        mov.u32 base, table;
        and.b32 lane, tid, 31;
        mad.lo.u32 slot, lane, 4, base;
        mad.lo.u32 zp, tid, 16, base;
        and.b32 row, tid, 7;
        mad.lo.u32 row, tid, 8, row;
        mad.lo.u32 row, row, 16, base;
        mov.u32 bid, %ctaid.x;
        shr.u32 warp, tid, 5;
        {load}
        st.shared.v4.u32 [zp], {{0,0,0,0}};
        st.shared.v4.u32 [zp+16384], {{0,0,0,0}};
        bar.sync 0;
        {"" if fast else "@p bra COUNTED;"}{updates}
    COUNTED:
        @active bra SUM;
        barrier.arrive 1, 1024;
        bra END;
    SUM:
        barrier.sync 1, 1024;
        {rows}{tree}
        cvt.u64.u32 word, v0;
        griddepcontrol.wait;
        red.global.add.u64 [dst], word;
    END:
        mov.u32 $0, 0;
    }}"""


@triton.jit
def _zero(out):
    tl.inline_asm_elementwise("""{
        .reg .u64 dst;
        griddepcontrol.launch_dependents;
        mad.wide.u32 dst, $2, 8, $1;
        st.global.u64 [dst], 0;
        mov.u32 $0, 0;
    }""", constraints="=r,l,r", args=[out.to(tl.uint64), tl.arange(0, 256)],
        dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _hist(x, out, N: tl.constexpr):
    tl.inline_asm_elementwise(_body(N), constraints="=r,l,l,r",
        args=[x.to(tl.uint64), out.to(tl.uint64), tl.arange(0, 1024)],
        dtype=tl.int32, is_pure=False, pack=1)


def custom_kernel(data):
    x, out = data
    n = x.numel()
    grid = (n // 81920,) if n % 81920 == 0 and 0 < n <= 10485760 else (max(1, (n + 16383) // 16384),)
    _zero.run(out.data_ptr(), grid=(1,), warmup=False, num_warps=8)
    _hist.run(x.data_ptr(), out.data_ptr(), n, grid=grid, warmup=False, num_warps=32, launch_pdl=True)
    return out
