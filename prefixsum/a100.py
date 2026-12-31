import torch
import triton
import triton.language as tl


def _sum(v):
    return "".join(f"""
    mov.b64 {{lo,hi}}, {v};
    shfl.sync.bfly.b32 lo, lo, {d}, 31, 0xffffffff;
    shfl.sync.bfly.b32 hi, hi, {d}, 31, 0xffffffff;
    mov.b64 other, {{lo,hi}};
    add.f64 {v}, {v}, other;""" for d in (16, 8, 4, 2, 1))


_SCAN = "".join(f"""
    shfl.sync.up.b32 tmp|p, inc, {d}, 0, 0xffffffff;
    @p add.f32 inc, inc, tmp;""" for d in (1, 2, 4, 8, 16)) + """
    shfl.sync.up.b32 tmp|p, inc, 1, 0, 0xffffffff;
    @!p mov.f32 tmp, 0.0;"""


def _publish(addr, value, pred, tag=2):
    return f"""
    mul.f64 scaled, {value}, 16777216.0;
    cvt.rni.s64.f64 bits, scaled;
    shl.b64 bits, bits, 8;
    shr.s64 check, bits, 8;
    cvt.rn.f64.s64 other, check;
    setp.ne.f64 p, other, scaled;
    and.b64 word, {value}, 0xfffffffffffffff8;
    or.b64 word, word, 4;
    selp.b64 word, word, bits, p;
    or.b64 word, word, {tag};
    @{pred} st.relaxed.gpu.global.u64 [{addr}], word;"""


def _read(v):
    return f"""
    shr.s64 bits, word, 8;
    cvt.rn.f64.s64 {v}, bits;
    mul.f64 {v}, {v}, 0d3e70000000000000;
    and.b64 bits, word, 4;
    setp.ne.u64 p, bits, 0;
    @p and.b64 {v}, word, 0xfffffffffffffff8;"""


def _resolve(early, width, pad, delay):
    code = f"""
    .reg .u32 group, slot, start, count, limit, backoff, done, holes, stop, index, flag;
    .reg .b64 groups, current, ptr;
    .reg .pred last, take, waitp;
    .reg .f64 within, subtotal, carry;
    shr.u32 group, tile, 5;
    and.b32 slot, tile, 31;
    sub.u32 start, tile, slot;
    mov.u32 count, %nctaid.x;
    mad.wide.u32 groups, count, 8, states;
    mad.wide.u32 current, group, {8*pad}, groups;
    sub.u32 count, count, start;
    min.u32 count, count, 32;
    sub.u32 limit, count, 1;"""
    if early:
        code += """
    setp.eq.u32 last, slot, limit;"""
    else:
        code += """
    mov.u32 index, %nctaid.x;
    add.u32 index, index, 31;
    shr.u32 index, index, 5;
    add.u32 index, index, group;
    mad.wide.u32 ptr, index, 8, groups;
    @first atom.acq_rel.gpu.global.add.u32 index, [ptr], 1;
    shfl.sync.idx.b32 index, index, 0, 31, 0xffffffff;
    setp.eq.u32 last, index, limit;"""
    code += f"""
    selp.u32 limit, count, slot, last;
    add.u32 index, start, lane;
    mad.wide.u32 ptr, index, 8, states;
    setp.lt.u32 take, lane, limit;
    mov.u32 backoff, {delay};
    mov.b64 word, 2;
TILES:
    @take ld.relaxed.gpu.global.u64 word, [ptr];
    setp.eq.u64 p, word, 0;
    vote.sync.any.pred waitp, p, 0xffffffff;
    @waitp nanosleep.u32 backoff;
    @waitp shl.b32 backoff, backoff, 1;
    @waitp min.u32 backoff, backoff, 256;
    @waitp bra.uni TILES;{_read("within")}
    mov.f64 subtotal, within;
    setp.ge.u32 p, lane, slot;
    @p mov.f64 within, 0.0;{_sum("within")}
    @!last bra.uni PREFIX;{_sum("subtotal")}{_publish("current", "subtotal", "first")}
PREFIX:
    mov.f64 carry, 0.0;
    setp.eq.u32 p, group, 0;
    @p bra.uni READY;
    sub.s32 index, group, 1;
    sub.s32 index, index, lane;
    mad.wide.u32 ptr, index, {8*pad}, groups;
    setp.lt.u32 take, lane, {width};
    selp.u64 word, 3, 2, take;
    setp.ge.and.s32 take, index, 0, take;
    mov.u32 backoff, {delay};
GROUPS:
    @take ld.relaxed.gpu.global.u64 word, [ptr];
    cvt.u32.u64 flag, word;
    and.b32 flag, flag, 3;
    setp.eq.u32 p, flag, 3;
    vote.sync.ballot.b32 done, p, 0xffffffff;
    setp.eq.u32 p, flag, 0;
    vote.sync.ballot.b32 holes, p, 0xffffffff;
    brev.b32 done, done;
    brev.b32 holes, holes;
    setp.le.u32 waitp, done, holes;
    @waitp nanosleep.u32 backoff;
    @waitp shl.b32 backoff, backoff, 1;
    @waitp min.u32 backoff, backoff, 256;
    @waitp bra.uni GROUPS;
    clz.b32 stop, done;{_read("carry")}
    setp.gt.u32 p, lane, stop;
    @p mov.f64 carry, 0.0;{_sum("carry")}
READY:
    @!last bra.uni OFFSET;
    add.f64 subtotal, subtotal, carry;{_publish("current", "subtotal", "first", 3)}
OFFSET:
    add.f64 carry, carry, within;
    cvt.rn.f32.f64 tmp, carry;
    @first st.shared.f32 [base], tmp;"""
    return code


def _code(tile, early, low, width, pad, delay, load, store, scalar):
    short, extra = divmod(tile // 128, 7)
    vec = short + 1
    rows = range(vec)
    cp = load == "cp" and not scalar
    code = f"""{{
    .shared .u32 ticket;
    .shared .f32 base, sums[7];
    .reg .u32 tid, lane, warp, tile, sm, addr, lo, hi, row;
    .reg .b64 src, dst, states, entry, word, bits, check, offset;
    .reg .pred p, first, leader, resolver, active, publisher, longer;
    .reg .f64 agg, scaled, other;
    .reg .f32 a<{vec}>, b<{vec}>, c<{vec}>, d<{vec}>, inc, tmp, run;
    mov.u32 tid, %tid.x;
    mov.u32 lane, %laneid;
    shr.u32 warp, tid, 5;
    setp.eq.u32 first, lane, 0;
    setp.eq.u32 leader, tid, 0;
    setp.eq.u32 resolver, warp, 7;
    setp.eq.u32 publisher, warp, 0;
    setp.lt.u32 active, lane, 7;
    @leader atom.global.add.u32 tile, [$3], 1;
    @leader st.shared.u32 [ticket], tile;
    bar.sync 0;
    ld.shared.u32 tile, [ticket];
    add.u64 states, $3, 8;
    mad.wide.u32 entry, tile, 8, states;
    @resolver bra.uni LOOK;
    setp.lt.u32 longer, warp, {extra};
    min.u32 row, warp, {extra};
    mad.lo.u32 row, warp, {short}, row;
    mad.lo.u32 row, row, 32, lane;
    mul.wide.u32 offset, tile, {tile*4};
    mad.wide.u32 offset, row, 16, offset;
    add.u64 src, $1, offset;
    add.u64 dst, $2, offset;
    mov.u32 sm, sums;
    mad.lo.u32 addr, lane, 4, sm;
    mad.lo.u32 sm, warp, 4, sm;"""
    if scalar:
        code += f"""
    .reg .s64 left;
    shr.u64 offset, offset, 2;
    sub.s64 left, $4, offset;
    @!longer min.s64 left, left, {128*short};"""
    if cp:
        code += """
    .shared .align 16 .b32 stage[8192];
    .reg .u32 buf;
    mov.u32 buf, stage;
    mad.lo.u32 buf, row, 16, buf;"""
        for i in rows:
            guard = "@longer " if i == short else ""
            code += f"\n    {guard}cp.async.cg.shared.global [buf+{512*i}], [src+{512*i}], 16;"
        code += """
    cp.async.commit_group;
    cp.async.wait_group 0;"""

    def transfer(i, write):
        regs = [f"{r}{i}" for r in "abcd"]
        if scalar:
            text = ""
            for j, r in enumerate(regs):
                k = 128*i + j
                text += f"\n    setp.gt.s64 p, left, {k};"
                if write:
                    text += f"\n    @p st.global.f32 [dst+{4*k}], {r};"
                else:
                    text += f"\n    mov.f32 {r}, 0.0; @p ld.global.f32 {r}, [src+{4*k}];"
            return text
        v = "{" + ",".join(regs) + "}"
        guard = "@longer " if i == short else ""
        if write:
            return f"\n    {guard}st.global{store}.v4.f32 [dst+{512*i}], {v};"
        op, ptr = ("shared", "buf") if cp else ("global" + load, "src")
        zero = "".join(f"\n    mov.f32 {r}, 0.0;" for r in regs) if guard else ""
        return zero + f"\n    {guard}ld.{op}.v4.f32 {v}, [{ptr}+{512*i}];"

    code += "".join(transfer(i, False) for i in rows)
    if low and tile == 32768 and not scalar:
        code += """
    add.u32 row, tile, 32;
    mov.u32 lo, %nctaid.x;
    setp.lt.u32 p, row, lo;
    mad.wide.u32 src, row, 131072, $1;
    mad.wide.u32 src, tid, 128, src;
    @p prefetch.global.L2 [src];
    @p prefetch.global.L2 [src+28672];
    @p prefetch.global.L2 [src+57344];
    @p prefetch.global.L2 [src+86016];
    setp.lt.and.u32 p, tid, 128, p;
    @p prefetch.global.L2 [src+114688];"""
    code += """
    .shared .f64 partial[7];
    .reg .u32 ptr64;
    .reg .f64 pair;
    mov.f64 agg, 0.0;"""
    for i in rows:
        code += f"""
    cvt.f64.f32 other, a{i};
    cvt.f64.f32 pair, b{i};
    add.f64 pair, pair, other;
    cvt.f64.f32 other, c{i};
    cvt.f64.f32 scaled, d{i};
    add.f64 other, other, scaled;
    add.f64 pair, pair, other;
    add.f64 agg, agg, pair;"""
    code += f"""{_sum("agg")}
    mov.u32 ptr64, partial;
    mad.lo.u32 row, warp, 8, ptr64;
    @first st.shared.f64 [row], agg;"""
    publish = f"""
    mad.lo.u32 row, lane, 8, ptr64;
    mov.f64 agg, 0.0;
    @active ld.shared.f64 agg, [row];{_sum("agg")}{_publish("entry", "agg", "first")}"""
    if early:
        code += f"""
    barrier.sync 1, 224;
    @!publisher bra.uni LOCAL;{publish}
LOCAL:"""
    if low:
        code += f"""
    .shared .f32 offsets[{7*vec}];
    .reg .u32 off;
    mov.u32 off, offsets;
    mad.lo.u32 off, warp, {4*vec}, off;"""
    else:
        code += f"\n    .reg .f32 shift<{vec}>;"
    code += "\n    mov.f32 run, 0.0;"
    for i in rows:
        code += f"""
    add.f32 b{i}, b{i}, a{i};
    add.f32 c{i}, c{i}, b{i};
    add.f32 d{i}, d{i}, c{i};
    mov.f32 inc, d{i};{_SCAN}"""
        if low:
            code += f"\n    @first st.shared.f32 [off+{4*i}], run;"
            code += "".join(f"\n    add.f32 {r}{i}, {r}{i}, tmp;" for r in "abcd")
        else:
            code += f"\n    add.f32 shift{i}, run, tmp;"
        code += """
    shfl.sync.idx.b32 inc, inc, 31, 31, 0xffffffff;
    add.f32 run, run, inc;"""
    code += """
    @first st.shared.f32 [sm], run;
    barrier.sync 1, 224;
    @!publisher bra.uni OUTPUT;
    mov.f32 inc, 0.0;
    @active ld.shared.f32 inc, [addr];"""
    if not early:
        code += publish
    code += f"""{_SCAN}
    @active st.shared.f32 [addr], tmp;
    bra.uni OUTPUT;
LOOK:{_resolve(early, width, pad, delay)}
OUTPUT:
    bar.sync 0;
    @resolver bra.uni END;
    ld.shared.f32 run, [base];
    ld.shared.f32 tmp, [sm];
    add.f32 run, run, tmp;"""
    for i in rows:
        if low:
            code += f"\n    ld.shared.f32 tmp, [off+{4*i}];"
        code += f"\n    add.f32 inc, run, {'tmp' if low else f'shift{i}'};"
        code += "".join(f"\n    add.f32 {r}{i}, {r}{i}, inc;" for r in "abcd")
        code += transfer(i, True)
    return code + "\nEND:\n    mov.u32 $0, tid;\n}"


def _variant(tile, early=True, low=False, width=32, pad=1, delay=32, load="", store=""):
    return tile, pad, tuple(_code(tile, early, low, width, pad, delay, load, store, s) for s in (False, True))


_VARIANTS = (
    _variant(8192, False, load="cp", store=".cs"),
    _variant(2048, False, load=".cs", store=".cs"),
    _variant(16384, False, load=".cs", store=".cs"),
    _variant(32768, pad=4),
    _variant(4096, low=True, width=8, pad=16),
    _variant(8192, low=True, store=".cs"),
    _variant(32768, width=8, pad=16, delay=256),
    _variant(32768),
    _variant(32768, low=True),
)


@triton.jit
def _scan(x, y, state, n, code: tl.constexpr):
    args = [x.to(tl.int64), y.to(tl.int64), state.to(tl.int64), tl.cast(n, tl.int64)]
    tl.inline_asm_elementwise(code, "=r,l,l,l,l", args,
                              tl.int32, is_pure=False, pack=1)


def custom_kernel(data):
    x, y = data
    n = x.numel()
    if n:
        tile, pad, code = _VARIANTS[min(8, max(0, (n - 1).bit_length() - 18))]
        blocks = triton.cdiv(n, tile)
        groups = triton.cdiv(blocks, 32)
        state = torch.zeros(1 + blocks + groups * (pad + (n <= 1048576)), device=x.device, dtype=torch.int64)
        full = n % tile == 0 and (x.data_ptr() | y.data_ptr()) % 16 == 0
        _scan[(blocks,)](x, y, state, n, code[not full], num_warps=8)
    return y
