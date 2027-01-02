import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import mbarrier


@gluon.constexpr_function
def _ptx(mask, pdl, static):
    def wait(label, offset, phase="phase", addr="slot"):
        return f"""
    {label}:
        mbarrier.try_wait.parity.shared::cta.b64 ok,[{addr}+{offset}],{phase};
        @!ok bra {label};"""

    def free(label, depth, offset):
        initial = f"""@!p bra reuse_output;
        {wait("readers", 32)}
        bra vacant_free;
    reuse_output:""" if static and offset == 56 else f"@p bra {label}_free;"
        return f"""
        setp.lt.u32 p,iter,{depth}; {initial}
        sub.u32 i,iter,{depth}; and.b32 j,i,7; mad.lo.u32 ptr,j,1088,meta;
        shr.u32 i,i,3; and.b32 i,i,1;
        {wait(label, offset, "i", "ptr")}
    {label}_free:"""

    entry = """
        and.b32 s,iter,7; shr.u32 phase,iter,3; and.b32 phase,phase,1;
        mad.lo.u32 slot,s,1088,meta;"""
    inp = "and.b32 s,iter,3; mad.lo.u32 buf,s,36864,sm;"
    out = "and.b32 s,iter,1; mad.lo.u32 buf,s,36864,sm; add.u32 buf,buf,147456;"

    sync = "griddepcontrol.wait;" if pdl else ""
    first = ""
    offset = ""
    prefetch = "setp.ge.u32 p,iter,6; setp.lt.and.u32 p,i,nt,p;"
    if static:
        inp += " setp.lt.u32 p,iter,2; @p add.u32 buf,buf,147456;"
        first = f"""
        setp.ge.u32 p,iter,6; @p bra reuse;
        mov.u32 i,%nctaid.x; mov.u32 tile,%ctaid.x;
        mad.lo.u32 tile,iter,i,tile;
        {"@done " + sync if pdl else ""}
        bra issue;
    reuse:
        {"setp.eq.u32 p,iter,6; @p " + sync if pdl else ""}"""
        offset = "mov.u32 i,%nctaid.x; @!done mad.lo.u32 tile,i,6,tile;"
        prefetch = "setp.lt.u32 p,i,nt;"

    def vec(i):
        return "{" + ",".join(f"v{j}" for j in range(i, i + 4)) + "}"

    loads = "".join(f"ld.shared.v4.f32 {vec(i)},[ptr+{4*i}];" for i in range(0, 36, 4))
    sums = f"ld.shared.v4.f32 {vec(0)},[ptr];"
    for i in range(4, 36, 4):
        sums += f"ld.shared.v4.f32 {vec(4)},[ptr+{4*i}];"
        sums += "".join(f"add.rn.f32 v{j},v{j},v{j+4};" for j in range(4))
    chunks = ""
    for k in (0, 128):
        chunks += f"""
        mad.lo.u32 ptr,r,144,buf; add.u32 ptr,ptr,{144*k};
        {sums}
        add.rn.f32 v0,v0,v1; add.rn.f32 v2,v2,v3; add.rn.f32 v0,v0,v2;
        mad.lo.u32 ptr,r,4,slot; st.shared.f32 [ptr+{64+4*k}],v0;"""

    offsets = "".join(f"add.rn.f32 v{i},v{i},v{i-1};" for i in range(1, 8))
    offsets += "mov.f32 total,v7;"
    offsets += "".join(f"""
        shfl.sync.up.b32 f|ok,total,{d},0,0xffffffff;
        @ok add.rn.f32 total,total,f;""" for d in (1, 2, 4, 8, 16))
    offsets += """
        shfl.sync.idx.b32 base,total,31,31,0xffffffff;
        fma.rn.f32 f,base,0fbd000000,v7;"""
    offsets += "".join(f"""
        shfl.sync.bfly.b32 v8,f,{d},31,0xffffffff;
        add.rn.f32 f,f,v8;""" for d in (16, 8, 4, 2, 1))
    offsets += "add.rn.f32 base,base,f; sub.rn.f32 f,total,v7;"
    offsets += "".join(f"add.rn.f32 v{i},v{i-1},f;" for i in range(7, 0, -1))
    offsets += "mov.f32 v0,f; mov.f32 total,base;"

    local = "".join(f"add.rn.f32 v{i},v{i},v{i-1};" for i in range(36) if i % 4)
    scan = "".join(f"""
        add.rn.f32 v{i},v{i},base; add.rn.f32 v{i+1},v{i+1},base;
        add.rn.f32 v{i+2},v{i+2},base; add.rn.f32 v{i+3},v{i+3},base;
        mov.f32 base,v{i+3};""" for i in range(0, 36, 4))
    stores = "".join(f"st.shared.v4.f32 [ptr+{4*i}],{vec(i)};" for i in range(0, 36, 4))

    batch = ""
    fetch = ""
    poll = ""
    for q in range(5):
        fetch += f"""
        add.u32 i,index,{32*q};
        setp.lt.u32 p,i,count;
        setp.ge.u32 group{q},i,head; setp.lt.and.u32 group{q},i,mid,group{q};
        add.u32 j,pos,i;
        setp.ge.u32 ok,i,mid; @ok mad.lo.u32 j,ng,7,j;
        @group{q} add.u32 j,gbias,i;
        mad.wide.u32 a{q},j,32,flags;
        mov.u64 w{q},8; @p ld.relaxed.gpu.global.u64 w{q},[a{q}];"""
        limit = f"""@!p bra got{q};
        mov.u64 now,%clock64; sub.u64 now,now,start;
        setp.lt.u64 p,now,1000000; @!p mov.u32 bad,16;""" if static else ""
        poll += f"""
    poll{q}:
        mov.b64 {{lo,hi}},w{q}; and.b32 i,lo,15;
        setp.ne.u32 p,i,8; {limit}
        @p ld.relaxed.gpu.global.u64 w{q},[a{q}]; @p bra poll{q};
    got{q}:
        or.b32 bad,bad,lo;
        @group{q} shr.s64 w{q},w{q},20;
        @group{q} cvt.rn.f64.s64 val,w{q};
        @group{q} mul.rn.f64 val,val,0d3e90000000000000;
        @!group{q} cvt.f64.f32 val,hi;
        add.rn.f64 gap,gap,val;"""

        if q in (1, 3, 4):
            batch += fetch + poll
            fetch, poll = "", ""

    retry = """
        @!ok bra combine;
        setp.ne.u32 p,ng,0; mov.u32 ng,0; @p bra lookup;
        mov.b64 gap,0; mov.u32 i,pos;
    check:
        mad.wide.u32 addr,i,32,flags;
        ld.relaxed.gpu.global.u64 word,[addr];
        mov.b64 {lo,hi},word;
        shfl.sync.idx.b32 lo,lo,0,31,0xffffffff;
        setp.ne.u32 p,lo,8; @p bra missing;
        @lead cvt.f64.f32 val,hi; @lead add.rn.f64 gap,gap,val;
        bra include;
    missing:
        mad.wide.u32 src,i,36864,$1; mad.wide.u32 src,lane,4,src;
        mov.u32 j,288;
    recompute:
        ld.global.f32 f,[src]; cvt.f64.f32 val,f; add.rn.f64 gap,gap,val;
        add.u64 src,src,128; sub.u32 j,j,1; setp.ne.u32 p,j,0; @p bra recompute;
    include:
        add.u32 i,i,1; setp.lt.u32 p,i,tile; @p bra check;
    combine:""" if static else "@ok mov.u32 ng,0; @ok bra lookup;"

    fold = "".join(f"""
        mov.b64 {{lo,hi}},gap;
        shfl.sync.bfly.b32 lo,lo,{d},31,0xffffffff;
        shfl.sync.bfly.b32 hi,hi,{d},31,0xffffffff;
        mov.b64 val,{{lo,hi}}; add.rn.f64 gap,gap,val;""" for d in (16, 8, 4, 2, 1))

    def tail(load):
        if mask == -1:
            return ""
        op = "ld.global.f32 f,[addr]; st.shared.f32 [ptr],f;" if load else "ld.shared.f32 f,[ptr]; st.global.f32 [addr],f;"
        return f"""
        and.b32 i,size,{mask}; setp.eq.u32 p,i,size; @p bra aligned{load};
    extra{load}:
        add.u32 ptr,buf,i; cvt.u64.u32 addr,i; add.u64 addr,src,addr;
        {op}
        add.u32 i,i,4; setp.lt.u32 p,i,size; @p bra extra{load};
    aligned{load}:
        and.b32 size,size,{mask};"""

    return f"""{{
        .reg .pred ok,p,lead,done,group<5>;
        .reg .u32 tid,warp,lane,sm,meta,slot,buf,phase,iter,s,i,j,r,ptr,tile,size,off,nt;
        .reg .u32 pos,head,mid,ng,gbias,count,index,bad;
        .reg .b32 lo,hi;
        .reg .u64 flags,addr,src,policy,keep,hint,word,a<5>,w<5>;
        .reg .u64 start,now;
        .reg .f32 f,v<36>,base,total;
        .reg .f64 prefix,gap,val;
        mov.u32 tid,%tid.x; mov.u32 lane,%laneid; shr.u32 warp,tid,5;
        mov.u32 sm,global_smem; add.u32 meta,sm,221184;
        mad.lo.u32 slot,tid,1088,meta;
        setp.lt.u32 p,tid,8;
        @p mbarrier.init.shared::cta.b64 [slot],1;
        @p mbarrier.init.shared::cta.b64 [slot+8],1;
        @p mbarrier.init.shared::cta.b64 [slot+16],1;
        @p mbarrier.init.shared::cta.b64 [slot+24],8;
        @p mbarrier.init.shared::cta.b64 [slot+32],9;
        @p mbarrier.init.shared::cta.b64 [slot+56],1;
        fence.mbarrier_init.release.cluster;
        fence.proxy.async.shared::cta;
        bar.sync 0;
        setp.eq.u32 lead,lane,0;
        add.u32 nt,$4,36863; div.u32 nt,nt,36864;
        setp.lt.u32 p,warp,16; @p bra scanners;
        setmaxnreg.dec.sync.aligned.u32 40;
        setp.ge.u32 p,warp,23; @p bra end;
        setp.ge.and.u32 p,warp,21,!lead; @p bra end;
        {"setp.ne.u32 p,warp,21; @p " + sync if static and pdl else sync}
        add.u64 flags,$3,32;
        mov.u32 iter,0; mov.u32 pos,0; mov.b64 prefix,0;
        sub.u32 r,tid,512;
        setp.lt.u32 p,warp,20; @p bra reduce;
        setp.eq.u32 p,warp,20; @p bra resolve;
        setp.eq.u32 p,warp,22; @p bra storer;

        mov.u32 tile,0;
    load:
        {entry}
        {inp}
        setp.ge.u32 done,tile,nt;
        {first}
        {free("empty", 4, 32)}
        @!done atom.global.add.u32 tile,[$3],1;
        {offset}
    issue:
        st.shared.u32 [slot+40],tile;
        setp.ge.u32 p,tile,nt;
        @p mbarrier.arrive.shared::cta.b64 _,[slot];
        @done bra end;
        @p bra next;
        mul.lo.u32 off,tile,36864; sub.u32 size,$4,off; min.u32 size,size,36864;
        st.shared.u32 [slot+44],size;
        cvt.u64.u32 src,off; add.u64 src,src,$1;
        {tail(True)}
        setp.ne.u32 p,size,0;
        @!p mbarrier.arrive.shared::cta.b64 _,[slot];
        @p mbarrier.arrive.expect_tx.shared::cta.b64 _,[slot],size;
        @p cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [buf],[src],size,[slot];
        add.u32 i,tile,190; {prefetch}
        @!p bra next;
        mul.lo.u32 off,i,36864; sub.u32 size,$4,off; min.u32 size,size,36864;
        and.b32 size,size,{mask}; setp.ne.u32 p,size,0;
        cvt.u64.u32 addr,off; add.u64 addr,addr,$1;
        @p cp.async.bulk.prefetch.L2.global [addr],size;
    next:
        add.u32 iter,iter,1; bra load;

    reduce:
        {entry}
        {inp}
        {wait("landed", 0)}
        ld.shared.u32 tile,[slot+40]; setp.ge.u32 done,tile,nt;
        setp.eq.and.u32 p,r,0,done; @p mbarrier.arrive.shared::cta.b64 _,[slot+8];
        @done bra end;
        ld.shared.u32 size,[slot+44];
        setp.eq.u32 p,size,36864; @p bra chunks;
        mov.u32 j,0; mad.lo.u32 i,r,4,size;
    pad:
        add.u32 ptr,buf,i; setp.lt.u32 p,i,36864;
        @p st.shared.u32 [ptr],j;
        add.u32 i,i,512; setp.lt.u32 p,i,36864; @p bra pad;
        barrier.cta.sync 1,128;
    chunks:
        {chunks}
        barrier.cta.sync 1,128;
        setp.eq.u32 p,r,0; @p mbarrier.arrive.shared::cta.b64 _,[slot+32];
        setp.ge.u32 p,r,32; @p bra reduced;
        mad.lo.u32 ptr,lane,32,slot;
        ld.shared.v4.f32 {vec(0)},[ptr+64]; ld.shared.v4.f32 {vec(4)},[ptr+80];
        {offsets}
        st.shared.v4.f32 [ptr+64],{vec(0)}; st.shared.v4.f32 [ptr+80],{vec(4)};
        bar.warp.sync 0xffffffff;
        setp.ne.u32 p,lane,31; @p bra reduced;
        st.shared.f32 [slot+48],total;
        mad.wide.u32 addr,tile,32,flags;
        mov.u32 lo,8; mov.b64 word,{{lo,total}};
        st.relaxed.gpu.global.u64 [addr],word;
        shr.u32 i,tile,3; add.u32 i,i,nt; mad.wide.u32 addr,i,32,flags;
        mul.rn.f32 f,total,0f4a800000; cvt.rni.s64.f32 word,f;
        cvt.rn.f32.s64 base,word; setp.ne.f32 p,base,f;
        abs.f32 f,total; setp.ge.or.f32 p,f,0f48800000,p;
        shl.b64 word,word,20; selp.u64 src,17,1,p; add.u64 word,word,src;
        red.relaxed.gpu.global.add.u64 [addr],word;
        mbarrier.arrive.shared::cta.b64 _,[slot+8];
    reduced:
        add.u32 iter,iter,1; bra reduce;

    resolve:
        {entry}
        {wait("aggregate", 8)}
        ld.shared.u32 tile,[slot+40]; setp.ge.u32 done,tile,nt;
        @done bra end;
        add.u32 i,pos,7; and.b32 i,i,-8; min.u32 i,i,tile;
        sub.u32 head,i,pos; shr.u32 j,i,3;
        add.u32 gbias,nt,j; sub.u32 gbias,gbias,head;
        shr.u32 ng,tile,3; sub.u32 ng,ng,j;
        {"mov.u64 start,%clock64;" if static else ""}
    lookup:
        add.u32 mid,head,ng;
        sub.u32 count,tile,pos; mul.lo.u32 i,ng,7; sub.u32 count,count,i;
        mov.b64 gap,0; mov.u32 index,lane; mov.u32 bad,0;
    batch:
        {batch}
        add.u32 index,index,160; sub.u32 i,index,lane;
        setp.lt.u32 p,i,count; @p bra batch;
        and.b32 bad,bad,240; setp.ne.u32 p,bad,0;
        vote.sync.any.pred ok,p,0xffffffff;
        {retry}
        {fold}
        ld.shared.f32 total,[slot+48];
        add.rn.f64 prefix,prefix,gap; cvt.rn.f32.f64 base,prefix;
        cvt.f64.f32 val,total; add.rn.f64 prefix,prefix,val;
        add.u32 pos,tile,1;
        bar.warp.sync 0xffffffff;
        @lead st.shared.f32 [slot+52],base;
        @lead mbarrier.arrive.shared::cta.b64 _,[slot+16];
        add.u32 iter,iter,1; bra resolve;

    scanners:
        {sync}
        setmaxnreg.inc.sync.aligned.u32 88;
        shr.u32 iter,tid,8; and.b32 r,tid,255;
    scan:
        {entry}
        {inp}
        {wait("input_ready", 0)}
        ld.shared.u32 tile,[slot+40]; setp.ge.u32 done,tile,nt;
        @done bra ready;
        ld.shared.u32 size,[slot+44]; setp.eq.u32 p,size,36864; @p bra full;
        {wait("padded", 8)}
    full:
        mad.lo.u32 ptr,r,144,buf;
        {loads}
        {local}
        bar.warp.sync 0xffffffff;
        @lead mbarrier.arrive.shared::cta.b64 _,[slot+32];
        {wait("carry", 16)}
        mad.lo.u32 ptr,r,4,slot;
        ld.shared.f32 f,[ptr+64]; ld.shared.f32 base,[slot+52];
        add.rn.f32 base,base,f;
        {free("vacant", 2, 56)}
        {out}
        mad.lo.u32 ptr,r,144,buf;
        {scan}
        {stores}
        fence.proxy.async.shared::cta;
    ready:
        bar.warp.sync 0xffffffff;
        @lead mbarrier.arrive.shared::cta.b64 _,[slot+24];
        @done bra end;
        add.u32 iter,iter,2; bra scan;

    storer:
        createpolicy.fractional.L2::evict_first.b64 policy,1.0;
        createpolicy.fractional.L2::evict_last.b64 keep,1.0;
    store:
        {entry}
        {out}
        {wait("output", 24)}
        ld.shared.u32 tile,[slot+40]; setp.ge.u32 done,tile,nt;
        @done bra drain;
        ld.shared.u32 size,[slot+44];
        mad.wide.u32 src,tile,36864,$2;
        {tail(False)}
        mad.lo.u32 i,tile,36864,size;
        setp.le.u32 p,i,134217728; selp.u64 hint,keep,policy,p;
        setp.eq.and.u32 p,tile,3640,!p;
        mov.u32 j,32768;
        @p cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [src],[buf],j,keep;
        @p add.u64 src,src,32768; @p add.u32 buf,buf,32768; @p sub.u32 size,size,32768;
        setp.ne.u32 p,size,0;
        @p cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [src],[buf],size,hint;
        cp.async.bulk.commit_group;
        cp.async.bulk.wait_group.read 0;
        mbarrier.arrive.shared::cta.b64 _,[slot+56];
        add.u32 iter,iter,1; bra store;
    drain:
        cp.async.bulk.wait_group 0;
    end:
        mov.u32 $0,0;
    }}"""


@gluon.jit
def _scan(x, y, state, nbytes, MASK: gl.constexpr, PDL: gl.constexpr, STATIC: gl.constexpr):
    buf = mbarrier.allocate_mbarrier(batch=28737)
    mbarrier.init(buf.index(28736), count=1)
    gl.inline_asm_elementwise(_ptx(MASK, PDL, STATIC), "=r,l,l,l,r",
                              [x.to(gl.uint64), y.to(gl.uint64), state.to(gl.uint64), nbytes],
                              dtype=gl.int32, is_pure=False, pack=1)


def custom_kernel(data):
    x, y = data
    n = x.numel()
    if not 0 < n == y.numel() <= 268435456:
        raise ValueError("invalid scan sizes")
    tiles = (n + 9215) // 9216
    state = torch.zeros(4 * (1 + tiles + (tiles + 7) // 8), dtype=torch.int64, device=x.device)
    xp, yp = x.data_ptr(), y.data_ptr()
    mask = 0 if (xp | yp) & 15 else -16 if n % 4 else -1
    pdl, static = True, True
    _scan.run(xp, yp, state.data_ptr(), n * 4, mask, pdl, static,
              grid=(min(148, tiles),), warmup=False, num_warps=32, maxnreg=64, launch_pdl=pdl)
    return y
