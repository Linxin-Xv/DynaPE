import math
import pytest
import torch
from torch.nn import functional as F
from positional import Dynamics, relative_score
from model import Decoder
from benchmarks import batch

torch.set_num_threads(1)
CFG = dict(vocab=64,width=32,mlp=64,heads=2,layers=2)
KINDS = ["nope","sinusoidal","rope","alibi","xpos","fixed","multiscale","hybrid","learnable","learnable_freq"]


def test_two_dimensional_dynamics():
    torch.manual_seed(9)
    q,k = torch.randn(2,1,1,12,8)
    p = torch.arange(12)
    spiral = Dynamics("multiscale",1,8)
    Q = spiral.transform(q,p,0)
    K = spiral.transform(k,p,0,True)
    expected = q.unflatten(-1,(-1,2)).norm(dim=-1)*(-p[:,None]*spiral.rates()).exp()
    torch.testing.assert_close(Q.unflatten(-1,(-1,2)).norm(dim=-1),expected)
    for m in range(12):
        for n in range(m+1):
            expected = relative_score(q[0,0,m],k[0,0,n],m-n,spiral.rates()[0],spiral.omega)
            torch.testing.assert_close(Q[0,0,m]@K[0,0,n]/math.sqrt(8),expected)
    spiral.fixed_alpha.zero_()
    rope = Dynamics("rope",1,8).transform(q,p,0)
    torch.testing.assert_close(spiral.transform(q,p,0),rope)
    torch.testing.assert_close(q.norm(dim=-1),rope.norm(dim=-1))


@pytest.mark.parametrize("kind",KINDS)
def test_causal_cache_and_offset(kind):
    torch.manual_seed(3)
    net = Decoder(CFG,kind)
    x = torch.randint(64,(2,15))
    full = net(x)
    prefix,cache = net(x[:,:7],return_cache=True)
    torch.testing.assert_close(prefix,full[:,:7])
    torch.testing.assert_close(net(x[:,7:],cache=cache),full[:,7:])
    if kind!="sinusoidal":
        torch.testing.assert_close(net(x,offset=8193),full)
    full.square().mean().backward()
    for p in net.parameters():
        assert p.grad is not None and p.grad.isfinite().all()


@pytest.mark.parametrize("task",["fflm","fflm_lm","mqar","copy","reverse"])
def test_answers(task):
    def make(split):
        return batch(task,32,8,42,split,0)
    x,y,d=make("train")
    assert torch.equal(x,make("train")[0])
    assert not torch.equal(x,make("test")[0])
    assert not torch.equal(make("validation")[0],make("test")[0])
    for b,q in (d>=0).nonzero().tolist():
        src=q-int(d[b,q])
        assert y[b,q]==x[b,src]
        if task.startswith("fflm"):
            assert x[b,q]==4 and x[b,src-1]==2
            assert not (x[b,src+1:q:2]==2).any()
        if task=="mqar":
            assert x[b,src-1]==x[b,q]
    if task!="fflm_lm":
        assert torch.equal(d<0,y==-100)
    if task=="fflm":
        assert ((x[:,::2]==4).sum(1)==1).all()


@pytest.mark.parametrize("dtype",[torch.float32,torch.bfloat16])
def test_long_cached_reference(dtype):
    block = Decoder(CFG,"multiscale").blocks[0]
    x=torch.randn(1,1,32)
    k,v=torch.randn(2,1,2,4095,16)
    with torch.autocast("cpu",dtype=torch.bfloat16,enabled=dtype==torch.bfloat16):
        out,_=block(x,4095,0,(k.to(dtype),v.to(dtype)))
    assert out.isfinite().all()
    # Evaluate the final query independently using factorization in FP64.
    if dtype==torch.float32:
        q,lk,lv=block.qkv(block.norm(x)).unflatten(-1,(3,2,16)).permute(2,0,3,1,4)
        keys=torch.cat((k,lk),2)
        vals=torch.cat((v,lv),2)
        pos=torch.arange(4096,dtype=torch.double)
        def factor(z,p,sign):
            phase=p[:,None]*block.pe.omega.double()
            a,b=z.double().unflatten(-1,(-1,2)).unbind(-1)
            scale=((p[:,None]-2048)*sign*block.pe.rates().double()).exp()
            return torch.stack(((a*phase.cos()-b*phase.sin())*scale,(a*phase.sin()+b*phase.cos())*scale),-1).flatten(-2)
        logits=factor(q,pos[-1:],-1)@factor(keys,pos,1).transpose(-1,-2)/4
        attn=(logits.softmax(-1)@vals.double()).transpose(1,2).flatten(-2).float()
        h=x+block.out(attn)
        torch.testing.assert_close(out,h+block.mlp(h))


def test_learned_rate_gradient_against_difference():
    pe=Dynamics("learnable",1,8)
    t=torch.arange(10)
    x=torch.ones(1,1,10,8)
    def scalar():
        return pe.transform(x,t,0).square().mean()
    grad=torch.autograd.grad(scalar(),pe.raw)[0][0,0]
    with torch.no_grad():
        old=pe.raw[0,0].item()
        pe.raw[0,0]=old+.01
        hi=scalar()
        pe.raw[0,0]=old-.01
        lo=scalar()
    torch.testing.assert_close(grad,(hi-lo)/.02,atol=1e-5,rtol=.002)


def test_xpos_matches_scale_power_and_cache_rotation():
    torch.manual_seed(0)
    pe=Dynamics("xpos",1,8)
    q,k=torch.randn(2,1,1,13,8)
    pos=torch.arange(13)
    actual=pe.transform(q,pos,6) @ pe.transform(k,pos,6,True).transpose(-1,-2)
    def official_form(x,sign):
        scale=((torch.arange(0,8,2)+.4*8)/(1.4*8))**(sign*(pos[:,None]-7)/512)
        phase=pos[:,None]/10000**(torch.arange(4)/4)
        a,b=x[...,::2],x[...,1::2]
        return torch.stack(((a*phase.cos()-b*phase.sin())*scale,
                            (a*phase.sin()+b*phase.cos())*scale),-1).flatten(-2)
    torch.testing.assert_close(actual,official_form(q,1)@official_form(k,-1).transpose(-1,-2))


def test_loss_mask_and_matched_initialization():
    torch.manual_seed(42)
    a=Decoder(CFG,"rope")
    torch.manual_seed(42)
    b=Decoder(CFG,"learnable")
    for name,p in a.named_parameters():
        assert torch.equal(p,dict(b.named_parameters())[name])
    x,y,_=batch("copy",32,4,42,"train",3)
    logits=a(x)
    first=F.cross_entropy(logits.flatten(0,1),y.flatten())
    logits=logits.detach().clone()
    logits[y==-100]=torch.randn_like(logits[y==-100])
    torch.testing.assert_close(first,F.cross_entropy(logits.flatten(0,1),y.flatten()))


@pytest.mark.parametrize("adaptive,uniform",[("adaptive_time","rope"),("adaptive_spiral","multiscale")])
def test_adaptive_time_unit_reduction_and_learned_cache(adaptive,uniform):
    torch.manual_seed(19)
    model=Decoder(CFG,adaptive)
    torch.manual_seed(19)
    reference=Decoder(CFG,uniform)
    x=torch.randint(64,(3,23))
    torch.testing.assert_close(model(x),reference(x))
    for block in model.blocks:
        assert block.scale_penalty.item()==0
        with torch.no_grad():
            block.step_weight.normal_(std=.3)
    full,cache=model(x,return_cache=True)
    prefix,previous=model(x[:,:8],return_cache=True)
    suffix=model(x[:,8:],cache=previous)
    torch.testing.assert_close(full[:,:8],prefix)
    torch.testing.assert_close(full[:,8:],suffix)
    for state in cache:
        steps=state[2].diff(dim=1)
        assert ((steps>=.5)&(steps<=1.5)).all()
    full.square().mean().backward()
    assert all(b.step_weight.grad.abs().sum()>0 for b in model.blocks)


def test_paired_recall_oracles():
    from experiments.paired_recall import probes
    for task,gap in [("fflm",31),("mqar",None)]:
        x,flip,noise,q,y,alt=probes(task,123,gap,0)
        assert (alt!=y).all()
        for inp,expected in [(x,y),(flip,alt),(noise,y)]:
            for b in range(len(inp)):
                for j,read in enumerate(q[b].tolist()):
                    if task=="fflm":
                        last=(inp[b,:read:2]==2).nonzero()[-1].item()*2+1
                        assert read-last==gap
                    else:
                        key=inp[b,read]
                        last=(inp[b,:6:2]==key).nonzero().item()*2+1
                    assert inp[b,last]==expected[b,j]


def test_effective_requires_passing_all_shorter_lengths():
    from experiments.round2_summary import effective
    lengths=[64,128,256,512]
    assert effective(lengths,[1,.95,.8,1],.95)==128
    assert effective(lengths,[.94,1,1,1],.95) is None


@pytest.mark.parametrize("task",["position","state","goal"])
def test_extension_targets(task):
    x,y,d=batch(task,64,16,123,"test",0)
    assert (y[:,:-1]==-100).all()
    for b,row in enumerate(x.tolist()):
        if task=="position":
            marker=row[-1]-8+2
            pos=row.index(marker)+1
            label=row[pos]
            assert d[b,-1]==len(row)-1-pos
        elif task=="state":
            label=row[0]-16
            for op in row[1:-1]:
                if 2<=op<=7:
                    a,bias=divmod(op-2,3)
                    label=((1+a)*label+bias)%17
            label+=16
        else:
            predicted=row[1]-32+row[2:-1].count(3)-row[2:-1].count(2)
            label=int(predicted+(1 if row[-1]==9 else -1)>=row[0]-16)
        assert y[b,-1]==label


@pytest.mark.parametrize("key",[False,True])
def test_nonnormal_block_matches_exp(key):
    pe=Dynamics("matrix_block",2,8)
    a=pe.rates()[0].double()
    w=pe.frequencies().double()
    delta=.5*torch.minimum(a,w)
    G=torch.stack((-a-delta,-w,w,-a+delta),-1).reshape(-1,2,2)
    assert (G@G.mT-G.mT@G).abs().max()>1e-4
    t=torch.tensor([0,3,16,103,511])
    x=torch.randn(1,2,len(t),8,dtype=torch.double)
    mats=torch.linalg.matrix_exp((t-20)[:,None,None,None]*(-G.mT if key else G))
    ref=torch.einsum("tpij,bhtpj->bhtpi",mats,x.reshape(1,2,len(t),4,2))
    torch.testing.assert_close(pe.transform(x,t,20,key),ref.flatten(-2),atol=1e-5,rtol=2e-5)
