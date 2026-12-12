"""Matched physical-HU alignment architectures and strict checkpoint loading for CT-RATE."""
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from stage1_v3_data import OUT

PROJECT = Path("/home/root123/ddw/primus-baseline")
LEGACY = PROJECT / "experiments/loop-v2"
for path in (LEGACY/"stage3_clean", LEGACY/"stage3_iter2", LEGACY/"stage2", LEGACY/"stage1",
             LEGACY/"infra", LEGACY, PROJECT/"trainers", PROJECT):
    if str(path) not in sys.path:
        sys.path.append(str(path))

import e1_models
from clean_models import ElasticLoopClean, positioned

SHALLOW = "S2a_v3_aligned"
DEEP = "StageI_v3"
DEPTHS = (8, 12, 16)


class ShallowEncoder(e1_models.Dense):
    def __init__(self, native):
        super().__init__(native, "S2a")
        self.requires_grad_(True)
        self.up_projection.requires_grad_(False)

    def alignment(self, image):
        x, rope, _ = positioned(self.net.eva, self.net.down_projection(image))
        for block in self.net.eva.blocks[:6]:
            x = block(x, rope=rope)
        h6 = x
        for block in self.net.eva.blocks[6:]:
            x = block(x, rope=rope)
        return h6, (self.net.eva.norm(x),)

    def tokens(self, image, depth=8):
        if depth not in (None, 8):
            raise ValueError("S2a v3 is an eight-block encoder")
        _, (z,) = self.alignment(image)
        return {8:z} if depth is None else z


class ExitNorms(nn.Module):
    """Three independent sets of four outer Coda norms and one terminal norm."""
    def __init__(self, blocks, terminal):
        super().__init__()
        for i, block in enumerate(blocks):
            for name in ("norm1", "norm2"):
                original = getattr(block,name)
                for field in ("weight","bias"):
                    parameter = getattr(original,field)
                    self.register_parameter(f"coda{i}_{name}_{field}",
                                            nn.Parameter(parameter.detach().repeat(3,1)))
        self.final_weight = nn.Parameter(terminal.weight.detach().repeat(3,1))
        self.final_bias = nn.Parameter(terminal.bias.detach().repeat(3,1))
        self.final_eps = terminal.eps

    def block_row(self, block, exit_index):
        return tuple(getattr(self,f"coda{block}_{norm}_{field}")[exit_index]
                     for norm in ("norm1","norm2") for field in ("weight","bias"))

    def final(self,x,index):
        return F.layer_norm(x,(x.shape[-1],),self.final_weight[index],self.final_bias[index],self.final_eps)


class LoopEncoder(ElasticLoopClean):
    def __init__(self,native):
        super().__init__(native,use_cycle_bridges=False)
        self.coda_norms=ExitNorms(self.coda,self.position.norm)
        self.coda_eps=tuple(float(b.norm1.eps) for b in self.coda)
        if any(float(b.norm2.eps)!=eps for b,eps in zip(self.coda,self.coda_eps)):
            raise ValueError("Native Coda epsilons differ within a block")
        self.coda=nn.ModuleList(e1_models.historical.GeneratorBlock(b) for b in self.coda)
        self.position.norm=nn.Identity()
        del self.gate
        self.requires_grad_(True)
        self.up_projection.requires_grad_(False)

    def exit_at(self,x,rope,index):
        for i,block in enumerate(self.coda):
            x=block(x,rope,self.coda_norms.block_row(i,index),self.norms.width,self.coda_eps[i])
        return self.coda_norms.final(x,index)

    def alignment(self,image):
        states,rope,_=self.cycle_states(image)
        return states[-1],tuple(self.exit_at(x,rope,i) for i,x in enumerate(states))

    def tokens(self,image,depth=16):
        if depth is None:
            return dict(zip(DEPTHS,self.alignment(image)[1]))
        if depth not in DEPTHS:
            raise ValueError(f"Unknown v3 depth {depth}")
        which=DEPTHS.index(depth)
        x,rope,_=self.prefix(image)
        for cycle in range(1,which+1):
            x=self.cycle(x,rope,cycle)
        return self.exit_at(x,rope,which)

    def encode(self,image,depth=16):
        return self.tokens(image,depth)


def build_v3(arm):
    if arm not in (SHALLOW,DEEP):
        raise ValueError(f"Unknown v3 arm {arm}")
    with torch.inference_mode(False), torch.enable_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        native=e1_models.official()
        model=ShallowEncoder(native) if arm==SHALLOW else LoopEncoder(native)
    return model


def parameter_table(model,arm):
    named=list(model.named_parameters(remove_duplicate=False))
    if len({id(p) for _,p in named})!=len(named):
        raise ValueError("A parameter is registered under more than one name")
    rows=[dict(name=n,shape=list(p.shape),numel=p.numel(),trainable=p.requires_grad) for n,p in named]
    n=sum(r["numel"] for r in rows)
    dec=sum(p.numel() for p in model.up_projection.parameters())
    if n!={SHALLOW:73470843,DEEP:73515771}[arm] or dec!=1205595:
        raise ValueError(f"Unexpected {arm} parameter counts: total={n}, decoder={dec}")
    trainable=sum(r["numel"] for r in rows if r["trainable"])
    if trainable!=n-dec:
        raise ValueError("All and only encoder parameters must be trainable")
    result=dict(parameters=rows,total=n,trainable_encoder=trainable,frozen_decoder=dec)
    if arm==DEEP:
        from models_iter2 import PreCodaGateV2
        coda=sum(p.numel() for p in model.coda_norms.parameters())
        norms=sum(p.numel() for p in model.norms.parameters())
        gate=sum(p.numel() for p in PreCodaGateV2().parameters())
        if (coda,coda-8640,norms,gate,n+gate)!=(25920,17280,41472,58371,73574142):
            raise ValueError("Per-exit Coda normalization or optional gate count differs")
        result.update(coda_final_logical_norms=coda,net_added_vs_single_coda_norms=coda-8640,
                      core_logical_norms=norms,optional_gate_excluded=gate,total_if_gate_attached=n+gate)
    return result


def load_v3_encoder(arm,device="cpu"):
    from safetensors.torch import load_file
    from stage1_v3_data import read,digest,ROOT
    result=read(ROOT/"StageI_v3_pair.json")
    if result["status"]!="complete":
        raise RuntimeError("Both 1,000-step arms must finish before CT-RATE evaluation")
    path=OUT/(arm+".safetensors")
    if result["arms"][arm]["checkpoint_sha256"]!=digest(path):
        raise ValueError(f"Stage-I v3 checkpoint digest mismatch for {arm}")
    model=build_v3(arm)
    model.load_state_dict(load_file(str(path),device="cpu"),strict=True)
    return model.eval().requires_grad_(False).to(device)
