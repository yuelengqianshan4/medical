"""Count PyTorch-registered FLOPs on the actual Inductor forward/backward partitions."""
from collections import Counter


def partition_counts(graph):
    from torch.fx.node import map_arg
    from torch.utils.flop_counter import flop_registry
    ops=Counter()
    for node in graph.nodes:
        packet=getattr(node.target,"overloadpacket",None)
        formula=flop_registry.get(packet)
        if node.op!="call_function" or formula is None:
            continue
        args,kwargs=map_arg((node.args,node.kwargs),lambda value:value.meta["val"])
        ops[str(packet)]+=int(formula(*args,**kwargs,out_val=node.meta.get("val")))
    return {"total":sum(ops.values()), "by_operator":dict(ops)}


def compile_counted(module, ledger):
    import torch
    from torch._functorch import config as aot_config
    from torch._inductor.compile_fx import compile_fx, compile_fx_inner
    # A serialized AOT wrapper skips the partition callback entirely. Keep the
    # lower FX/kernel caches enabled while observing every new process's graphs.
    aot_config.enable_autograd_cache=False
    aot_config.enable_remote_autograd_cache=False
    def backend(graph, inputs):
        def inner(partition, examples, **kwargs):
            phase="backward" if kwargs.get("is_backward") else "forward"
            counts=partition_counts(partition.graph)
            if phase in ledger and ledger[phase]!=counts:
                raise RuntimeError("Fixed-shape alignment recompiled with different operator counts")
            ledger[phase]=counts
            return compile_fx_inner(partition, examples, **kwargs)
        return compile_fx(graph,inputs,inner_compile=inner)
    return torch.compile(module,backend=backend,fullgraph=True,dynamic=False)


def executed_flops(eager, compiled, calls, phases):
    if calls==1:
        return eager["total"]
    if set(compiled)!=set(phases):
        raise ValueError(f"Missing compiled partitions {phases}: {list(compiled)}")
    for phase in phases:
        ops=compiled[phase]["by_operator"]
        if not any("mm" in name for name in ops) or not any("attention" in name for name in ops):
            raise RuntimeError(f"Missing matrix or attention FLOPs in compiled {phase}: {ops}")
    return eager["total"]+(calls-1)*sum(compiled[p]["total"] for p in phases)


def cpu_test():
    import torch
    class MatrixProduct(torch.nn.Module):
        def forward(self,x,w):
            return x @ w
    x=torch.randn(4,6,requires_grad=True)
    w=torch.randn(6,11,requires_grad=True)
    table={}
    y=compile_counted(MatrixProduct(),table)(x,w)
    y.backward(torch.ones_like(y))
    one=2*4*6*11
    if (table["forward"]["total"],table["backward"]["total"])!=(one,2*one):
        raise ValueError(f"Compiled CPU forward/backward FLOP accounting failed: {table}")
    return table
