"""Verify actual Stage-I initial parameters and storage ownership on CPU."""
import os
from collections import defaultdict

from reaudit_runtime import CODE,bootstrap,utc
from stage1_v3_data import OUT,atomic,digest


def main():
    bootstrap()
    import torch
    from stage1_v3_model import DEEP,SHALLOW,build_v3,e1_models
    from stage1_v3_pair import OFFICIAL,tensor_bytes_sha256
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("The initialization and storage audit is CPU-only")
    torch.set_num_threads(2)
    fixed=(0,1,3,6,9,11,14,15)
    def fingerprint(module,outer=True):
        parameters=sorted((n,p) for n,p in module.named_parameters()
                          if outer or n.split(".",1)[0] not in ("norm1","norm2"))
        return tensor_bytes_sha256(parameters).hex()
    def same(a,b):
        if a.shape!=b.shape or a.dtype!=b.dtype or not torch.equal(a,b):
            raise ValueError("Native and assigned normalization parameters differ")
    with torch.inference_mode(False),torch.enable_grad(),torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        reference=e1_models.official()
        blocks=reference.eva.blocks
        expected={str(i):fingerprint(blocks[i],outer=False) for i in fixed}
        stem=fingerprint(reference.down_projection)
        decoder=fingerprint(reference.up_projection)
        result={"status":"complete","utc":utc(),"cuda_visible_devices":"",
                "official_checkpoint_sha256":digest(OFFICIAL),"retained_physical_block_indices":list(fixed),
                "native_attention_mlp_layerscale_sha256":expected,"down_projection_sha256":stem,
                "matched_seed17_decoder_sha256":decoder,"models":{},"model_source_sha256":digest(CODE/"stage1_v3_model.py")}
        for arm in (SHALLOW,DEEP):
            model=build_v3(arm)
            pointers=defaultdict(list)
            for n,p in model.named_parameters(remove_duplicate=False):
                pointers[p.untyped_storage().data_ptr()].append(n)
            aliases=[names for names in pointers.values() if len(names)>1]
            if aliases:
                raise ValueError(f"Distinct registration names share physical storage in {arm}: {aliases}")
            if arm==SHALLOW:
                actual=list(model.net.eva.blocks)
                projection=model.net.down_projection
                for old_index,new in zip(fixed,actual):
                    if fingerprint(blocks[old_index])!=fingerprint(new):
                        raise ValueError(f"Full native shallow block differs at index {old_index}")
            else:
                actual=[*model.prelude,*model.core,*model.coda]
                projection=model.down_projection
                for i in range(12):
                    for norm in ("norm1","norm2"):
                        for field in ("weight","bias"):
                            same(getattr(model.norms,norm+"_"+field)[i],getattr(getattr(blocks[i+2],norm),field))
                for i in range(3):
                    for block_index in (0,1):
                        for norm in ("norm1","norm2"):
                            for field in ("weight","bias"):
                                assigned=getattr(model.coda_norms,f"coda{block_index}_{norm}_{field}")[i]
                                same(assigned,getattr(getattr(blocks[block_index+14],norm),field))
                    same(model.coda_norms.final_weight[i],reference.eva.norm.weight)
                    same(model.coda_norms.final_bias[i],reference.eva.norm.bias)
            observed={str(i):fingerprint(b,outer=False) for i,b in zip(fixed,actual)}
            if observed!=expected or fingerprint(projection)!=stem or fingerprint(model.up_projection)!=decoder:
                raise ValueError(f"Physical initial weights differ from official tensors in {arm}")
            result["models"][arm]={"parameter_objects":len(pointers),"aliased_parameter_storages":aliases,
                "physical_blocks_bit_exact":True,"input_projection_bit_exact":True,"frozen_decoder_bit_exact":True,
                "norms_checked":"all retained native shallow block norms" if arm==SHALLOW
                                else "all 12 core logical norms and 3 independent native Coda/final norm rows"}
            del model,actual
    atomic(OUT/"initialization_audit.json",result)
    print("Both initial encoders, all normalization rows and storage ownership verified",flush=True)


if __name__=="__main__":
    main()
