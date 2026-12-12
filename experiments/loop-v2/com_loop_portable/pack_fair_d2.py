"""Independent native CLIP check and auditable D2-v2 JSON assembly."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

from native_clip_d2 import CLIP_SHA, Vision, digest, tokenize, encode_text
from fair_d2 import D, NAMES, RANKS, save_json

HERE = Path(__file__).resolve().parent
OUT = 'STAGE_D_SECOND_BACKBONE_FAIR_V2.json'


def packed_reference(s,x,prefix):
    """Run native packed QKV with explicit attention softmax, independent of split modules."""
    for j in range(12):
        key = prefix + f'transformer.resblocks.{j}.'
        def norm(t,name):
            return F.layer_norm(t,(t.size(-1),),s[key+name+'.weight'],s[key+name+'.bias'])
        def dense(t,name):
            return F.linear(t,s[key+name+'.weight'],s[key+name+'.bias'])
        a = norm(x,'ln_1')
        b,n,d = a.shape
        q,k,v = F.linear(a,s[key+'attn.in_proj_weight'],s[key+'attn.in_proj_bias']).view(
            b,n,3,d//64,64).permute(2,0,3,1,4)
        logits = q @ k.transpose(-1,-2) / 8
        if not prefix:
            logits += torch.full((n,n),float('-inf')).triu(1)
        attn = (logits.softmax(-1)@v).transpose(1,2).reshape(b,n,d)
        x = x+dense(attn,'attn.out_proj')
        y = dense(norm(x,'ln_2'),'mlp.c_fc')
        x = x+dense(y*torch.sigmoid(1.702*y),'mlp.c_proj')
    return x


@torch.no_grad()
def check():
    p = Path(os.environ['CLIP'])
    assert digest(p)==CLIP_SHA
    s = {k:v.float() for k,v in torch.load(p,weights_only=True,map_location='cpu').items()}
    t = tokenize(['a photo of a cat.','a photo of a maple tree.','a photo of a whale.'])
    assert t[0,:8].tolist()==[49406,320,1125,539,320,2368,269,49407]
    text = packed_reference(s,s['token_embedding.weight'][t]+s['positional_embedding'],'')
    text = F.layer_norm(text,(512,),s['ln_final.weight'],s['ln_final.bias'])
    text = F.normalize(text[torch.arange(len(t)),t.argmax(1)]@s['text_projection'],dim=-1)
    torch.manual_seed(17)
    images = torch.randn(3,3,224,224)
    x = F.conv2d(images,s['visual.conv1.weight'],stride=16).flatten(2).transpose(1,2)
    x = torch.cat([s['visual.class_embedding'].expand(3,1,-1),x],1)+s['visual.positional_embedding']
    x = F.layer_norm(x,(768,),s['visual.ln_pre.weight'],s['visual.ln_pre.bias'])
    x = packed_reference(s,x,'visual.')
    x = F.layer_norm(x[:,0],(768,),s['visual.ln_post.weight'],s['visual.ln_post.bias'])
    image = F.normalize(x@s['visual.proj'],dim=-1)
    model = Vision(s).eval()
    z,_ = model.prefix(images)
    z = model.loop(model.loop(z,None,0),None,1)
    checks = dict(text_max_abs=float((text-encode_text(s,t)).abs().max()),
                  image_max_abs=float((image-model.finish(z,None)[1]).abs().max()))
    assert max(checks.values())<1e-4,checks
    print(checks)
    save_json(D/'native_check.json',checks)


def source(path):
    return next(ast.dump(n) for n in ast.parse(path.read_text()).body
                if isinstance(n,ast.FunctionDef) and n.name=='parallel_factors')


def pack():
    fold = HERE.parent/'com_loop/fold.py'
    assert source(HERE/'fair_d2.py')==source(fold)
    a,b = [json.loads((D/(key+'.json')).read_text()) for key in ('3d','2d')]
    assert b['native_clip_code_sha256']==digest(HERE/'native_clip_d2.py')
    checks = json.loads((D/'native_check.json').read_text())
    assert max(checks.values())<1.e-4
    for key,row in [('3d',a),('2d',b)]:
        assert row['status']=='complete' and list(row['variants'])==NAMES
        assert row['code_sha256']==digest(HERE/'fair_d2.py')
        text_n = row.get('text_and_logit_scale_parameters',0)
        head_n = row.get('vlm_head_parameters',0)
        def audit(m):
            n = m['unique_physical_parameters']
            m['visual_encoder_excluding_3d_vlm_head']=n-head_n
            if text_n:
                m['full_clip_unique_parameters']=n+text_n
                y = np.array(row['test_class_ids'])
                i2t,t2i = map(np.array,[m['image_to_text_top5'],m['text_to_image_top5']])
                assert i2t.shape==(300,5) and t2i.shape==(100,5)
                for k in (1,5):
                    acc = (i2t[:,:k]==y[:,None]).any(1).mean()*100
                    ret = (y[t2i[:,:k]]==np.arange(100)[:,None]).any(1).mean()*100
                    assert abs(acc-m[f'zero_shot_top{k}_pct'])<1e-8
                    assert abs(ret-m[f'text_to_image_R{k}_pct'])<1e-8
        audit(row['teacher'])
        for i,name in enumerate(NAMES):
            v = row['variants'][name]
            assert tuple(v['ranks'])==RANKS[key][i]
            c = v['unique_C_matrices']
            assert v['unique_A_matrices']+v['unique_B_matrices']==[0,3,4,4][i]*c
            for state in ('pre_repair','post_repair'):
                audit(v[state])
                counts = [row['variants'][n][state]['unique_physical_parameters'] for n in NAMES[1:]]
                assert len(set(counts))==1
    report = dict(status='complete',git_revision=subprocess.check_output(
        ['git','-C',str(HERE),'rev-parse','HEAD'],text=True).strip(),
        device='CPU only, FP32 forward and uncentered moments, FP64 parallel sum and eigensolve',
        torch_version=torch.__version__,training_steps=0,seed=17,
        clip_packed_reference_check=checks,parallel_factors_ast_matches_fold=True,
        input_moment_ridge='0.001 * mean diagonal per H',parallel_sum_added_ridge=0,
        spectrum='mean over slots of top k eigenvalue sum / all eigenvalue sum of whitened difference Gram',
        physical='Unique FP32 visual weights including projection, per-visit biases and normalization, plus 3D VLM head. Post adds two channel affines (4*d). Text and scale counted separately and in full_clip_unique_parameters.',
        execution='One C per slot and matrix. Each call uses Cx + B_k(A_k x) + bias_k. Shared factor stores one B for tall/square or one A for wide. Calls include calibration. No merged parameters. Teacher and alternate candidates excluded from per-model counts.',
        repair='Fit scale and offset after each loop on train features only, with the first correction applied before fitting the second.',
        backbones={'3D_COLIPRI_CRM_PrimusV1M':a,'vit_base_patch16_clip_224.openai':b})
    save_json(D.parent/OUT,report)
    print(OUT,digest(D.parent/OUT))


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    if sys.argv[1]=='check':
        check()
    else:
        pack()
