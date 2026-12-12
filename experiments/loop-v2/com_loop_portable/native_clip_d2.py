"""Original CLIP ViT-B/16 checkpoint. No model download or third-party code execution."""
import gzip
import hashlib
import os
import pickle
import re
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

D = Path(os.environ['D'])
CLIP_SHA = '53b401837e5baa82115d3b6db60c6fff43cfd1a6412e48ed0193d54a69d2f993'
BPE_SHA = '924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a'
CIFAR_MD5 = 'eb9058c3a382ffc7106e4002c42a8d85'


def digest(p,alg='sha256'):
    with p.open('rb') as f:
        return hashlib.file_digest(f,alg).hexdigest()


def tokenize(prompts):
    # All inputs are lowercase English ASCII words and periods. The printable bytes
    # map to themselves under CLIP byte-to-unicode, in this exact vocabulary order.
    assert digest(D/'bpe.gz') == BPE_SHA
    merges = gzip.decompress((D/'bpe.gz').read_bytes()).decode().splitlines()[1:48895]
    pairs = [tuple(line.split()) for line in merges]
    assert len(pairs)==48894
    ranks = {p:i for i,p in enumerate(pairs)}
    raw = list(range(33,127))+list(range(161,173))+list(range(174,256))
    alphabet = list(map(chr,raw))+[chr(256+i) for i in range(256-len(raw))]
    vocab = alphabet + [w+'</w>' for w in alphabet] + [''.join(p) for p in pairs]
    codes = {w:i for i,w in enumerate(vocab)}
    def bpe(word):
        letters = list(word[:-1])+[word[-1]+'</w>']
        while len(letters)>1:
            pair = min(zip(letters,letters[1:]),key=lambda p:ranks.get(p,10**9))
            if pair not in ranks:
                break
            new = []
            i=0
            while i<len(letters):
                if tuple(letters[i:i+2])==pair:
                    new.append(''.join(pair))
                    i+=2
                else:
                    new.append(letters[i])
                    i+=1
            letters = new
        return [codes[x] for x in letters]
    result = torch.zeros((len(prompts),77),dtype=torch.long)
    for i,p in enumerate(prompts):
        assert re.fullmatch('[a-z ]+[.]',p)
        seq = [49406]+[j for w in re.findall('[a-z]+|[.]',p) for j in bpe(w)]+[49407]
        assert seq[1:5]==[320,1125,539,320] and seq[-2]==269
        result[i,:len(seq)] = torch.tensor(seq)
    return result


def linear(s,key):
    w = s[key+'.weight']
    layer = nn.Linear(w.size(1),w.size(0))
    layer.load_state_dict({k:s[key+'.'+k] for k in ('weight','bias')})
    return layer


def norm(s,key):
    layer = nn.LayerNorm(s[key+'.weight'].numel())
    layer.load_state_dict({k:s[key+'.'+k] for k in ('weight','bias')})
    return layer


def gelu(x):
    return x*torch.sigmoid(1.702*x)


def encode_text(s,tok):
    # Native causal attention, QuickGELU, last-layer EOT projection.
    x = F.embedding(tok,s['token_embedding.weight'])+s['positional_embedding']
    mask = torch.full((77,77),float('-inf')).triu_(1)
    for j in range(12):
        root = f'transformer.resblocks.{j}.'
        attn = nn.MultiheadAttention(512,8,batch_first=True).eval()
        attn.load_state_dict({k:s[root+'attn.'+k] for k in attn.state_dict()})
        u = norm(s,root+'ln_1')(x)
        x = x+attn(u,u,u,attn_mask=mask,need_weights=False)[0]
        x = x+linear(s,root+'mlp.c_proj')(gelu(linear(s,root+'mlp.c_fc')(norm(s,root+'ln_2')(x))))
    pooled = norm(s,'ln_final')(x)[torch.arange(len(tok)),tok.argmax(-1)] @ s['text_projection']
    return F.normalize(pooled,dim=-1)


class Block(nn.Module):
    def __init__(self,s,j):
        super().__init__()
        r = f'visual.transformer.resblocks.{j}.'
        self.l1,self.l2 = norm(s,r+'ln_1'),norm(s,r+'ln_2')
        self.attn = nn.Module()
        for i,k in enumerate(['q','k','v']):
            part = {'m.'+p:s[r+'attn.in_proj_'+p].chunk(3,0)[i] for p in ('weight','bias')}
            setattr(self.attn,k,linear(part,'m'))
        self.attn.proj = linear(s,r+'attn.out_proj')
        self.mlp = nn.Module()
        self.mlp.fc1 = linear(s,r+'mlp.c_fc')
        self.mlp.fc2 = linear(s,r+'mlp.c_proj')

    def forward(self,x):
        z = self.l1(x)
        a = self.attn
        q,k,v = [op(z).reshape(*z.shape[:2],12,64).transpose(1,2) for op in (a.q,a.k,a.v)]
        z = F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape_as(z)
        x = x+a.proj(z)
        return x+self.mlp.fc2(gelu(self.mlp.fc1(self.l2(x))))


class Vision(nn.Module):
    width,dim,batch,nrepair = 5,768,16,64
    paths = ('attn.q','attn.k','attn.v','attn.proj','mlp.fc1','mlp.fc2')
    slots = (0,0,0,1,2,3)

    def __init__(self,s):
        super().__init__()
        self.conv = nn.Conv2d(3,768,16,16,bias=False)
        self.conv.weight.copy_(s['visual.conv1.weight'])
        self.cls = nn.Parameter(s['visual.class_embedding'])
        self.pos = nn.Parameter(s['visual.positional_embedding'])
        self.proj = nn.Parameter(s['visual.proj'])
        self.pre,self.post = norm(s,'visual.ln_pre'),norm(s,'visual.ln_post')
        self.blocks = nn.ModuleList(Block(s,j) for j in range(12))

    def block(self,j):
        return self.blocks[j+1]

    def prefix(self,x):
        z = self.conv(x).flatten(2).transpose(1,2)
        z = self.pre(torch.cat([self.cls.expand(len(x),1,-1),z],1)+self.pos)
        return self.blocks[0](z),None

    def loop(self,x,rope,k):
        for j in range(self.width):
            x = self.block(j+k*self.width)(x)
        return x

    def finish(self,x,rope):
        z = self.blocks[11](x)
        return F.normalize(self.post(z),dim=-1), F.normalize(self.post(z[:,0])@self.proj,dim=-1)


def prepare2():
    cp = Path(os.environ['CLIP'])
    archive = D/'cifar100.tgz'
    assert digest(cp)==CLIP_SHA and digest(archive,'md5')==CIFAR_MD5
    s = torch.load(cp,weights_only=True,map_location='cpu')
    s = {k:v.float() for k,v in s.items()}
    with tarfile.open(archive,'r:gz') as tar:
        def read(k):
            return pickle.load(tar.extractfile('cifar-100-python/'+k),encoding='latin1')
        train,test = read('train'),read('test')
        names = [v.replace('_',' ') for v in read('meta')['fine_label_names']]
    prompts = ['a photo of a '+n+'.' for n in names]
    tokens = tokenize(prompts)
    text = encode_text(s,tokens)
    assert len(text)==100 and len(torch.unique(tokens,dim=0))==100
    labels = np.array(test['fine_labels'])
    ids = sorted(i for c in range(100) for i in np.flatnonzero(labels==c)[:3].tolist())
    y = torch.tensor(labels[ids])
    assert torch.all(y.bincount()==3)
    def prep(rows):
        mean = torch.tensor([.48145466,.4578275,.40821073])
        std = torch.tensor([.26862954,.26130258,.27577711])
        a = rows.reshape(-1,3,32,32).transpose(0,2,3,1)
        imgs = np.stack([np.asarray(Image.fromarray(x).resize((224,224),Image.Resampling.BICUBIC)) for x in a])
        return ((torch.from_numpy(imgs).float()/255-mean)/std).permute(0,3,1,2).contiguous()
    visual = Vision(s).eval()
    vis_n = sum(p.numel() for p in visual.parameters())
    assert vis_n == sum(v.numel() for k,v in s.items() if k.startswith('visual.'))
    text_n = sum(v.numel() for k,v in s.items() if not k.startswith('visual.'))
    def endpoint(z,ref):
        sim,base = z@text.T,ref@text.T
        top = sim.topk(5,1).indices
        hits = top.eq(y[:,None])
        retrieved = sim.T.topk(5,1).indices
        found = y[retrieved].eq(torch.arange(100)[:,None])
        def pos(a):
            return a[torch.arange(len(y)),y].mean().item()
        return dict(zero_shot_top1_pct=100*int(hits[:,0].sum())/len(y),
                    zero_shot_top5_pct=100*int(hits.any(1).sum())/len(y),
                    text_to_image_R1_pct=int(found[:,0].sum()),text_to_image_R5_pct=int(found.any(1).sum()),
                    paired_image_text_cos=pos(sim),paired_cos_retention_pct=100*pos(sim)/pos(base),
                    cosine_profile_cos=float(F.cosine_similarity(sim,base,dim=-1).mean()),
                    image_to_text_top5=top.tolist(),text_to_image_top5=retrieved.tolist())
    info = dict(model='OpenAI CLIP ViT-B/16 1+5x2+1 incl visual projection',
                dataset='CIFAR-100 fine labels',source='https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz',
                selection='first 128 train in file order without labels, first 64 for REPAIR, first 3 official test images per class',
                test_indices=ids,test_class_ids=y.tolist(),prompts=prompts,
                retrieval='100 single class prompts against 300 images, hit if any correct class in top k',
                image_text_retention='mean true-pair cosine divided by teacher mean, no logit scale',
                clip_sha256=CLIP_SHA,bpe_sha256=BPE_SHA,cifar_md5=CIFAR_MD5,text_and_logit_scale_parameters=text_n,
                text_embedding_sha256=hashlib.sha256(text.numpy().tobytes()).hexdigest(),
                token_ids_sha256=hashlib.sha256(tokens.numpy().tobytes()).hexdigest(),
                native_clip_code_sha256=digest(Path(__file__)))
    return visual,prep(train['data'][:128]),prep(test['data'][ids]),endpoint,info
