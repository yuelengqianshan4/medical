"""Portable reader of the 24 pinned clean holdouts. Mirrors conversion/folddata.batch."""
import numpy as np
import torch
from common import X, sha

def batch(by, names, sz=192):
    out=np.empty((len(names),1,sz,sz,sz),np.float32)
    for row,c in zip(out,names):
        p=by[c]
        _,o,fl=p['crop']
        x=np.load(X/'replay'/c/'ct.npy',mmap_mode='r',allow_pickle=False)
        orig=np.asarray(o)+(160-sz)//2
        lo=np.maximum(0,orig)
        hi=np.minimum(x.shape,orig+sz)
        y=np.full((sz,)*3,p['padding'],dtype=np.float32)
        y[tuple(map(slice,lo-orig,hi-orig))]=x[tuple(map(slice,lo,hi))]
        row[0]=np.flip(y,axis=tuple(i for i,v in enumerate(fl) if v))
    assert np.isfinite(out).all() and np.abs(out).max()<=1.001
    return torch.from_numpy(out)
