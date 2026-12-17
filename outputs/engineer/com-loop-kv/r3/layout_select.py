"""Optional row selection for the mixed KV path. CPU hook check, no GPU."""
from pathlib import Path
import sys,os,json,time,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'r2'))
import torch
from pilot import shorten,mean8,octants,select

def rows(batch_ids,n):
    b=batch_ids.shape[0]
    off=torch.arange(b,device=batch_ids.device,dtype=batch_ids.dtype)[:,None]*n
    return (batch_ids+off).flatten()

def take(x,index):
    return x.flatten(0,1).index_select(0,index).view(x.shape[0],-1,x.shape[-1])

def compact(z,ci,fi):
    return torch.cat((take(mean8(z),ci),take(z,fi)),1)

if __name__=='__main__':
    assert sys.argv[1:]==['--cpu-only'] and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(2)
    start=time.monotonic()
    torch.random.default_generator.manual_seed(17)
    doc=dict(gpu_bytes=0,device_uuid=None,other_compute_pids=None,synthetic=True,
        source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),torch=str(torch.__version__))
    for t in [4,8]:
        z=torch.randn(2,t**3,864,requires_grad=True)
        ids=octants(t,'cpu')
        for f in [.10,.15,.20]:
            c,i=select(z*.05,z,ids,f)
            ci,fi=rows(c,t**3//8),rows(i,t**3)
            stats={}
            for arg in ['gather','index_select']:
                keep={}
                def retain(a):
                    w=a.untyped_storage()
                    keep[w.data_ptr()]=(str(a.dtype),w.nbytes(),list(a.shape))
                    return a.detach()
                z.grad=None
                h=z+0
                with torch.autograd.graph.saved_tensors_hooks(retain,lambda x:x):
                    y=shorten(h,(c,i,None)) if arg=='gather' else compact(h,ci,fi)
                if arg=='gather':dy=torch.randn_like(y)
                y.backward(dy)
                if arg=='gather':ref,g=y.detach(),z.grad
                else:
                    assert torch.equal(ref,y) and torch.equal(g,z.grad)
                stats[arg]=dict(float_saved=sum(v for k,v,s in keep.values() if k=='torch.float32'),all_saved=sum(v for k,v,s in keep.values()))
            doc[f'{t}_{f}']=stats
    assert not torch.cuda.is_initialized()
    doc.update(status='passed',wall_s=time.monotonic()-start)
    Path(__file__).with_name('layout_cpu.json').write_text(json.dumps(doc,indent=2))
    print(doc)
