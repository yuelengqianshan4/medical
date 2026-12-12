"""Independent, lossless physical retained-window coverage on model and actual native grids."""
import hashlib
import itertools

import numpy as np
from scipy import ndimage


def array_sha(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest()


def rectilinear_mask(bounds,domain,ids,points):
    """Compact exact dense mask on integer voxel cells; no Gaussian canvas proxy."""
    cuts=[np.asarray(sorted({lo,hi,*(v for box in bounds for v in box[d] if lo < v < hi)}))
          for d,(lo,hi) in enumerate(domain)]
    shape=tuple(len(a)-1 for a in cuts)
    occupancy=np.zeros(shape,dtype=bool)
    lookups=[{int(x):i for i,x in enumerate(c)} for c in cuts]
    for keep,box in zip(ids,bounds):
        if not keep or any(a>=b for a,b in box): continue
        occupancy[tuple(slice(m[a],m[b]) for m,(a,b) in zip(lookups,box))]=True
    volume=np.einsum("i,j,k->ijk",*(np.diff(c) for c in cuts))
    if len(points):
        ix=tuple(np.searchsorted(c,p,side="right")-1 for c,p in zip(cuts,points.T))
        if any(np.any((i<0)|(i>=s)) for i,s in zip(ix,shape)): raise ValueError("GT outside audited physical domain")
        tumor_cover=occupancy[ix]
    else: tumor_cover=np.asarray([],bool)
    return dict(domain=domain,cuts=[c.tolist() for c in cuts],shape=shape,
                order="C",bitorder="little",packed_hex=np.packbits(occupancy,bitorder="little").tobytes().hex(),
                valid_voxels=int(volume.sum()),kept_covered_voxels=int(volume[occupancy].sum())),tumor_cover


def tumor_points(mask):
    from pilot_runner import _bounds
    box=_bounds(mask)
    if box is None:return np.empty((0,3),np.int32),np.empty(0,np.int32)
    sub=mask[box]; local=np.stack(np.nonzero(sub),axis=1)
    lab,_=ndimage.label(sub,structure=np.ones((3,3,3),dtype=bool))
    return (local+np.asarray([s.start for s in box])).astype(np.int32),lab[tuple(local.T)]


class Safety:
    def __init__(self,grid,seg,props,geometry,case,gauss):
        import torch
        import pilot_runner as pilot
        self.grid,self.gauss=grid,np.asarray(gauss,dtype=np.float32)
        self.cached={}
        self.pre,self.pcc=tumor_points(seg==2)
        self.pre_domain=grid.valid
        self.pre_boxes=[tuple((max(lo,s),min(hi,s+grid.width)) for s,(lo,hi) in zip(c,grid.valid)) for c in grid.coords]
        ref,_,affine=pilot._native_label(pilot.DROOT/"kits23/dataset"/case/"segmentation.nii.gz")
        reported=props.get("nibabel_stuff",{}).get("reoriented_affine")
        if reported is not None and not np.allclose(reported,affine,atol=1e-4,rtol=0):
            raise ValueError("Native label affine and prediction restoration affine differ")
        self.native,self.ncc=tumor_points(ref==2)
        self.native_shape=tuple(ref.shape)
        self.native_domain=tuple((0,int(n)) for n in ref.shape)
        del ref
        g=pilot.native_restore_geometry(*geometry[:3],props)
        backward=tuple(g["transpose_backward"]); before=tuple(g["shape_before_crop"]); bbox=g["bbox"]
        if tuple(before[i] for i in backward)!=self.native_shape: raise ValueError("Native mask orientation mismatch")
        orig=self.native[:,np.argsort(backward)]
        local=orig-np.asarray(bbox)[:,0]
        target=g["target_shape"]; self.inside=np.all((local>=0)&(local<np.asarray(target)),axis=1)
        target_points=local[self.inside]
        pairs=[]; self.n_boxes=[]
        for d,((lo,hi),to) in enumerate(zip(grid.valid,target)):
            axes=pilot._native_coordinates(hi-lo,to,d==g["separate_axis"],torch.device("cpu"))
            pairs.append([(idx.numpy()+lo,np.ones(to) if w is None else w.numpy()) for idx,w in axes])
        for pbox in self.pre_boxes:
            new=[]
            for d,(a,b) in enumerate(pbox):
                selected=np.logical_or.reduce([(indices>=a)&(indices<b)&(weights>0) for indices,weights in pairs[d]])
                on=np.flatnonzero(selected)
                if not on.size: new.append((0,0)); continue
                if on[-1]-on[0]+1!=len(on): raise AssertionError("Restored footprint is not rectangular")
                new.append((int(on[0]+bbox[d][0]),int(on[-1]+1+bbox[d][0])))
            self.n_boxes.append(tuple(new[d] for d in backward))
        self.sampling=[]
        for combination in itertools.product(*pairs):
            xyz=np.stack([indices[target_points[:,d]] for d,(indices,_) in enumerate(combination)],axis=1)
            weight=np.prod([weights[target_points[:,d]] for d,(_,weights) in enumerate(combination)],axis=0)
            self.sampling.append((xyz,weight))
        used=[self.pre]+[points for points,_ in self.sampling]
        nonempty=[x for x in used if len(x)]
        self.roi_lo=np.min([x.min(0) for x in nonempty],axis=0) if nonempty else np.zeros(3,dtype=int)
        self.roi_hi=1+np.max([x.max(0) for x in nonempty],axis=0) if nonempty else np.ones(3,dtype=int)
        self.intersections=[]; self.valid_gaussian=[]
        sums={}
        for c,box in zip(grid.coords,self.pre_boxes):
            chunks=tuple((max(a,s),min(b,e)) for (a,b),s,e in zip(box,self.roi_lo,self.roi_hi))
            if all(b>a for a,b in chunks):
                dst=tuple(slice(a-s,b-s) for (a,b),s in zip(chunks,self.roi_lo))
                src=tuple(slice(a-s,b-s) for (a,b),s in zip(chunks,c))
                self.intersections.append((dst,src))
            else: self.intersections.append(None)
            shape=tuple((a-s,b-s) for (a,b),s in zip(box,c))
            if shape not in sums:sums[shape]=float(self.gauss[tuple(slice(a,b) for a,b in shape)].sum(dtype=np.float64))
            self.valid_gaussian.append(sums[shape])
        self.valid_gaussian=np.asarray(self.valid_gaussian)
        self.den=self.energies(np.ones(len(grid.coords),bool))
        self.gaussian_sha256=array_sha(self.gauss)

    def energies(self,keep):
        field=np.zeros(tuple(self.roi_hi-self.roi_lo),dtype=np.float32)
        for retain,overlap in zip(keep,self.intersections):
            if retain and overlap is not None:
                dst,src=overlap;field[dst]+=self.gauss[src]
        def sample(coords):return field[tuple((coords-self.roi_lo).T)]
        native=np.zeros(len(self.native),dtype=np.float64); visible=np.zeros(int(self.inside.sum()))
        for coords,weights in self.sampling:visible+=sample(coords)*weights
        native[self.inside]=visible
        return sample(self.pre),native

    def scan(self,ids):
        keep=np.asarray(ids)!=0; key=keep.tobytes()
        if key in self.cached:return self.cached[key]
        if np.any(~keep & self.grid.protected): raise AssertionError("A physically single-covered valid window was skipped")
        pmap,pcovered=rectilinear_mask(self.pre_boxes,self.pre_domain,keep,self.pre)
        nmap,ncovered=rectilinear_mask(self.n_boxes,self.native_domain,keep,self.native)
        kept=self.energies(keep) if not keep.all() else self.den
        result={}
        for name,mask,covered,energy,full,cc in zip(("preprocessed","native"),(pmap,nmap),(pcovered,ncovered),
                                                   kept,self.den,(self.pcc,self.ncc)):
            if not np.array_equal(covered,energy>0):
                raise RuntimeError(f"Independent rectilinear support and positive Gaussian mass disagree on {name} tumor voxels")
            num=np.bincount(cc,weights=energy)[1:];den=np.bincount(cc,weights=full)[1:]
            ratios=np.divide(num,den,out=np.zeros_like(num),where=den>0)
            if ratios.size:
                i=int(np.argmin(ratios))
                worst=dict(cc=i+1,voxels=int(np.sum(cc==i+1)),retained=float(num[i]),full=float(den[i]),ratio=float(ratios[i]))
            else:worst=None
            result[name]=dict(gt_tumor_voxels=len(covered),gt_tumor_voxels_uncovered=int((~covered).sum()),
                              gt_tumor_gaussian_retained=float(np.sum(energy,dtype=np.float64)),
                              gt_tumor_gaussian_full=float(np.sum(full,dtype=np.float64)),worst_tumor_cc=worst,
                              valid_voxels=mask["valid_voxels"],kept_covered_voxels=mask["kept_covered_voxels"])
        result.update(physical_kept_gaussian=float(self.valid_gaussian[keep].sum()),physical_all_gaussian=float(self.valid_gaussian.sum()),
                      gaussian_kernel_sha256=self.gaussian_sha256,protected_window_count=int(self.grid.protected.sum()))
        self.cached[key]=(result,{"preprocessed":pmap,"native":nmap})
        return self.cached[key]
