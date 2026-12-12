"""Padded-coordinate KiTS Voronoi ownership and physical single-coverage protection."""
from dataclasses import dataclass
import itertools
import math
import numbers

import numpy as np


def integers(values):
    if not all(isinstance(v, numbers.Integral) and not isinstance(v, (np.bool_, bool)) for v in values):
        raise ValueError("Window geometry requires exact integer coordinates")
    return tuple(map(int, values))


def voronoi_axis_partition(starts, valid_lo, valid_hi, width=160):
    starts = integers(starts)
    lo, hi, width = integers((valid_lo, valid_hi, width))
    if (not starts or lo >= hi or width <= 0 or starts[0] > lo or starts[-1]+width < hi
            or any(not 0 < b-a <= width for a,b in zip(starts, starts[1:]))):
        raise ValueError("Invalid ordered window starts or uncovered valid axis")
    cuts = [lo, *(min(hi, max(lo, (a+b+width-1)//2 + 1)) for a,b in zip(starts, starts[1:])), hi]
    parts = tuple(zip(cuts[:-1],cuts[1:]))
    if any(b>a and not s <= a < b <= s+width for s,(a,b) in zip(starts,parts)):
        raise AssertionError("A nonempty ownership interval escapes its physical window")
    return parts


@dataclass
class Grid:
    coords: tuple
    axes: tuple
    valid: tuple
    boxes: tuple
    axis_coverage: tuple
    protected: np.ndarray
    width: int

    @classmethod
    def build(cls, coords, padded, revert, width=160):
        if len(revert)!=3 or len(padded)!=3:
            raise ValueError("Expected 3D padded geometry")
        padded = integers(padded)
        coords = tuple(integers(c) for c in coords)
        if not coords or any(len(c)!=3 for c in coords) or len(set(coords))!=len(coords):
            raise ValueError("Empty, invalid or duplicate physical window")
        axes = tuple(tuple(sorted({c[d] for c in coords})) for d in range(3))
        if math.prod(map(len,axes))!=len(coords):
            raise ValueError("Physical window grid is not Cartesian")
        resolved = tuple(s.indices(p) for s,p in zip(revert,padded))
        if any(step!=1 or lo>=hi for lo,hi,step in resolved):
            raise ValueError("Expected three nonempty stride-one revert intervals")
        valid = tuple((lo,hi) for lo,hi,_ in resolved)
        intervals, coverage, unique = [], [], []
        for starts,(lo,hi),size in zip(axes,valid,padded):
            if starts[0] < 0 or starts[-1]+width > size:
                raise ValueError("Physical window outside actual padded tensor")
            intervals.append(dict(zip(starts,voronoi_axis_partition(starts,lo,hi,width))))
            points = np.arange(lo,hi)
            physical = np.asarray([(s <= points) & (points < s+width) for s in starts])
            counts = physical.sum(0)
            if not np.all(counts > 0):
                raise AssertionError("Uncovered valid voxel axis")
            coverage.append(counts)
            unique.append(dict(zip(starts, (physical & (counts==1)).any(1))))
        boxes = tuple(tuple(intervals[d][s] for d,s in enumerate(c)) for c in coords)
        protected = np.asarray([all(unique[d][s] for d,s in enumerate(c)) for c in coords], dtype=bool)
        return cls(coords,axes,valid,boxes,tuple(coverage),protected,width)

    def keep(self, p_non_bg, tau):
        p = np.asarray(p_non_bg)
        if p.shape != self.protected.shape:
            raise ValueError("Gate scores must align with the original physical window order")
        return (p >= tau) | self.protected

    def audit_geometry(self):
        counts, contains = [], []
        for d,((lo,hi),starts) in enumerate(zip(self.valid,self.axes)):
            xx = np.arange(lo,hi)
            intervals = voronoi_axis_partition(starts,lo,hi,self.width)
            mask = np.stack([(a <= xx)&(xx < b) for a,b in intervals])
            physical = np.stack([(s <= xx)&(xx < s+self.width) for s in starts])
            nearest = np.abs(2*xx[None,:]-(2*np.asarray(starts)[:,None]+self.width-1)).argmin(0)
            if not mask[nearest,np.arange(len(xx))].all():
                raise AssertionError("Midpoint assignment differs from independent nearest-center oracle")
            counts.append(mask.sum(0))
            contains.append(np.any(mask & ~physical,axis=0))
        n = math.prod(map(len,counts))
        covered = math.prod(int((c>0).sum()) for c in counts)
        exact_one = math.prod(int((c==1).sum()) for c in counts)
        safe = math.prod(int((~v).sum()) for v in contains)
        sentinel = set(itertools.product(*[(lo,(lo+hi-1)//2,hi-1) for lo,hi in self.valid]))
        for c,protected in zip(self.coords,self.protected):
            if protected:
                point = tuple(next(x for x in range(max(lo,s),min(hi,s+self.width)) if axis[x-lo]==1)
                              for s,(lo,hi),axis in zip(c,self.valid,self.axis_coverage))
                sentinel.add(point)
        failures = 0
        for point in sentinel:
            owners = [i for i,box in enumerate(self.boxes) if all(a <= x < b for x,(a,b) in zip(point,box))]
            physical = np.asarray([all(s <= x < s+self.width for x,s in zip(point,c)) for c in self.coords])
            if len(owners)!=1 or not physical[owners[0]]:
                failures += 1
                continue
            oracle_fg = np.zeros(len(self.coords))
            oracle_fg[owners[0]] = 1.
            if not (physical & self.keep(oracle_fg,.5)).any():
                failures += 1
            if physical.sum()==1 and not (physical & self.keep(np.zeros_like(oracle_fg),.5)).any():
                failures += 1
        return dict(valid_voxels=n, zero_owner=n-covered, multi_owner=covered-exact_one,
                    out_of_window_owner=n-safe, oracle_voxels=len(sentinel), uncovered_voxels=failures,
                    max_physical_multiplicity=math.prod(int(c.max()) for c in self.axis_coverage),
                    protected_windows=int(self.protected.sum()), windows=len(self.coords))


def _box_sums(seg, predicate, groups):
    summed=np.zeros(tuple(s+1 for s in seg.shape),dtype=np.int32)
    sub=summed[1:,1:,1:]
    predicate(seg,out=sub,casting="unsafe")
    for axis in range(3):
        np.cumsum(sub,axis=axis,dtype=np.int32,out=sub)
    out=[]
    for boxes in groups:
        result=[]
        for (a,A),(b,B),(c,C) in boxes:
            vals=[int(summed[z,y,x]) for z,y,x in ((A,B,C),(a,B,C),(A,b,C),(A,B,c),(a,b,C),(a,B,c),(A,b,c),(a,b,c))]
            result.append(vals[0]-vals[1]-vals[2]-vals[3]+vals[4]+vals[5]+vals[6]-vals[7])
        out.append(np.asarray(result,dtype=np.int64))
    return out


def window_targets(seg, grid):
    """All GT counts follow actual padded windows and the supplied original order."""
    from functools import partial
    seg=np.asarray(seg)
    def boxes(start,end):
        return [tuple((s+start,s+end) for s in c) for c in grid.coords]
    full=boxes(0,grid.width)
    fg,vor_fg,central_fg=_box_sums(seg,partial(np.less,0),[full,grid.boxes,boxes(32,128)])
    mass,vor_mass,central_mass=_box_sums(seg,partial(np.less_equal,2),[full,grid.boxes,boxes(24,136)])
    return dict(whole_fg=fg,whole_mass=mass,voronoi_fg=vor_fg,voronoi_mass=vor_mass,
                core_fg=(central_fg>0)|(fg>=512),core_mass=(central_mass>0)|(mass>=64))
