"""Route B: anonymous orthographic surface Gaussians -> provisional box proxies."""
import numpy as np
from scipy import ndimage as ndi


def reconstruct(rgb, z, pitch, seed=13):
    # z is elevation, not range. Pixel identity is recovered by projection only.
    h, w = z.shape
    v, u = np.where(np.isfinite(z))
    xyz = np.column_stack(((u+.5-w/2)*pitch, (h/2-v-.5)*pitch, z[v,u]))
    samples = np.column_stack((xyz, rgb[v,u], np.full(len(v), .8*pitch)))
    return np.random.default_rng(seed).permutation(samples)


def project(g, shape, pitch):
    h,w = shape
    return (np.rint(h/2-.5-g[:,1]/pitch).astype(int),
            np.rint(w/2-.5+g[:,0]/pitch).astype(int))


def regions(binary, minimum=12):
    labels,n = ndi.label(binary, np.ones((3,3)))
    for i,area in enumerate(np.bincount(labels.ravel())[1:],1):
        if area >= minimum:
            yield labels == i


def infer(g, shape, pitch, current=None, robust=True):
    v,u = project(g,shape,pitch)
    start = np.full(shape,np.nan)
    start[v,u] = g[:,2]
    bins,count = np.unique(np.rint(g[:,2]/.01),return_counts=True)
    mode = bins[count.argmax()]*.01
    floor = np.median(g[np.abs(g[:,2]-mode)<.012,2])
    above = start > floor+.015
    changed = np.zeros(shape,bool)
    if current is not None:
        # Fixed overhead view, one lift only. Missing data supplies no evidence.
        changed = np.abs(current-start) > .015
    parts = []
    for component in regions(above):
        moved = component & changed
        if moved.sum() < 12:
            parts.append((component,False))
            continue
        # Propagate evidence only into holes without a current measurement.
        missing = component & ~np.isfinite(current)
        nearest = ndi.distance_transform_edt(~(component & ~missing),
                                              return_distances=False,return_indices=True)
        moved |= missing & moved[tuple(nearest)]
        for mask,flag in [(moved,True),(component & ~moved,False)]:
            parts.extend((r,flag) for r in regions(mask))
    owner = np.full(len(g),-1)
    boxes,active = [],[]
    for i,(r,flag) in enumerate(parts):
        here = r[v,u]
        owner[here] = i
        p = g[here,:3]
        lo = p[:,:2].min(0)-pitch/2
        hi = p[:,:2].max(0)+pitch/2
        height = np.percentile(p[:,2],95)-floor
        if robust:
            # Rectangular footprint: vote across populated scanlines, so a
            # single misassigned pixel cannot extrude an entire collision face.
            for axis,grid in enumerate((r,r.T)):
                lines = grid[grid.any(axis=1)]
                low = np.median(lines.argmax(axis=1))-grid.shape[1]/2
                high = grid.shape[1]/2-np.median(lines[:,::-1].argmax(axis=1))
                if axis:
                    low,high = -high,-low
                lo[axis],hi[axis] = low*pitch,high*pitch
            height = np.median(p[:,2])-floor
        boxes.append([*((lo+hi)/2),floor+height/2,*((hi-lo)/2),height/2])
        active.append(flag)
    return floor,np.asarray(boxes).reshape(-1,6),owner,np.asarray(active,bool)


def render(g, shape, pitch):
    # Normalized tangent Gaussian splats, same kernel for every surface.
    v,u = project(g,shape,pitch)
    image = np.zeros((*shape,4))
    image[v,u,:3] = g[:,3:6]
    image[v,u,3] = 1
    blurred = ndi.gaussian_filter(image,(g[0,6]/pitch,)*2+(0,))
    return blurred[:,:,:3]/np.maximum(blurred[:,:,3:],1e-8)
