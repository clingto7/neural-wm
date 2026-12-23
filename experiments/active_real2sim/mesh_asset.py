"""Register a generated GLB to static calibrated views. No shape labels."""
from geometry import MeshAsset
import hashlib
import json
from pathlib import Path
import numpy as np
from rgbd_solid import points


def partition(mask, limit=5):
    """Split at the axis cut removing the most empty footprint, up to limit."""
    def trim(x,y,w,h):
        j,i = np.nonzero(mask[y:y+h,x:x+w])
        if not len(i):
            return None
        return (x+i.min(),y+j.min(),np.ptp(i)+1,np.ptp(j)+1)
    def area(b):
        return b[2]*b[3]
    if not mask.any():
        raise ValueError("empty footprint")
    parts = [trim(0,0,*mask.shape[::-1])]
    while len(parts)<limit:
        best = .015*mask.sum()
        split = None
        bridge = None
        contrast = .1*mask.sum()
        for idx,(x,y,w,h) in enumerate(parts):
            patch = mask[y:y+h,x:x+w]
            for axis,n in enumerate((w,h)):
                for k in range(3,n-2):
                    a,b = ((trim(x,y,k,h),trim(x+k,y,w-k,h)) if axis==0 else
                           (trim(x,y,w,k),trim(x,y+k,w,h-k)))
                    if a is None or b is None or min(*a[2:],*b[2:])<3:
                        continue
                    gain = w*h-area(a)-area(b)
                    # A U-shaped recess needs one neutral cut before it can shrink.
                    edge = np.abs(np.diff(np.take(patch,[k-1,k],axis=1-axis).astype(float),
                                          axis=1-axis)).sum()*min(k,n-k)
                    if gain==0 and edge>contrast and len(parts)+2<=limit:
                        contrast,bridge = edge,(idx,a,b)
                    if gain>best:
                        best,split = gain,(idx,a,b)
        split = split or bridge
        if split is None:
            break
        idx,a,b = split
        parts[idx:idx+1] = [a,b]
    return np.asarray(parts)


def footprint(v, faces, n=160):
    import cv2
    mask = np.zeros((n,n),np.uint8)
    xy = np.rint((v[:,:2]-v[:,:2].min(0))/np.ptp(v[:,:2],axis=0)*(n-1)).astype(np.int32)
    for tri in xy[faces]:
        cv2.fillConvexPoly(mask,tri,1)
    return mask


def register(mesh,clouds,*,all_axes=False):
    import cv2
    n = 160
    h = np.median([np.quantile(c[:,2],.80) for c in clouds])
    tops = [c[abs(c[:,2]-h)<.0006,:2] for c in clouds]
    if h<.005 or min(map(len,tops))<100:
        raise ValueError("no horizontal support face")
    xy = np.concatenate(tops)
    lo,hi = np.quantile(xy,[.001,.999],axis=0)
    observed = np.zeros((n,n),np.uint8)
    x,y = np.rint((xy-lo)/(hi-lo)*(n-1)).astype(int).clip(0,n-1).T
    observed[y,x] = 1
    observed = cv2.morphologyEx(observed,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    # Legacy assets use the thinnest axis. Generated shapes can have
    # uncertain aspect ratios, so optionally score every vertical axis.
    v = np.asarray(mesh.vertices)
    axes = np.argsort(np.ptp(v,axis=0))
    best = None
    for axis in (axes if all_axes else axes[:1]):
        upright = np.roll(v,2-int(axis),axis=1)
        for flip in (1,-1):
            p = upright*[1,flip,flip]
            for turn in range(4):
                mask = footprint(p,mesh.faces,n)
                iou = (mask&observed).sum()/(mask|observed).sum()
                if best is None or iou>best[0]:
                    best = iou,p,mask,int(axis),flip,turn
                p = p[:,[1,0,2]]*[-1,1,1]
    iou,p,mask,axis,flip,turn = best
    if not np.isfinite(iou) or iou<.50:
        raise ValueError(f"unreliable GLB alignment: IoU={iou}")
    # Body frame follows the benchmark reset frame, including asymmetric objects.
    verts = (p-p.min(0))/np.ptp(p,axis=0)*np.r_[hi-lo,h]+np.r_[lo,-h/2]
    rects = partition(mask)
    half = rects[:,2:]*(hi-lo)/(2*n)
    centers = lo + rects[:,:2]*(hi-lo)/n + half
    boxes = np.column_stack((centers,half))
    return MeshAsset(verts,np.asarray(mesh.faces),boxes,h),dict(
        footprint_iou=float(iou),proxy_iou=float(mask.sum()/np.prod(rects[:,2:],axis=1).sum()),
        samples=list(map(len,tops)),**(dict(vertical_axis=axis,flip=flip,turns=turn,
        raw_extents=np.ptp(v,axis=0).tolist()) if all_axes else {}))


def build(source,folder):
    import trimesh
    path = source/"raw.glb"
    mesh = trimesh.load(path,force="mesh",process=True)
    mesh.merge_vertices(merge_norm=True,merge_tex=True)
    count = len(mesh.faces)
    if count>1536:
        mesh = mesh.simplify_quadric_decimation(face_count=1536)
    with np.load(source/"views.npz") as data:
        asset,info = register(mesh,list(points(data)))
    info.update(source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                raw_faces=count,faces=len(asset.faces),boxes=asset.boxes.tolist())
    folder.mkdir()
    np.savez_compressed(folder/"asset.npz",**vars(asset))
    trimesh.Trimesh(asset.vertices,asset.faces,process=False).export(folder/"registered.obj")
    (folder/"geometry.json").write_text(json.dumps(info,indent=2,allow_nan=False))
    print(info,flush=True)
