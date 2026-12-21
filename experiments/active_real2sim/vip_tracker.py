"""Top-plane scan registration using visible pixels only, at rest."""
import numpy as np


def template(clouds,height):
    from scipy.ndimage import binary_closing, distance_transform_edt
    cloud = np.vstack(clouds)
    top = cloud[np.abs(cloud[:,2]-height)<.0006,:2]
    # 1 mm local raster, x first. Centre is the wrist bounding box centre.
    mask = np.zeros((401,401),bool)
    ij = np.rint(top*1000).astype(int)+200
    mask[tuple(ij.T)] = True
    mask = binary_closing(mask,iterations=2)
    if mask.sum()<1000:
        raise ValueError("insufficient scan support")
    outside = distance_transform_edt(~mask)
    return outside, np.argwhere(mask).mean(0)-200


def locate(obs,height,reference):
    from scipy.ndimage import map_coordinates
    from scipy.optimize import least_squares
    rgb = obs.rgb[0].astype(float)
    y,x = np.where(rgb[:,:,0]-rgb[:,:,2]>65)
    if len(x)<100:
        raise ValueError("object not visible")
    cam = obs.camera_to_world
    rays = np.einsum("ni,ji->nj",np.column_stack((x+.5,y+.5,np.ones(len(x)))),np.linalg.inv(obs.K))
    rays = np.einsum("ni,ji->nj",rays,cam[:3,:3])
    xyz = cam[:3,3]+rays*((height-cam[2,3])/rays[:,2:])
    xy = xyz[:,:2]*1000
    outside,centroid = reference

    def rotation(a):
        c,s = np.cos(a),np.sin(a)
        return np.array([[c,-s],[s,c]])

    def residual(p):
        local = np.einsum("ni,ij->nj",xy-p[:2],rotation(p[2]))
        return map_coordinates(outside,(local+200).T,order=1,cval=100)

    # Occluded template pixels carry no penalty. The scan fixes metric scale.
    best = None
    for a in np.arange(-180,180,30)*np.pi/180:
        p = np.r_[xy.mean(0)-rotation(a)@centroid,a]
        result = least_squares(residual,p,x_scale=[10,10,.2],max_nfev=24)
        if best is None or result.cost<best.cost:
            best = result
    x,y,a = best.x
    return np.array([x/1000,y/1000,height/2,np.cos(a/2),0.,0.,np.sin(a/2)])
