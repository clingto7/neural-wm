"""Convert Blender multipart EXRs to the joint RGB-D capture format."""
import sys,time
from pathlib import Path
import numpy as np
import OpenEXR
root=Path(sys.argv[1])
for i in range(160):
    stem=root/f'{i:04d}'
    dst=stem.with_suffix('.npz')
    if dst.exists():continue
    cam=stem.with_suffix('.cam.npz')
    while not cam.exists():time.sleep(1)
    time.sleep(.1)
    exr=stem.with_suffix('.exr')
    layers=OpenEXR.File(str(exr))
    ch={k:v.pixels for part in layers.parts for k,v in part.channels.items()}
    z=ch['ViewLayer.Depth.Z']
    mask=ch['ViewLayer.Object Index.X'].round().astype('uint8')
    with np.load(cam) as a:
        V,K=a['V'],a['K']
    assert z.shape==(450,800) and mask.max()<=5
    if i==0:
        y,x=np.mgrid[:450,:800]
        xyz=(np.stack([x+.5,y+.5,np.ones_like(x)],2)@np.linalg.inv(K).T*z[:,:,None]-V[:3,3])@V[:3,:3]
        print('table samples',np.sum(abs(xyz[:,:,2]-.72)<.001),np.bincount(mask.ravel()))
        assert np.sum(abs(xyz[:,:,2]-.72)<.001)>15000
    np.savez_compressed(stem.with_suffix('.partial.npz'),V=V,K=K,z=z,mask=mask)
    stem.with_suffix('.partial.npz').rename(dst)
    exr.unlink()
    cam.unlink()
    print(i,flush=True)
