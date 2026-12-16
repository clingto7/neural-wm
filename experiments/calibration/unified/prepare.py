"""Compile one visual and physical scene description per RGB-D observation."""
from pathlib import Path
import json,sys,subprocess
import numpy as np
from scipy.ndimage import gaussian_filter,label,find_objects,distance_transform_edt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from support_map import rectangles,W,H,pixel

def compile_maps(root):
    out = root/'unified'
    out.mkdir(exist_ok=True)
    for i in range(4):
        path = root/'support'
        with np.load(path/f'map{i}.npz') as f:
            xyz,rgb,mask,h = f['xyz'],f['rgb'],f['support'],float(f['height'])
            # Render the fixed-width tangent kernels at the optical sample centers.
            atlas = np.zeros((H,W,3))
            u,v = np.floor(xyz[:,:2]*[1/pixel,-1/pixel]+[W/2,H/2]).astype(int).T
            atlas[v,u] = rgb
            atlas = gaussian_filter(atlas,(float(f['sigma_m'])/pixel,)*2+(0,))/np.maximum(f['weight'][...,None],1e-8)
            atlas = atlas[tuple(distance_transform_edt(~mask,return_distances=False,return_indices=True))]
            # RGB-D snapshot of the top surface uses orthographic optical depth.
            tex = (np.clip(atlas,0,1)*255).round().astype('uint8')
            subprocess.run(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-s',f'{W}x{H}','-pix_fmt','rgb24',
                '-i','-','-frames:v','1',str(out/f'tex{i}.png')],input=tex.tobytes(),check=True)
            boxes = [[x,y,h-.015,a,b,.015] for x,y,a,b in rectangles(mask)]
            # Two fixed props in this asset, selected by known approximate XY.
            z = np.load(path/f'z{i}.npy')
            props = []
            for sy,sx in find_objects(label(z<2.4-h-.015)[0]):
                x,y = (sx.start+sx.stop-W)*pixel/2,(H-sy.start-sy.stop)*pixel/2
                if min(np.hypot(x+.31,y-.24),np.hypot(x+.09,y+.11))>.025:
                    continue
                half = float(2.4-z[sy,sx].min()-h)/2
                props.append([x,y,h+half,(sx.stop-sx.start)*pixel/2,(sy.stop-sy.start)*pixel/2,half])
            assert len(props)==2
            meta = dict(height=h,boxes=boxes,props=props,samples=len(xyz),added=int(f['new']))
            (out/f'map{i}.json').write_text(json.dumps(meta))
    fit = json.loads((root/'spin/fit.json').read_text())['params']
    (out/'contacts.json').write_text(json.dumps([fit['initial'],fit['D']]))

if __name__=='__main__':
    compile_maps(Path(sys.argv[1]))
