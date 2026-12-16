"""RGB-A v1. From experiments/entity_rgb, using the existing wm4c/mj environment:
~/Documents/tmp/wm4c/mj/bin/python -B experiment.py ~/Documents/tmp/neural-wm-rgb-a --test
Synthetic calibrated orthographic views at 4 mm/px, 30 Hz frames 0..8.
Only initial RGB-D is reconstructed. Frames 1..8 contain RGB alone.
"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'entity_b'))
from trial import capture,track,SHAPE,PITCH
from estimate import infer,project,reconstruct
from dynamics import simulate
from learn import learn,proxies

# Each action is a world impulse (N s), applied over 1 ms after reset.
DEV = [[0,.105,0],[-.09,-.045,0]]
TEST = [[.093,.052,0],[-.078,.092,0],[-.027,-.119,0]]
CASES = dict(touch=(False,20,0),joined=(True,20,0),short=(False,2,0),
             noisy=(False,20,.035),vertical=(False,0,0),biased=(False,20,0),across=(False,20,0,True))

def observe(seed,joined,travel,noise,across=False):
    (rgb,z,_),private = capture(seed,0,joined,0,.06)
    if across:
        # Clockwise quarter turn in the image. Keep the world action along +y.
        floor,boxes,points,mask = private
        def rotate(x):
            return np.rot90(x[:,25:-25],-1)
        rgb[:,25:-25] = rotate(rgb).copy()
        z[:,25:-25] = rotate(z).copy()
        mask[:,25:-25] = rotate(mask).copy()
        for array in (boxes,points):
            array[:,:2] = np.column_stack((array[:,1],-array[:,0]))
        boxes[:,3:5] = boxes[:,[4,3]]
    mask = private[-1]
    # Reference imagery: opaque raster cutout, no supervision fields in the video.
    # Lift 60 mm in two frames then carry in +y. Overhead projection discards z.
    frames,offsets = [],[]
    rng = np.random.default_rng(seed+70000)
    for i in range(9):
        d = round(max(i-2,0)*travel/6)
        image = rgb.copy()
        image[mask] = [.18,.27,.34]
        image[np.roll(mask,-d,axis=0)] = rgb[mask]
        image = gaussian_filter(image,(.60,.60,0))
        if i and noise:
            image += rng.normal(0,noise,image.shape)
        frames.append(np.uint8(np.clip(image*255,0,255)))
        offsets.append((0,d*PITCH,min(i/2,1)*.06))
    video = np.array(frames)/255.
    g = reconstruct(video[0],z,PITCH,seed+9000)
    return g,video,np.array(offsets),private


def fit(g,video,offsets):
    base,boxes,ids,_ = infer(g,SHAPE,PITCH)
    v,u = project(g,SHAPE,PITCH)
    # Simple RGB baseline: vacated pixels at the initial locations.
    diff = np.abs(video[-1]-video[0]).mean(2)[v,u]
    diff = (diff>.15)&(ids>=0)
    # Strong geometry-specific rule: a vacated stripe votes for its whole column.
    votes = np.bincount(u,weights=diff,minlength=SHAPE[1])
    vote = (ids>=0)&(votes[u]>=2)
    t = time.perf_counter()
    prob,hist = learn(g,PITCH,base,video,offsets)
    elapsed = time.perf_counter()-t
    snapshots = {'geometry':(boxes,ids),'difference':proxies(g,SHAPE,PITCH,base,diff),
                 'column':proxies(g,SHAPE,PITCH,base,vote),
                 'rgb':proxies(g,SHAPE,PITCH,base,prob)}
    return base,snapshots,prob,hist,elapsed


def evaluate(seed,name,actions,save):
    g,video,offsets,private = observe(seed,*CASES[name])
    if name=='biased':
        offsets[:,1] = PITCH*np.rint(offsets[:,1]/PITCH*.8)
    base,snaps,prob,hist,seconds = fit(g,video,offsets)
    floor,truth,points,mask = private
    v,u = project(g,SHAPE,PITCH)
    goal = mask[v,u]
    point = np.array([-.048,0,base+.026])
    if name=='across':
        point[:2] = [0,.048]
    def rollout(boxes,height):
        return [simulate(height,boxes,point,cmd) for cmd in actions]
    refs = rollout(truth,floor)
    row = dict(seed=seed,seconds=seconds,loss=hist,
               motion_iou=float((goal&(prob>.5)).sum()/(goal|(prob>.5)).sum()))
    for method,(boxes,ids) in snaps.items():
        hit = np.where((np.abs(boxes[:,:3]-point)<=boxes[:,3:]).all(1))[0]
        invalid = len(hit)!=1
        if invalid:
            boxes,ids = snaps['geometry']
            hit = [0]
        picked = ids==hit[0]
        sims = rollout(boxes,base)
        delta = np.stack([track(s,boxes,points)-track(r,truth,points)
                          for (s,_),(r,_) in zip(sims,refs)])
        def rmse(x):
            return np.sqrt(np.mean(np.sum(x*x,axis=-1),axis=(1,2))).tolist()
        row[method] = dict(iou=float((picked&goal).sum()/(picked|goal).sum()),
            fallback=invalid,count=len(boxes),cm=rmse(delta*100),
            speed=rmse(np.diff(delta,axis=1)*100),mm=[d for _,d in sims])
    if save:
        image = np.zeros(SHAPE)
        image[v,u] = prob
        np.savez(save/f'{name}.npz',video=video,prob=image,goal=mask,offsets=offsets,
                 pred=sims[0][0],ref=refs[0][0],boxes=boxes,truth=truth)
    return row


if __name__=='__main__':
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--test',action='store_true')
    args = parser.parse_args()
    out = args.out/('test' if args.test else 'dev')
    out.mkdir(exist_ok=True,parents=True)
    seeds,actions = (range(1500,1532),TEST) if args.test else (range(41,45),DEV)
    for name in CASES:
        rows = [evaluate(seed,name,actions,out if seed==seeds.start else None) for seed in seeds]
        (out/f'{name}.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
        print(name,'loss',np.mean([r['loss'] for r in rows],0),'time',np.median([r['seconds'] for r in rows]))
        for method in ('geometry','difference','column','rgb'):
            print(method,{k:round(float(np.mean([r[method][k] for r in rows])),5)
                          for k in rows[0][method]},flush=True)
