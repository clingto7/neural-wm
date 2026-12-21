"""Re-observe at tick 240 and continue the live Panda state through tick 480."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from continuous_push import FIRST, FOLLOW, summary
from geometry import MeshAsset
from multi_push import SHAPES, validate
from panda import Panda
from protocol import START, STEPS, commands
from push_task import error, TOL, planar
from stability import DENSE


def decide(sim,asset,clip,arm_state,goal):
    from dataclasses import replace
    from visual import register, TopFace
    from refine import refine
    last = replace(clip,rgb=clip.rgb[-1:])
    pose = refine(last,register(last,asset),TopFace(last,asset))
    xy = clip.motion.xy[-1]
    predictions = [planar(sim.simulate(xy,commands(xy,a),pose=pose,
                                       initial_arm=arm_state)[-1]) for a in FOLLOW]
    costs = [np.sum((error(p,goal)/TOL)**2) for p in predictions]
    if not np.isfinite(costs).all():
        raise ValueError("invalid predictions")
    idx = int(np.argmin(costs))
    return dict(observed=planar(pose).tolist(),action=FOLLOW[idx],
                prediction=predictions[idx].tolist())


def movie(path,wide,sensor):
    # Preserve the measured camera and the inspection view side by side.
    bar = np.zeros((len(wide),480,256,3),dtype=np.uint8)
    bar[:,112:368] = sensor
    frames = np.concatenate((wide,bar),axis=2)
    subprocess.run(["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","rgb24",
                    "-s","896x480","-r","15","-i","-","-threads","2","-c:v","libx264",
                    "-pix_fmt","yuv420p","-crf","16",str(path)],input=frames.tobytes(),check=True)


def run(path,source,root,assets,benchmark):
    # Copy only public goal poses from the fixed M1.3 benchmark.
    targets = {(r["shape"],r["side"]):r["goal"] for r in map(
        json.loads,(benchmark/"runs.jsonl").read_text().splitlines())}
    rows = list(map(json.loads,(root/"plans.jsonl").read_text().splitlines()))
    validate(rows)
    out = root/"feedback"
    out.mkdir(exist_ok=False)
    with (out/"runs.jsonl").open("x") as f:
        for r in rows:
            shape,i = r["shape"],r["case"]
            folder = assets/str(SHAPES.index(shape))
            asset = MeshAsset.load(folder)
            active, = [p for p in r["paths"] if p["mode"]=="active"]
            theta = DENSE[active["steps"][-1]["winner"]]
            sim = Panda(path,asset,theta)
            target = Panda(path,shape,np.load(source/shape/f"private-{i}.npy"))
            try:
                for side in (-1,1):
                    goal = targets[shape,side]
                    clip,q1,j1,xyz1,audit1,vid1 = target.simulate(
                        START,commands(START,FIRST),record=True,wide=True)
                    choice = decide(sim,asset,clip,j1[-1],goal)
                    xy = clip.motion.xy[-1]
                    next_clip,q2,j2,xyz2,audit2,vid2 = target.simulate(
                        xy,commands(xy,choice["action"]),record=True,wide=True,resume=True)
                    for a,b in ((q1,q2),(j1,j2),(xyz1,xyz2)):
                        np.testing.assert_array_equal(a[-1],b[0])
                    np.testing.assert_array_equal(next_clip.motion.tick,STEPS+np.arange(STEPS+1))
                    movie(out/f"{shape}-{i}-{side}.mp4",np.stack(vid1+vid2[1:]),
                          np.concatenate((clip.rgb,next_clip.rgb[1:])))
                    row = dict(shape=shape,case=i,side=side,goal=goal,tracking=[audit1,audit2],
                               first=planar(q1[-1]).tolist(),actual=planar(q2[-1]).tolist(),**choice)
                    print(json.dumps(row,allow_nan=False),file=f,flush=True)
            finally:
                sim.close()
                target.close()
                sim.references.cache_clear()
    summary(out)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
