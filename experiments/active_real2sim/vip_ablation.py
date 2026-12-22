"""Offline-only geometry and physics controls. Reads private scores after a trial."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
import numpy as np
from geometry import MeshAsset, Solid
from rgbd_solid import points
from vip_loop import make, rollout, HYP, planar, center, BLOCK


def fit_t(xy,height):
    """Fixed symmetric T topology. All four planar dimensions from the top scan."""
    x,y = xy.T
    low,high = np.quantile(y,[.001,.999])
    left,right = np.quantile(x,[.001,.999])
    a,b = np.quantile(x[y<low+.3*(high-low)],[.001,.999])
    overhang = y[(x<a-.002)|(x>b+.002)]
    join = np.quantile(overhang,.001)
    return Solid(right-left,high-low,b-a,high-join,0.,height)


def scan_shape(root):
    reg = json.loads((root/"registration.json").read_text())
    a = np.radians(reg["scan_yaw"])
    R = np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    with np.load(root/"views.npz") as f:
        clouds = list(points(f))
    height = float(np.median([np.quantile(c[:,2],.80) for c in clouds]))
    top = np.concatenate([c[abs(c[:,2]-height)<.0006,:2] for c in clouds])
    return fit_t(np.einsum("ni,ij->nj",top-reg["scan_center"],R),height)


def match_inertia(model,source):
    """Keep the contact geometry and swap only the object's rigid-body inertia."""
    import mujoco as mj
    dst,src = model.body("object"),source.body("object")
    np.testing.assert_allclose(dst.mass,src.mass,atol=1e-10)
    dst.ipos[:] = src.ipos
    dst.iquat[:] = src.iquat
    dst.inertia[:] = src.inertia
    mj.mj_setConst(model,mj.MjData(model))
    np.testing.assert_allclose(dst.ipos,src.ipos)
    np.testing.assert_allclose(dst.inertia,src.inertia)
    return model


def evaluate(path,root):
    row = json.loads((root/"score.json").read_text())
    scan = scan_shape(root)
    shapes = [MeshAsset.load(root),scan,BLOCK]
    # The last column and last geometry are privileged offline controls.
    models = [[make(path,g,w,mu,False) for mu,w in HYP+[(row["mu"],row["weight"])]]
              for g in shapes]
    crossed = [match_inertia(make(path,shapes[i],row["weight"],row["mu"],False),models[1-i][-1])
               for i in range(2)]
    for k,s in enumerate(row["steps"]):
        with np.load(root/f"forecast-{k}.npz") as f, np.load(root/f"push-{k}.npz") as p:
            pose,ref,joints = f["pose"],f["ref"],p["joints"]
            np.testing.assert_array_equal(ref,p["reference"])
            pred = np.array([[center(planar(rollout(m,pose,ref,joints)[-1]),BLOCK)
                              for m in batch] for batch in models])
            swapped = [center(planar(rollout(m,pose,ref,joints)[-1]),BLOCK) for m in crossed]
        obs = center(s["observed"],BLOCK)
        diff = pred-obs
        pos = np.linalg.norm(diff[:,:,:2],axis=2)
        yaw = abs((diff[:,:,2]+180)%360-180)
        data = dict(scene=row["index"],step=k,action=s["id"],winner=s["winner"],
                    scan=asdict(scan),pred=pred.tolist(),observed=obs.tolist(),
                    swapped=np.asarray(swapped).tolist(),
                    position=pos.tolist(),yaw=yaw.tolist())
        print("ABLATION "+json.dumps(data,allow_nan=False),flush=True)


if __name__=="__main__":
    for root in sys.argv[2:]:
        evaluate(Path(sys.argv[1]),Path(root))
