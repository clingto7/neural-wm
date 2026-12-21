"""Static calibrated RGB-D. No instance IDs, dimensions or target poses exported."""
from pathlib import Path
import sys
import numpy as np


def capture(root):
    import mujoco as mj
    from scene import initial, model
    root.mkdir(exist_ok=False)
    n = 480
    for idx,shape in enumerate(("T","L")):
        m = model(.3,shape=shape)
        m.vis.global_.offwidth = m.vis.global_.offheight = n
        d = initial(m,(.55,-.55))
        f = n/(2*np.tan(np.deg2rad(m.cam_fovy[0])/2))
        K = np.array([[f,0,n/2],[0,f,n/2],[0,0,1.]])
        frames = []
        with mj.Renderer(m,height=n,width=n) as renderer:
            for eye in ((0.,0.,.48),(.27,-.23,.39),(-.28,.19,.4)):
                z = np.asarray(eye)/np.linalg.norm(eye)
                x = np.cross([0,1,0],z)
                x /= np.linalg.norm(x)
                m.cam_pos[0] = eye
                mj.mju_mat2Quat(m.cam_quat[0],np.column_stack((x,np.cross(z,x),z)).flatten())
                mj.mj_forward(m,d)
                renderer.update_scene(d,camera="top")
                rgb = renderer.render().copy()
                renderer.enable_depth_rendering()
                depth = renderer.render().copy()
                renderer.disable_depth_rendering()
                camera = (d.cam_xmat[0].reshape(3,3) @ np.diag([1,-1,-1])).T
                frames.append((rgb,depth,d.cam_xpos[0].copy(),camera))
        folder = root/str(idx)
        folder.mkdir()
        rgb,depth,eye,camera = map(np.stack,zip(*frames))
        np.savez_compressed(folder/"views.npz",rgb=rgb,depth=depth,k=K,eye=eye,camera=camera)
        np.savez_compressed(folder/"observations.npz",rgb=rgb[:1,None],depth=depth[0],
                            k=K,eye=eye[0],camera=camera[0])
        print(idx,eye,depth[:,n//2,n//2])


if __name__=="__main__":
    capture(Path(sys.argv[1]))
