"""Render rigidly transported anisotropic Gaussians for Webots and GNN side by side."""
import subprocess

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from experiments.tabletop.slide import DT, ROOT

WIDTH, HEIGHT, FOCAL = 480, 300, 505
EYE = np.array([.92, -1.35, 1.65])
forward = np.array([0., 0., .80]) - EYE
forward /= np.linalg.norm(forward)
right = np.cross(forward, [0, 0, 1])
right /= np.linalg.norm(right)
CAMERA = np.stack((right, np.cross(right, forward), forward))


def project(local, covariance, center, rotation, color):
    basis = CAMERA @ rotation
    camera = np.einsum("ni,ji->nj", local, basis) + CAMERA @ (center-EYE)
    z = camera[:, 2]
    uv = camera[:, :2] * (FOCAL / z[:, None]) + [WIDTH/2, HEIGHT/2]
    jac = np.zeros((len(z), 2, 3))
    jac[:, 0, 0] = jac[:, 1, 1] = FOCAL / z
    jac[:, :, 2] = -FOCAL * camera[:, :2] / z[:, None]**2
    transform = jac @ basis
    footprint = transform @ covariance @ transform.transpose(0, 2, 1) + .25*np.eye(2)
    thin_axis = np.argmin(covariance.diagonal(axis1=1,axis2=2), axis=1)
    normal = np.eye(3)[thin_axis] * np.sign(local[np.arange(len(z)),thin_axis])[:,None]
    shade = .64 + .36*np.maximum(0., np.einsum("ni,ji,j->n",normal,rotation,[-.31,-.38,.87]))
    return z, uv, np.linalg.inv(footprint), 3*np.sqrt(footprint.diagonal(axis1=1,axis2=2)), shade[:,None]*color


def render(table, cube):
    z, uv, inv, extent, colors = [np.concatenate(v) for v in zip(table,cube)]
    image = np.empty((HEIGHT, WIDTH, 3))
    image[:] = [27,35,44]
    for j in np.argsort(z)[::-1]:
        left, top = np.maximum(0, np.floor(uv[j]-extent[j]).astype(int))
        end, bottom = np.minimum([WIDTH, HEIGHT], np.ceil(uv[j]+extent[j]).astype(int))
        if left >= end or top >= bottom:
            continue
        y,x = np.ogrid[top:bottom,left:end]
        x, y = x+.5-uv[j,0], y+.5-uv[j,1]
        a,b = inv[j,0]
        alpha = .95*np.exp(-.5*(a*x*x+2*b*x*y+inv[j,1,1]*y*y))
        patch = image[top:bottom,left:end]
        patch += alpha[...,None]*(colors[j]-patch)
    return Image.fromarray(image.astype(np.uint8))


def main():
    local = np.load(ROOT / "data/body_local_splats.npz")
    ref = np.load(ROOT / "data/webots.npz")
    pred = np.load(ROOT / "results/prediction.npz")
    def cloud(identifier):
        mask = local["instance_id"] == identifier
        return local["means"][mask], local["covariances"][mask]
    table = project(*cloud(1), np.array([0.,0.,.75]), np.eye(3), np.array([161,120,81]))
    cube = cloud(2)
    output = ROOT / "results/tabletop.mp4"
    process = subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24",
        "-s",f"{2*WIDTH}x{HEIGHT+30}","-r","15","-i","-","-c:v","libx264","-crf","17",
        "-pix_fmt","yuv420p","-movflags","+faststart",str(output)], stdin=subprocess.PIPE)
    try:
        for i,t in enumerate(ref["time"]):
            k = round(t/DT)
            canvas = Image.new("RGB",(2*WIDTH,HEIGHT+30),"#1b232c")
            d = ImageDraw.Draw(canvas)
            for column,(label,center,rot) in enumerate((
                ("Webots reference",ref["position"][i],ref["rotation"][i]),
                ("Frozen GNN",pred["position"][k],Rotation.from_quat(pred["quaternion"][k]).as_matrix()))):
                view = render(table,project(*cube,center,rot,np.array([232,76,57])))
                canvas.paste(view,(column*WIDTH,30))
                d.text((column*WIDTH+12,8),f"{label}     {t:.2f} s",fill="white")
            process.stdin.write(canvas.tobytes())
    finally:
        process.stdin.close()
        if process.wait():
            raise RuntimeError("video encoding failed")


if __name__ == "__main__":
    main()
