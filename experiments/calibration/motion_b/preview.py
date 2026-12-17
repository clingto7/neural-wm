"""Visualize frozen multiview tracks. System Python with Pillow and ffmpeg."""
import sys
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

root = Path(sys.argv[1])
font = ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc', 19)
small = ImageFont.truetype('/System/Library/Fonts/STHeiti Light.ttc', 15)
rows = []
for name, title in [('impulse','冲量与反弹'), ('bent','非球形刚体'), ('pair','两个运动组')]:
    folder = root/'data'/name
    track = dict(np.load(root/'fit'/f'track-{name}-multi.npz'))
    view = dict(np.load(folder/'view0.npz'))
    cloud = np.load(folder/'multi.npz')
    ids = track['labels']>0
    rows.append((title,view,track,cloud['xyz_m'][ids],cloud['rgb'][ids],track['labels'][ids]))

proc = subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-s','1200x836','-pix_fmt','rgb24',
                         '-r','8','-i','-','-pix_fmt','yuv420p','-crf','15',str(root/'motion.mp4')],stdin=subprocess.PIPE)
for frame in range(len(rows[0][1]['rgb'])):
    canvas = Image.new('RGB',(1200,836),'#101924')
    draw = ImageDraw.Draw(canvas)
    for col, label in enumerate(['观测视频 · 机位 1','估计归属与刚体运动 · 投影叠加','匿名高斯 · 随估计位姿运动']):
        draw.text((16+392*col,14),label,font=font,fill='#98eed6')
    for row,(title,view,track,xyz,rgb,ids) in enumerate(rows):
        y = 76+252*row
        draw.text((16,y-25),title,font=small,fill='white')
        draw.text((1090,y-25),f'{frame:02d} / 30',font=small,fill='#adbed0')
        img = view['rgb'][frame]
        overlay = img.copy()
        layer = np.zeros_like(img)+[24,38,51]
        for k,pose in enumerate(track['poses'][frame]):
            member = ids==k+1
            r = pose[3:]
            skew = np.array([[0,-r[2],r[1]],[r[2],0,-r[0]],[-r[1],r[0],0]])
            a = np.linalg.norm(r)
            rot = np.eye(3)+np.sinc(a/np.pi)*skew+.5*np.sinc(a/(2*np.pi))**2*skew@skew
            world = np.einsum('ij,nj->ni',rot,xyz[member]-track['pivots'][k])+pose[:3]
            cam = np.einsum('ij,nj->ni',view['K']@view['V'][:3],np.c_[world,np.ones(len(world))])
            assert np.isfinite(cam).all() and (cam[:,2]>0).all()
            order = np.argsort(-cam[:,2])
            u,v = np.floor(cam[order,:2]/cam[order,2:]).astype(int).T
            valid = (u>=0)&(u<img.shape[1])&(v>=0)&(v<img.shape[0])
            u,v = u[valid],v[valid]
            overlay[v,u] = ([0,225,199],[255,213,45])[k%2]
            layer[v,u] = 255*rgb[member][order][valid]
        for col,data in enumerate((img,overlay,layer)):
            canvas.paste(Image.fromarray(data.astype('uint8')),(16+col*392,y))
    if frame==18:
        canvas.save(root/'preview.png')
    proc.stdin.write(canvas.tobytes())
proc.stdin.close()
if proc.wait():
    raise RuntimeError('ffmpeg failed')
