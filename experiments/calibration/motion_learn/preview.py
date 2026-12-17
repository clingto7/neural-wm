"""Frozen point replay. Reference membership selects the diagnostic crop only."""
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

root = Path(sys.argv[1])
font = lambda n: ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',n)
big,mid,small = font(27),font(19),font(16)
clips = [np.load(root/f'controls/{name}/view0.npz')['rgb'] for name in ('touchA','touchB','split')]
with np.load(root/'controls/split/truth-multi.npz') as data:
    visible = data['labels']>0
with np.load(root/'composition.npz') as f:
    xyz = f['xyz'][visible]
    poses, pivots = f['poses'],f['pivots']
    methods = [f[k][visible] for k in ('b2','diffusion','balanced_29')]
palette = np.array([[155,169,186],[66,226,194],[255,172,78]])
proc = subprocess.Popen(['ffmpeg','-n','-v','error','-f','rawvideo','-s','1200x724','-pix_fmt','rgb24',
                         '-r','8','-i','-','-pix_fmt','yuv420p','-crf','15',str(root/'comparison.mp4')],stdin=subprocess.PIPE)
for t in range(len(poses)):
    canvas = Image.new('RGB',(1200,724),'#0d1622')
    draw = ImageDraw.Draw(canvas)
    draw.text((18,15),'从两次独立运动推断高斯归属',font=big,fill='white')
    draw.text((1044,21),f'{t:02d} / 30    ·    8 fps',font=small,fill='#98eed6')
    for col, (title,clip) in enumerate(zip(['演示 A · 左侧移动','演示 B · 右侧移动','组合参考 · 仅评估'],clips)):
        x = 16+392*col
        draw.text((x,65),title,font=mid,fill='#b7d0de')
        canvas.paste(Image.fromarray(clip[t]),(x,98))
    draw.text((16,336),'冻结两次演示的位姿，按不同归属同时回放',font=mid,fill='white')
    for j,(text,color) in enumerate(zip(['未分配','跟随 A','跟随 B'],palette)):
        draw.text((865+j*111,338),'● '+text,font=small,fill=tuple(color))
    for col,(label,ids) in enumerate(zip(['原 B2','邻域传播','场景网络 · 种子 29'],methods)):
        x = 16+392*col
        points = xyz.copy()
        for k,pose in enumerate(poses[t]):
            use = ids==k+1
            r = pose[3:]
            skew = np.array([[0,-r[2],r[1]],[r[2],0,-r[0]],[-r[1],r[0],0]])
            a = np.linalg.norm(r)
            rot = np.eye(3)+np.sinc(a/np.pi)*skew+.5*np.sinc(a/(2*np.pi))**2*skew@skew
            points[use] = np.einsum('ij,nj->ni',rot,xyz[use]-pivots[k])+pose[:3]
        image = np.zeros((252,384,3),dtype='uint8')
        image[:] = (23,37,52)
        u,v = np.rint((points[:,[0,2]]-[0,.84])*[205,-205]+[192,126]).astype(int).T
        order = np.argsort(-points[:,1])
        for dx in (0,1):
            for dy in (0,1):
                image[v[order]+dy,u[order]+dx] = palette[ids[order]]
        draw.text((x,385),label,font=mid,fill='#b7d0de')
        canvas.paste(Image.fromarray(image),(x,418))
    draw.text((16,687),'下排为正交点投影，展示范围由评估标注裁切。灰点留在原位。',font=small,fill='#a2bbcc')
    if t==24:
        canvas.save(root/'comparison.png')
    proc.stdin.write(canvas.tobytes())
proc.stdin.close()
if proc.wait():
    raise RuntimeError('ffmpeg failed')
