"""Render only saved predictions. Reference membership is restricted to panel 1."""
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageFilter

out = Path(sys.argv[1])
d = dict(np.load(out/'example.npz'))
g = d['g']
fg = d['before_id']>=0
ink = '#182d3e'
teal = '#087669'


def title(im,xy,s,size=22,color=ink):
    font = ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',size)
    ImageDraw.Draw(im).text(xy,s,font=font,fill=color)


def panel(mode,i):
    trace = d[mode]
    ids = np.where(fg,1-d['labels'].astype(int),-1) if mode=='ref' else d[mode+'_id']
    im = Image.new('RGB',(360,320),'#2d4556')
    draw = ImageDraw.Draw(im)
    for k in range(20,360,40):
        draw.line((k,0,k,320),fill='#344e60')
        draw.line((0,k,360,k),fill='#344e60')
    for j,pose in enumerate(trace[i]):
        p = g[ids==j]
        xyz = np.einsum('ij,nj->ni',pose[3:].reshape(3,3),p[:,:3]-trace[0,j,:3])+pose[:3]
        assert np.isfinite(xyz).all()
        uv = np.rint(xyz[:,:2]*[1000,-1000]+[180,191]).astype(int)
        for (u,v),rgb in zip(uv,p[:,3:6]):
            draw.rectangle((u-2,v-2,u+2,v+2),fill=tuple(np.uint8(rgb*255)))
    im = im.filter(ImageFilter.GaussianBlur(1.1))
    draw = ImageDraw.Draw(im)
    if i<5:
        draw.line((132,191,116,140),fill='white',width=4)
        draw.polygon([(112,128),(109,147),(126,141)],fill='white')
    draw.line((22,294,72,294),fill='white',width=3)
    title(im,(80,284),'5 cm',16,'white')
    return im


def frame(i):
    im = Image.new('RGB',(1160,478),'#f6f5f0')
    title(im,(24,18),'同一记冲量，哪一部分会动？',30)
    title(im,(928,27),f'俯视   /   {i*10:03d} ms',19,teal)
    for j,(mode,label) in enumerate([('ref','参考世界'),('before','仅初始几何'),('after','观测一次抬取后')]):
        x = 24+j*376
        title(im,(x,73),label,22,teal if j==2 else ink)
        im.paste(panel(mode,i),(x,106))
    title(im,(24,441),'样例 800     ·     初态重置后施加新冲量     ·     左侧受力，右侧自由运动     ·     物性匹配',17)
    return im


with subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s','1160x478','-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p',
        '-movflags','+faststart',str(out/'push.mp4')],stdin=subprocess.PIPE) as video:
    for i in range(61):
        im = frame(i)
        if i==60:
            im.save(out/'push.png')
        video.stdin.write(im.tobytes()*(20 if i in (0,60) else 1))
    video.stdin.close()
    assert video.wait()==0

if (out/'blender1.npz').exists():
    im = Image.new('RGB',(1180,754),'#f6f5f0')
    for j,label in enumerate(['变化前的高斯投影','检测到的移除区域','下一次 RGB 观测']):
        title(im,(12+390*j,18),label)
    for i in range(3):
        data = np.load(out/f'blender{i+1}.npz')
        for j,k in enumerate(['raw','detected','observed']):
            im.paste(Image.fromarray(np.uint8(data[k]*255)),(12+390*j,55+230*i))
    im.save(out/'transfer.png')
