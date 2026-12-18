"""6I evaluation plot. Render projected points in seed coordinates, never estimator input."""
from pathlib import Path
import sys
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont

root = Path(sys.argv[1])
groups = json.loads((root/'scores.json').read_text())['groups']
img = Image.new('RGB',(2520,1430),'#F3F6F8')
ink,gray,green,blue,red = '#102D40','#99ABBA','#067B68','#3661B1','#CA461D'
draw = ImageDraw.Draw(img)
fonts = {k:ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',k*2)
         for k in (16,17,18,21,28)}


def label(x,y,msg,size=18,color=ink):
    draw.text((2*x,2*y),msg,font=fonts[size],fill=color,anchor='lt')


label(32,27,'相同初态，三段视频能否分清高斯归属？',28)
label(33,82,'冻结规则后的新布局    ·    上行是生成端运动身份，下行是滚动窗口推断    ·    颜色仅在各列内部匹配',18)
for j,(name,title,foot) in enumerate([('diverge','两物体分开','边界处有 36 个高斯归错组'),
                                      ('shared','两部分共同运动','多出一组，包含 96 个背景高斯'),
                                      ('release','只有上方物体运动','下方 1,463 个静止高斯也被带走')]):
    x = 30+404*j
    draw.rectangle((2*x,254,2*x+780,1230),fill='white')
    label(x+20,146,title,21)
    stats = groups[name]['rolling']
    label(x+276,150,"IoU %.3f"%stats['iou'],16)
    src = root/'holdout-private'/name
    points = np.load(src/'multi.npz')['xyz_m']
    with np.load(src/'truth-multi.npz') as data:
        labels = data['labels'].astype(int)
        poses = data['poses']
    owners = np.load(root/'blind-revisit'/f'{name}.npz')['owners']
    mask = labels>0
    active = np.zeros_like(labels)
    for i,pose in enumerate(poses,1):
        if np.any(pose!=pose[0]):
            active[labels==i] = i
    for row in (0,1):
        cy = 275+row*191
        label(x+16,cy-7,'参考' if not row else '推断',16)
        colors = np.full(len(owners),gray,dtype=object)
        if row:
            for k in np.unique(owners[owners>0]):
                region = owners==k
                moving = active[region & (active>0)]
                if len(moving):
                    colors[region] = [green,blue][np.bincount(moving).argmax()-1]
            colors[(active==0)&(owners>0)] = red
        else:
            colors[active==1] = green
            colors[active==2] = blue
        for (u,_,v),c in zip(points[mask],colors[mask]):
            px,py = 2*(x+200+390*(u+.238)),2*(cy-390*(v-.746))
            draw.ellipse((px-3,py-3,px+3,py+3),fill=c)
    label(x+17,577,foot,17,red if j else ink)
label(34,644,'灰色为静止或未归属，红色为误带的静止点。仅画两个前景部分的初始采样点，墙面误报计入 IoU。',17)
label(34,677,'分组使用优化后的 3DGS。绘图按高斯行号回到初始采样坐标，在世界 X–Z 平面上投影。',16)
img.resize((1260,715),Image.Resampling.LANCZOS).save(root/'discovery.png')
