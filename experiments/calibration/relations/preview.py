"""Plot initial assignment only. Ground truth selects the plotted points and crops."""
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont

root = Path(sys.argv[1])
stats = json.loads((root/'fresh.json').read_text())
colors = ['#65758a','#61e8cd','#ffb96c']
fg,dim = '#edf4f9','#bacbdb'
font,mid,small = [ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',n)
                  for n in (30,21,17)]
canvas = Image.new('RGB',(1260,944),'#0c1826')
draw = ImageDraw.Draw(canvas)
draw.text((26,20),'同一份初始高斯，运动证据能否改变分组？',font=font,fill=fg)
draw.text((26,69),'前两行初态完全相同。右侧显示初始位置的物体高斯，颜色表示组别，灰色表示未归属。',font=small,fill=dim)
titles = ['相机 0 · 初态','相机 0 · 第 12 帧','参考分组','两个运动槽','局部关系分组']
for i,title in enumerate(titles):
    draw.text((157+i*218,111),title,font=mid,fill=fg)
for row,(name,text) in enumerate([('rigid_pair','整体移动'),('tilted','接触后分离'),
                                  ('tandem','分离但同速'),('floor','贴地滑动')]):
    top = 151+row*188
    draw.text((21,top+55),text,font=mid,fill=fg)
    src = root/'unseen'/name
    models = root/'fresh'/name
    keep = np.load(models/'links.npz')['keep']
    labels = np.load(src/'truth-multi.npz')['labels'][keep]
    valid = labels>0
    xyz = np.load(src/'multi.npz')['xyz_m'][keep][valid]
    with np.load(src/'view0.npz') as data:
        rgb = data['rgb']
        p = data['K']@(data['V'][:3]@np.r_[xyz.mean(0),1.])
        u,v = np.clip(np.round(p[:2]/p[2]).astype(int),[90,65],[294,151])
    for i,k in enumerate([0,12]):
        patch=Image.fromarray(rgb[k]).crop((u-90,v-65,u+90,v+65))
        canvas.paste(patch.resize((206,148)),(157+i*218,top))
    plane = xyz[:,[0,2]]
    scale = min(320,180/(np.ptp(plane[:,0])+.001),131/(np.ptp(plane[:,1])+.001))
    xy = (plane-(plane.max(0)+plane.min(0))/2)*[scale,-scale]+[103,74]
    for i,method in enumerate(['truth','slots2','links']):
        start = 157+(i+2)*218
        draw.rectangle((start,top,start+205,top+147),fill='#192c40')
        groups = labels if not i else np.load(models/f'{method}.npz')['groups']
        order = sorted(set(groups[valid])-{0},key=lambda k:xyz[groups[valid]==k,0].mean())
        palette = {0:colors[0],**{k:colors[j+1] for j,k in enumerate(order)}}
        for j in np.argsort(-xyz[:,1]):
            x,y = xy[j]+[start,top]
            draw.ellipse((x-3,y-3,x+3,y+3),fill=palette[groups[valid][j]])
        if i:
            info=stats[name][method]
            draw.text((start,top+155),f"IoU {info['iou']:.3f}   背景误收 {info['fp']}",font=small,fill=dim)
draw.text((23,908),'归属 IoU 按最佳一对一匹配计算，多拆或漏掉的组计零分。背景点未画出，误收数量列在图下。',font=small,fill=dim)
canvas.save(root/'membership.png')
