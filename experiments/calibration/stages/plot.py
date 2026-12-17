"""Visualize frozen parameter rollouts. No trajectory fitting."""
from pathlib import Path
import json
import sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont

root=Path(sys.argv[1])
data=json.loads((root/'grid.json').read_text())
rgb=json.loads((root/'images.json').read_text())
poses=np.load(root/'rollouts.npz')
paper=Image.new('RGB',(1400,884),'#f6f7fa')
draw=ImageDraw.Draw(paper)
ink,gray,rule='#112b3f','#455f70','#d4dfe8'
colors={'S':'#087c72','J':'#2454b0','K':'#c25524','ref':ink}
names={'S':'先物理后视觉 · 92 步','J':'联合 · 46 步','K':'联合 · 92 步'}
fonts={size:ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',size)
       for size in (17,19,21,24,31,34)}


def label(x,y,t,size=19,color=ink,anchor='lt'):
    draw.text((x,y),t,font=fonts[size],fill=color,anchor=anchor)


def axes(x,y,w,h,top,step,ticks):
    for z in range(0,top+1,step):
        v=y+h-h*z/top
        draw.line((x,v,x+w,v),fill=rule,width=1)
        label(x-12,v,str(z),17,gray,'rm')
    for i,k in enumerate(ticks):
        label(x+w*i/(len(ticks)-1),y+h+14,str(k),17,gray,'mt')


def curve(x,y,w,h,top,values,key,marks=False):
    points=[(x+w*i/(len(values)-1),y+h-h*v/top) for i,v in enumerate(values)]
    draw.line(points,fill=colors[key],width=4,joint='curve')
    if marks:
        for u,v in points:
            draw.ellipse((u-5,v-5,u+5,v+5),fill=colors[key])


label(44,34,'训练画面更准，换个动作还能预测好吗？',34)
label(45,89,'既有 gsplat 校准结果冻结后，重新推演 6 个高度 × 4 个水平初速度。每次 31 帧，时长 1 秒。',21,gray)
for i,key in enumerate(('S','J','K')):
    x=44+i*448
    draw.rounded_rectangle((x,143,x+414,295),12,fill='white')
    label(x+20,162,names[key],21,colors[key])
    label(x+20,204,f"{data['summary'][key]['cm']:.2f} cm",31,colors[key])
    label(x+20,253,f"新动作平均误差     训练画面 MAE {rgb['train'][key]['mae']:.3f}",17,gray)
label(45,352,'不同释放高度的球心轨迹误差',24)
label(746,352,'低抛例子中，校准后的球持续反弹',24)
label(46,400,'每个高度取 4 次推演的平均 RMSE，单位 cm',17,gray)
label(748,400,'离桌面 17 cm 释放，水平初速度 0.38 m/s',17,gray)
axes(80,461,540,280,8,2,[0,8,17,25,35,52])
axes(801,461,530,280,20,5,[0,5,10,15,20,25,30])
for key in ('S','J','K'):
    curve(80,461,540,280,8,list(data['summary'][key]['by_height'].values()),key,True)
    curve(801,461,530,280,20,(poses[f'h17_v38_{key}'][:,2]-.8065)*100,key)
ref=np.array(json.loads((root/'grid/h17_v38.json').read_text()))
curve(801,461,530,280,20,(ref[:,2]-.8065)*100,'ref')
label(350,800,'释放高度分组（cm）',19,gray,'mt')
label(1066,800,'帧号  ·  纵轴为球底离桌高度（cm）',19,gray,'mt')
label(44,846,'黑线为 Blender 参考轨迹。两图中的彩色线对应上方三组参数。训练画面 MAE 来自存档视频，越低越好。',17,gray)
paper.save(root/'stages.png')
