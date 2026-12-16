"""python3 -B view.py ~/Documents/tmp/neural-wm-a4-v1/test"""
from PIL import Image,ImageDraw,ImageFont
import json,sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])
a=np.load(root/'contact.npz')
params=json.loads((root/'contact.json').read_text())
ink='#173348'
green='#057969'
orange='#bd581e'
gray='#536d7c'
im=Image.new('RGB',(1160,752),'#f8f7f2')
draw=ImageDraw.Draw(im)
def text(x,y,s,size=21,color=ink,anchor='lt'):
    draw.text((x,y),s,font=ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',size),fill=color,anchor=anchor)
text(42,32,'球看起来一样，碰撞半径可以不同',32)
text(42,89,'几何示意   /   相同的球心位置，两组半径和支撑面都能解释接触',19,gray)
for i,r in enumerate([25,30]):
    x=232+550*i
    y=220
    for j in range(24,0,-1):
        col=tuple(int(255-(255-k)*np.exp(-.5*(j/10)**2)) for k in (48,125,179))
        draw.ellipse((x-3*j,y-3*j,x+3*j,y+3*j),fill=col)
    s=r*3
    draw.ellipse((x-s,y-s,x+s,y+s),outline=green,width=3)
    draw.line((x-174,y+s,x+183,y+s),fill=green,width=4)
    draw.line((x,y,x+s,y),fill=ink,width=2)
    draw.ellipse((x-4,y-4,x+4,y+4),fill=ink)
    text(x+104,y-29,f'半径 {r} mm',19)
    text(x+104,y+9,'原支撑面' if i==0 else '支撑面下移 5 mm',18,green)
draw.line((36,350,1124,350),fill='#cbd3d3')
text(42,379,'留出动作的球心高度',26)
text(42,423,'合成场景 03   /   动作 1   /   半径固定为 25 mm',17,gray)
for j,(s,c) in enumerate([('参考位置',ink),('初始预测',orange),('联合校准后',green)]):
    x=614+j*170
    draw.line((x,404,x+24,404),fill=c,width=4)
    text(x+32,394,s,18,c)
def xy(i,z):
    return (102+39*i,680-780*z)
for i in [0,10,20]:
    y=xy(0,i/100)[1]
    draw.line((102,y,1077,y),fill='#d3dcdb')
    text(90,y,str(i)+' cm',16,gray,'rm')
for i in range(0,26,5):
    x=xy(i,0)[0]
    text(x,708,str(i*20)+' ms',16,gray,'mt')
for key,c in [('initial',orange),('joint',green),('ref',ink)]:
    points=[xy(i,z) for i,z in enumerate([.27,*a[key][2,0,:,2]])]
    if key=='ref':
        for x,y in points:
            draw.ellipse((x-3,y-3,x+3,y+3),fill=c)
    else:
        draw.line(points,fill=c,width=4)
im.save(root/'contact.png')
