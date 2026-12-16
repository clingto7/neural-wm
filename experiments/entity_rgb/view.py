"""python3 -B view.py ~/Documents/tmp/neural-wm-rgb-a/test"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont

root = Path(sys.argv[1])
canvas = Image.new('RGB',(1080,1136),'#f7f6f1')
draw = ImageDraw.Draw(canvas)
def text(x,y,label,size=19,color='#193343'):
    draw.text((x,y),label,font=ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',size),fill=color)

text(26,20,'同样的初始外观，哪些部分会跟着移动？',30)
text(26,70,'样例 1500   /   俯视 RGB   /   每行独立拟合 60 步',18)
for j,label in enumerate(['第 0 帧','第 8 帧','初始位置的随动概率']):
    text(147+302*j,110,label)
for i,(case,label) in enumerate([('touch','紧贴双块'),('joined','整块'),('across','换方向'),('vertical','纯抬升')]):
    data = np.load(root/f'{case}.npz')
    first,last = data['video'][[0,-1]]
    p = data['prob'][:,:,None]
    lut = np.array([[54,126,185],[218,219,207],[221,76,45]])
    paint = (1-p)*lut[0]+p*lut[2]+(1-abs(2*p-1))*(lut[1]-lut[[0,2]].mean(0))
    paint[first[:,:,0]<.55] = [45,69,86]
    y = 142+i*235
    text(26,y+96,label)
    for j,pixels in enumerate([first*255,last*255,paint]):
        patch = Image.fromarray(np.uint8(pixels[10:122,28:172])).resize((288,224))
        canvas.paste(patch,(147+j*302,y))
for j,label in enumerate(['0   静止','0.5   未区分','1   随动']):
    x = 444+204*j
    draw.rectangle((x,1096,x+20,1116),fill=tuple(lut[j]))
    text(x+30,1096,label,17)
canvas.save(root/'comparison.png')
