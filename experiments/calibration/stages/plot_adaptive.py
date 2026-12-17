"""6F comparison across the two disjoint intervention sets."""
from pathlib import Path
import json
import sys
from PIL import Image, ImageDraw, ImageFont

root = Path(sys.argv[1])
fixed, random = [json.loads((root/name).read_text())['results'] for name in ('paired.json','probe.json')]
img = Image.new('RGB',(2720,1630),'#f5f7fa')
draw = ImageDraw.Draw(img)
ink,muted = '#142f43','#455f72'
fonts = {k:ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',k*2)
         for k in (16,18,20,22,31)}
methods = [('joint64','联合 64 步','#557396'),('stop','联合更新并早停','#00796b'),
           ('adaptive','分组调节步长','#c15420')]


def label(x,y,value,size=18,color=ink,anchor='lt'):
    draw.text((2*x,2*y),value,font=fonts[size],fill=color,anchor=anchor)


def rect(x,y,w,h,color):
    draw.rectangle((x*2,y*2,(x+w)*2,(y+h)*2),fill=color)


label(40,31,'同一房间，换一批动作后，更新策略还有效吗？',31)
label(41,87,'两批各 12 对动作   ·   每对分别指定初速度与施加等效冲量   ·   球心轨迹 RMSE（cm），越低越好',20,muted)
for i,(_,title,color) in enumerate(methods):
    x = 44+i*235
    rect(x,143,20,10,color)
    label(x+30,138,title,18)
rows = [('clean','原色'),('tint','色偏'),('geometry','几何偏移 1 cm'),('stripe','条纹遮挡'),
        ('camera','画面平移 4 px'),('registered','配准后')]
for x,title,data in [(42,'第一批   固定方向与速度组合',fixed),(697,'第二批   随机方向与速度',random)]:
    rect(x,190,623,531,'white')
    label(x+19,212,title,22)
    for i,(key,name) in enumerate(rows):
        y = 273+i*75
        label(x+19,y+16,name,16,ink,'lm')
        for j,(k,_,color) in enumerate(methods):
            v = data[key][k]['cm']
            w = v*135
            rect(x+150,y+j*18-5,w,10,color)
            label(x+159+w,y+j*18,f'{v:.2f}',16,color,'lm')
        if i<5:
            rect(x+19,y+55,578,1,'#e8edf3')
label(42,748,'最后一行仅校正画面平移。早停只在几何偏移和画面平移两组提前选定了物理状态。',18,muted)
label(42,778,'使用同一个已知归属的合成房间。各组共用 6D 的三视角 gsplat 重建，初始画面与运动片段来自同一机位。',16,muted)
img.resize((1360,815),Image.Resampling.LANCZOS).save(root/'6f.png')
