"""Plot 6G raw camera errors and independent position sensitivity."""
import json
from pathlib import Path
from statistics import mean
import sys
from PIL import Image, ImageDraw, ImageFont

root = Path(sys.argv[1])
scan = json.loads((root/'contact.json').read_text())['rows']
rates = json.loads((root/'ticks.json').read_text())['rates']
img = Image.new('RGB',(2600,1320),'#f4f7fb')
draw = ImageDraw.Draw(img)
ink,muted,blue,red = '#132e44','#435e74','#156c86','#ba4b24'
fonts = {s:ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',s*2)
         for s in (15,17,19,21,30)}


def text(x,y,value,s=17,fill=ink,anchor='lt'):
    draw.text((x*2,y*2),value,font=fonts[s],fill=fill,anchor=anchor)


def line(x,y,xx,yy,c,w=1):
    draw.line((2*x,2*y,2*xx,2*yy),fill=c,width=w*2)


text(38,30,'首触时刻变化一个仿真步，撞后预测会改变多少？',30)
text(39,85,'固定重建、质量和冲量，重力每次增加 0.0005 m/s²。比较第 14、18、22、26、30 帧。',19,muted)
for left,right in [(36,765),(785,1264)]:
    draw.rectangle((left*2,268,right*2,1130),fill='white')
text(58,157,'撞后 RGB 均方误差 × 1000',21)
text(58,196,'960 Hz   ·   橙线标记首次触地跨步的 4 个区间',17,muted)
for i in range(6):
    y = 472-i*42
    line(115,y,732,y,'#dfe7ee')
    text(103,y,f'{7.2+.1*i:.1f}',15,muted,'rm')
for i,row in enumerate(scan):
    x,y = 115+i*617/400, 472-(mean(row['mse'])*1000-7.2)*420
    if i%100==0:
        text(x,508,f"{row['g']:.3f}",15,muted,'mt')
    if i:
        jump = scan[i-1]['first'] != row['first']
        line(px,py,x,y,red if jump else blue,2)
    px,py = x,y
text(420,535,'重力加速度（m/s²）',15,muted,'mt')
text(808,157,'相邻预测的球心轨迹距离',21)
text(808,196,'仅统计首次触地跨步的区间，RMSE（cm）',17,muted)
for i,row in enumerate(rates):
    y = 263+i*66
    text(890,y,f"{row['hz']} Hz",17,muted,'rm')
    w = row['cross_cm']*60
    line(913,y,913+w,y,blue,23)
    text(926+w,y,f"{row['cross_cm']:.2f}",17,ink,'lm')
text(808,526,'同一步内的平均距离为 0.046 至 0.049 cm。',15,muted)
text(38,596,'左图用训练视频的观测像素。右图只比较两次模拟的位置，不使用参考轨迹。每个频率均重新记录实际接触步。',17,muted)
img.resize((1300,660),Image.Resampling.LANCZOS).save(root/'contact.png')
