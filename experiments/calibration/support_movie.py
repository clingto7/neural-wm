"""Render measured RGB, inferred support and MuJoCo replay as a schematic."""
import subprocess,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont

out = Path(sys.argv[1])
fontfile = '/System/Library/Fonts/STHeiti Medium.ttc'
small,mid,big = [ImageFont.truetype(fontfile,n) for n in (16,20,28)]
ink,muted,teal,orange,blue = '#eaf2fa','#9bb1c4','#62dcc1','#ffbc76','#88acff'
base = Image.new('RGB',(1260,846),'#0c1826')
d = ImageDraw.Draw(base)
d.text((24,16),'用新观测更新桌面碰撞几何',font=big,fill=ink)
d.text((24,60),'上排为 Blender 相机画面，中排为可承重区域。下排为同一组动作在三套几何上的模拟回放。',font=small,fill=muted)
rows = []
for k,(name,title,frame) in enumerate([('0','初始观测',0),('fill','对照 · 填满所有内部缺口',0),('3','移除遮挡后 · 深度更新',3)]):
    data = np.load(out/f'test-{name}.npz')
    mask = data['mask']
    rows.append((data['drops'],data['pair']))
    x = 26+414*k
    d.text((x,95),title,font=mid,fill=teal if k==2 else ink)
    base.paste(Image.open(out/f'rgb{frame}.png'),(x,126))
    arr = np.where(mask[:,:,None],np.array([60,133,132]),np.array([28,46,66])).astype('uint8')
    base.paste(Image.fromarray(arr),(x,352))
    d.text((x,584),'落球测试  ·  四处独立高度轨迹',font=small,fill=muted)
    for i,(tag,u,v) in enumerate([('真洞',92,136),('原球位',234,130),('原杯位',282,70),('旧桌面',150,162)]):
        a,b = x+u,352+v
        d.ellipse((a-5,b-5,a+5,b+5),fill=orange if i==0 else ink)
        d.text((a+7,b-9),tag,font=small,fill=ink)
        cx = x+46+95*i
        d.text((cx,704),tag,font=small,fill=muted,anchor='mm')
        if mask[v,u]:
            d.line((cx-35,666,cx+35,666),fill=teal,width=3)
    d.text((x,733),'双球测试  ·  侧视',font=small,fill=muted)
    for j in range(380):
        if mask[130,190+int(j/4)]:
            d.point((x+j,797),fill=teal)
            d.point((x+j,798),fill=teal)

def dot(draw,x,y,r,color):
    draw.ellipse((x-r,y-r,x+r,y+r),fill=color)

proc = subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-s','1260x846','-pix_fmt','rgb24',
                         '-r','30','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','14',
                         '-movflags','+faststart',str(out/'support.mp4')],stdin=subprocess.PIPE)
for f in range(151):
    t = min(500,max(0,(f-12)*4))
    page = base.copy()
    d = ImageDraw.Draw(page)
    d.text((1230,22),f'MuJoCo     {t:03d} ms',font=mid,fill=teal,anchor='ra')
    for k,(drops,pair) in enumerate(rows):
        x = 26+414*k
        for i,(_,_,z) in enumerate(drops[t,[2,0,1,3]]):
            y = 666-(z-.72)*184
            if y<689:
                dot(d,x+46+95*i,y,5,orange if i==0 else ink)
        for i,(a,_,z) in enumerate(pair[t]):
            y = 797-(z-.72)*800
            if y<819:
                dot(d,x+a*800,y,24,blue if i==0 else orange)
    proc.stdin.write(page.tobytes())
    if f==102:
        page.save(out/'support.png')
proc.stdin.close()
assert proc.wait()==0
