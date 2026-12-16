"""Offline cross-engine replay. Row colors distinguish estimated bodies only."""
import sys,json,subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont

root = Path(sys.argv[1])/'test-mj'
data = json.loads((root/'results.json').read_text())
demo = np.load(root/'example.npz')
ink = '#172d3d'
colors = ['#197f78','#e19537']
def frame(i):
    im = Image.new('RGB',(1160,660),'#f8f6f0')
    draw = ImageDraw.Draw(im)
    def text(x,y,s,size=19,color=ink):
        font = ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',size)
        draw.text((x,y),s,font=font,fill=color)
    text(32,22,'只给一个新冲量，模型能预测哪部分会动吗？',30)
    text(32,76,'MuJoCo 参考世界   /   双块样例 01   /   第 %02d 帧   /   %.2f s'%(i,i*.04))
    for j,(k,title) in enumerate([(2,'向外推开右块'),(0,'向内推挤两块')]):
        x = 304+432*j
        point,impulse = data['private']['actions'][k]
        text(x,134,title,22)
        text(x,170,f'x = {point*100:.1f} cm     J = {impulse:+.3f} N·s',17)
        for row,(key,label) in enumerate([('reference','参考运动'),('properties','只学物性'),('structure','只学结构'),('joint','结构和物性联合优化')]):
            y = 224+row*92
            if j==0:
                text(32,y+13,label,21)
            p = 'private' if key=='reference' else key
            c = data[p]['params'][1][2]
            split = data[p]['split'][1]
            d = demo[key][k,i]
            def px(m):
                return round(x+183+m*1160)
            draw.rectangle((x,y-6,x+386,y+56),fill='#e8e8e0')
            draw.rectangle((px(-.1),y+1,px(.1),y+49),outline='#a7aaa6',width=2)
            for n,(a,b) in enumerate([(-.1,c),(c,.1)] if split else [(-.1,.1)]):
                draw.rectangle((px(a+d[n]),y+4,px(b+d[n])-1,y+46),fill=colors[n] if split else '#61778b')
            draw.polygon([(px(point)-5,y-6),(px(point)+5,y-6),(px(point),y+2)],fill=ink)
    text(32,606,'细框标记初始范围，三角标记施力位置。颜色仅用于展示各自的刚体划分。',18)
    return im

with subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1160x660',
                       '-r','10','-i','-','-pix_fmt','yuv420p','-c:v','libx264','-movflags','+faststart',
                       str(root/'prediction.mp4')],stdin=subprocess.PIPE) as proc:
    for i in range(16):
        im = frame(i)
        proc.stdin.write(im.tobytes()*(12 if i in (0,15) else 2))
    proc.stdin.close()
    assert proc.wait()==0
im.save(root/'prediction.png')
