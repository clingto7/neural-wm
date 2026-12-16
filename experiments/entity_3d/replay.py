"""python3 -B replay.py ~/Documents/tmp/neural-wm-a3-v1/test"""
import sys,subprocess
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image,ImageDraw,ImageFont
root=Path(sys.argv[1])
colors=['#e69641','#297c98','#1a937f','#be5661','#745ba7','#637687','#c7629b']
ink='#183449'

@lru_cache(None)
def ball(color):
    y,x=np.mgrid[-18:19,-18:19]/17.
    z=np.sqrt(np.clip(1-x*x-y*y,0,1))
    v=np.maximum(0,-.43*x-.56*y+.7*z)
    c=np.array(list(bytes.fromhex(color[1:])))
    rgb=c*(.48+.65*v[:,:,None])+40*v[:,:,None]**9
    return Image.fromarray(np.uint8(np.dstack((rgb.clip(0,255),255*(z>0)))))

def panel(x,labels,point,t):
    img=Image.new('RGB',(374,400),'#ebf0f3')
    d=ImageDraw.Draw(img)
    def project(p):
        a,b,z=p
        depth=.56*a-.83*b
        return (round(183+930*(.83*a+.56*b)),round(298+260*depth-897*z))
    for i in np.arange(-.4,.41,.05):
        for a,b in [((i,-.4,0),(i,.4,0)),((-.4,i,0),(.4,i,0))]:
            d.line([project(a),project(b)],fill='#d1dce3')
    for a,b,z in x:
        u,v=project((a,b,0))
        d.ellipse((u-13,v-4,u+13,v+4),fill='#bfcfd6')
    order=np.argsort(x@np.array([.56,-.83,.29]))
    for i in order:
        u,v=project(x[i])
        sprite=ball(colors[labels[i]])
        img.paste(sprite,(u-18,v-18),sprite)
    if t==0:
        u,v=project(point)
        d.ellipse((u-20,v-20,u+20,v+20),outline=ink,width=2)
    return img

def frame(case,a,t):
    canvas=Image.new('RGB',(1190,606),'#f9f8f5')
    draw=ImageDraw.Draw(canvas)
    def label(x,y,s,size=21):
        font=ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',size)
        draw.text((x,y),s,font=font,fill=ink)
    label(22,16,'三维刚体归属   /   '+case,29)
    label(980,22,f'{t*20:03d} ms   ·   5× 慢放',17)
    canonical=a['truth']
    for j,(key,name) in enumerate([('ref','参考世界'),('mass','整体假设，校准质量'),('joint','学习归属与质量')]):
        x=19+j*390
        ids=canonical if j==0 else a[key+'_ids']
        order=sorted(set(ids),key=lambda q:-(ids==q).sum())
        used=set()
        remap={}
        for q in order:
            options=list(np.argsort(-np.bincount(canonical[ids==q],minlength=7)))
            color=next(i for i in options if i not in used)
            remap[q]=color
            used.add(color)
        label(x,78,f'{name}  ·  {len(order)} 个刚体')
        p=a[key][0,t-1] if t else a['g'][:,:3]
        canvas.paste(panel(p,[remap[i] for i in ids],a['test'][0,:3],t),(x,117))
    label(22,544,'相同位置施加新冲量，随后自由落地。起始圆圈标出作用点。',18)
    label(22,573,'颜色按各自的刚体划分标注，仅供回放。训练使用与归属无关的固定外观。',17)
    return canvas

with subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1190x606',
                       '-r','10','-i','-','-pix_fmt','yuv420p','-c:v','libx264','-movflags','+faststart',
                       str(root/'replay.mp4')],stdin=subprocess.PIPE) as proc:
    for name,title in [('3102-4','正确恢复四个刚体'),('3101-3','误将三个刚体拆成五个')]:
        with np.load(root/(name+'.npz')) as file:
            a=dict(file)
        for t in range(21):
            im=frame(title,a,t)
            proc.stdin.write(im.tobytes()*(12 if t in [0,20] else 1))
            if t==9:
                im.save(root/(name+'.png'))
    proc.stdin.close()
    assert proc.wait()==0
