"""Presentation only. Use system Python on macOS after replay.py."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

root = Path(sys.argv[1])
scores = json.loads((root/'scores.json').read_text())
big,mid,small = [ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',n)
                 for n in (28,21,17)]
white,green,dim = '#f2f5fa','#63e4ca','#adbdcf'


def image(rgb):
    return Image.fromarray((np.clip(rgb,0,1)*255).round().astype('uint8'))


def canvas(size, title):
    page = Image.new('RGB',size,'#0e1929')
    pen = ImageDraw.Draw(page)
    pen.text((20,18),title,font=big,fill=white)
    return page,pen


def video():
    data = np.load(root/'reverse_view.npz')
    score = scores['physics']['reverse']
    proc = subprocess.Popen(['ffmpeg','-n','-v','error','-f','rawvideo','-s','1200x392',
                             '-pix_fmt','rgb24','-r','8','-i','-','-pix_fmt','yuv420p',
                             '-crf','15',str(root/'reverse.mp4')],stdin=subprocess.PIPE)
    for t in range(31):
        page,pen = canvas((1200,392),'6A    校准后换方向施加冲量')
        pen.text((1044,23),f'帧 {t:02d} / 30',font=mid,fill=green)
        for j,(key,label) in enumerate([('reference','参考视频'),('initial','初始物性'),('fitted','校准物性')]):
            x=16+392*j
            if j:
                label += f"    轨迹 RMSE  {score[key]:.2f} cm"
            pen.text((x,72),label,font=mid,fill=green if j==2 else white)
            page.paste(image(data[key][t]).resize((384,216)),(x,112))
        pen.text((16,350),'两次推演使用相同的已校准颜色。物理参数从正向冲量学习，反向冲量仅用于评估。',font=small,fill=dim)
        proc.stdin.write(page.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError('ffmpeg failed')


def comparison():
    src = root/'cases/translation'
    with np.load(src/'truth-multi.npz') as data:
        labels = data['labels']
        q = data['poses'][0]
    with np.load(src/'multi.npz') as data:
        x = data['xyz_m']
    with np.load(root/'motion/translation/free.npz') as data:
        ids = data['keep'][labels[data['keep']]>0]
    data = np.load(root/'motion_view.npz')
    page,pen = canvas((1250,788),'6B    单视角拟合后，换一个视角看运动')
    pen.text((950,25),'匀速平移    /    第 12 帧',font=mid,fill=dim)
    for j,(key,label) in enumerate([('reference','参考'),('free','逐帧自由位移'),('smooth','局部一致速度'),('slots','软归属 + 两组平移')]):
        left=110+284*j
        pen.text((left,76),label,font=mid,fill=white)
        for v,(u,y) in enumerate([(40,15),(50,15)]):
            patch=image(data[f'{key}{v}']).crop((u-17,y-11,u+17,y+11))
            page.paste(patch.resize((272,176)),(left,115+v*193))
        top=502
        pen.rectangle((left,top,left+271,top+172),fill='#192b40')
        center = q[12,:3]
        final = x[ids]+center-q[0,:3]
        if j:
            with np.load(root/f'motion/translation/{key}.npz') as f:
                final = x[ids]+f['dx'][-1,labels[f['keep']]>0]
        u,v=((final-center)[:,[0,1]]*[265,-265]+[153,86]).T
        pen.ellipse((left+121,top+54,left+185,top+118),outline=dim,width=1)
        for a,b in zip(u,v):
            if 2<a<269 and 2<b<170:
                pen.ellipse((left+a-2,top+b-2,left+a+2,top+b+2),fill=green)
        if j:
            score=scores['motion']['translation'][key]
            pen.text((left,688),f"三维 RMSE   {score['cm']:.2f} cm",font=mid,fill=white)
        for idx,text in enumerate(['训练视角','其他视角','俯视点集']):
            if not j:
                pen.text((15,195+idx*193),text,font=small,fill=dim)
    pen.text((18,748),'上两排为局部放大。下排仅显示参考物体上的高斯，灰圈为真实位置。三维误差覆盖全部五个采样时刻。',font=small,fill=dim)
    page.save(root/'motion.png')


if __name__ == '__main__':
    comparison()
    video()
