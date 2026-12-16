"""Render held-out comparisons from saved RGB predictions and Cycles frames."""
from pathlib import Path
import sys,subprocess
from PIL import Image,ImageDraw,ImageFont
import numpy as np
root=Path(sys.argv[1])
ink='#142e40'
def text(im,x,y,s,size=21,color=ink):
    font=ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',size)
    ImageDraw.Draw(im).text((x,y),s,font=font,fill=color)
def frame(title,d,i):
    im=Image.new('RGB',(1220,860),'#f8f6f0')
    text(im,24,19,title,29)
    text(im,936,28,f'第 {i+7:02d} 帧   /   {(i+7)*25} ms',19)
    for j,(key,label) in enumerate([('reference','Blender 参考'),('solid','初始实心代理'),
                                    ('depth_fit','观测深度 + 反弹校准'),('joint','几何与反弹联合校准')]):
        x=16+300*j
        text(im,x,77,label,21,'#087462' if j==3 else ink)
        for k in range(2):
            patch=Image.fromarray(d[key][k,i]).resize((288,352),Image.Resampling.LANCZOS)
            im.paste(patch,(x,113+k*361))
    text(im,17,838,'上排为高机位，下排为低机位。两个机位均未使用实例掩码。',16)
    return im

with subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1220x860',
                       '-r','10','-i','-','-pix_fmt','yuv420p','-c:v','libx264','-crf','16','-movflags','+faststart',
                       str(root/'replay.mp4')],stdin=subprocess.PIPE) as proc:
    for kind,j,title in [('open',6,'空心杯   /   新落点'),('open',15,'追加测试   /   高估反弹高度'),
                         ('solid',2,'原场景   /   咖啡面支撑'),('open',8,'桌面   /   校准后误差上升'),
                         ('open',9,'擦杯沿   /   未能预测横向弹出')]:
        with np.load(root/kind/str(j)/'comparison.npz') as data:
            d={key:data[key] for key in ['reference','solid','depth_fit','joint']}
        for i in range(18):
            im=frame(title,d,i)
            proc.stdin.write(im.tobytes()*(7 if i in (0,17) else 1))
            if i==5 and j==6:
                im.save(root/'inside.png')
            if i==10 and j==9:
                im.save(root/'rim.png')
    proc.stdin.close()
    assert proc.wait()==0
