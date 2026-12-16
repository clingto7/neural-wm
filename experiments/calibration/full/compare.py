"""Generate a slowed comparison from frozen evaluation clips on the Mac."""
from pathlib import Path
import json,sys,subprocess
import numpy as np
from PIL import Image,ImageFont,ImageDraw

root=Path(sys.argv[1])
metrics=json.loads((root/'evaluation.json').read_text())
font=lambda n:ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',n)
big,small=font(22),font(16)
cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1200x560','-r','10','-i','-',
     '-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(root/'compare.mp4')]
proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
for key,title in [('train','训练 · 高抛'),('slow','留出 · 低抛'),('side','留出 · 低抛侧视'),('roll','留出 · 滑滚')]:
    frames=np.load(root/(key+'.npz'))['frames']
    for i,frame in enumerate(frames):
        im=Image.new('RGB',(1200,560),'#101e27')
        draw=ImageDraw.Draw(im)
        for k,name in enumerate(['参考视频','初始世界','更新几何','校准接触','更新外观']):
            x,y=12+396*(k%3),8+276*(k//3)
            draw.text((x,y),name,font=big,fill='#90edcb' if k in [0,4] else 'white')
            if k:
                m=metrics[key][['initial','geometry','physics','final'][k-1]]
                draw.text((x+143,y+5),f"轨迹 {m['cm']:.2f} cm    球区 {m['ball_mae']:.1f}",font=small,fill='#b9ccdc')
            im.paste(Image.fromarray(frame[:,384*k:384*(k+1)]),(x,y+36))
        draw.text((824,332),title,font=big,fill='#90edcb')
        draw.multiline_text((824,387),f"05G   /   A800   ·   gsplat     {i:02d} / 30\n三分之一速播放    {i/30:.2f} s\n轨迹为整段位置 RMSE\n球区为参考投影内 RGB MAE（0–255）",font=small,spacing=10,fill='#b9ccdc')
        proc.stdin.write(im.tobytes())
        if i==17:im.save(root/(key+'.jpg'),quality=94)
proc.stdin.close()
if proc.wait():raise RuntimeError('ffmpeg failed')
