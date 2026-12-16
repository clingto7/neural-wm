"""Offline evaluation only. Never imported by the calibrator."""
from pathlib import Path
import json,sys,subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from spin_cases import SHOTS
from room_cases import TARGET,W,H,N,FPS
sys.path.insert(0,str(Path.home()/'ws/interactive-gs'))
from scene import camera

labels = ['Blender  参考','初始世界','A   仅物性','B   仅外观','C   先物性后外观','D   同步更新']
font = ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',17)


def video(path):
    raw = subprocess.check_output(['ffmpeg','-loglevel','error','-i',str(path),'-pix_fmt','rgb24','-f','rawvideo','-'])
    return np.frombuffer(raw,np.uint8).reshape(N,H,W,3)


def errors(q,ref,pred,target,eye):
    V,K = camera(eye,TARGET,W,H)
    uvz = (ref[:,:3]@V[:3,:3].T+V[:3,3])@K.T
    y,x = np.ogrid[:H,:W]
    masks = np.stack([((x+.5-u/z)**2+(y+.5-v/z)**2)<(.0865*K[0,0]/z)**2 for u,v,z in uvz])
    d = q[:,:3]-ref[:,:3]
    rms = lambda t:float(np.sqrt(np.mean(np.sum(t**2,axis=1))))
    dot = (q[:,3:]*ref[:,3:]).sum(1)
    dot /= np.linalg.norm(q[:,3:],axis=1)*np.linalg.norm(ref[:,3:],axis=1)
    angle = np.degrees(2*np.arccos(np.clip(abs(dot),0,1)))
    err = np.abs(pred.astype(float)-target)
    return dict(cm=100*rms(d),speed=rms(np.diff(d,axis=0)*FPS),degrees=float(angle.mean()),
                ball_mae=float(err[masks].mean()),early_mae=float(err[:7][masks[:7]].mean()),
                whole_mae=float(err.mean()),pixels=int(masks.sum()))


def compare(case,clips,out):
    frames = []
    for i in range(N):
        img = Image.new('RGB',(3*W,2*(H+32)),'#122233')
        draw = ImageDraw.Draw(img)
        for k,clip in enumerate(clips):
            x,y = k%3*W,k//3*(H+32)
            draw.text((x+12,y+6),labels[k],font=font,fill='#98ebd1' if k>=4 else 'white')
            img.paste(Image.fromarray(clip[i]),(x,y+32))
        if i==17:
            img.save(out/(case+'-17.png'))
        frames.append(img.tobytes())
    subprocess.run(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',
        f'{img.width}x{img.height}','-r','10','-i','-','-c:v','libx264','-pix_fmt','yuv420p',
        '-crf','12','-movflags','+faststart',str(out/(case+'-grid.mp4'))],input=b''.join(frames),check=True)


def main(out):
    table = {}
    for case,(_,_,eye) in SHOTS.items():
        ref = np.asarray(json.loads((out/(case+'.json')).read_text()))
        target = video(out/(case+'.mp4'))
        clips = [target]
        table[case] = {}
        for mode in ('initial','A','B','C','D'):
            pred = video(out/(case+'-'+mode+'.mp4'))
            q = np.load(out/(case+'-'+mode+'.npy'))
            table[case][mode] = errors(q,ref,pred,target,eye)
            clips.append(pred)
        compare(case,clips,out)
    (out/'results.json').write_text(json.dumps(table,indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]))
