"""Private, after execution only. Compare developer runs and held-out renders."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from acceptance_video import font,BG,WHITE,LIVE,MUTED,MODEL
from target_client import decode_camera
from m33 import load_clip


def title(im,x,y,s,size=21,color=WHITE):
    ImageDraw.Draw(im).text((x,y),s,font=font(size,True),fill=color,anchor='lt')


def outcomes(path):
    report=json.loads((path/'evaluation').read_text())
    rows=[]
    active=None
    with (path/'trace').open() as stream:
        for row in map(json.loads,stream):
            e,d=row['event'],row['data']
            if e=='reply' and 'top' in d:
                frame=decode_camera(d['top'])[0]
            elif e=='plan':
                active=[frame]
            elif e=='feedback':
                active.append(frame)
            elif e=='request' and d['op']=='end_attempt':
                rows.append([*active,frame])
                active=None
    if len(rows)!=2 or len(report['attempts'])!=2 or any(len(r)!=3 for r in rows):
        raise ValueError('incomplete trial')
    im=Image.new('RGB',(1160,936),BG)
    title(im,28,26,'Push to pose    /    simulated Panda',31)
    for i,desc in enumerate(('Before contact','Mid-push observation','After retraction')):
        title(im,28+376*i,89,desc,21,LIVE)
    for j,(frames,attempt) in enumerate(zip(rows,report['attempts'])):
        y=128+403*j
        for i,rgb in enumerate(frames):
            im.paste(Image.fromarray(rgb).resize((346,346)),(28+376*i,y))
        title(im,28,y+357,f"Deployment {j+1}     /     {attempt['time_s']:.1f} s")
        label="PASS" if attempt['success'] else "FAIL"
        title(im,780,y+357,f"IoU   {attempt['score']:.1%}     {label}",21,LIVE if attempt['success'] else MODEL)
    return im


def renders(log,assets):
    clip=load_clip(log)
    im=Image.new('RGB',(1260,158+(len(assets)+1)*290),BG)
    title(im,26,26,'Held-out push    /    same measured tool motion',31)
    title(im,26,79,'Top camera    /    RGB',22,LIVE)
    for j,(name,arr) in enumerate([('',None),*assets]):
        if arr is not None:
            data=np.load(arr)
            np.testing.assert_array_equal(data['indices'],clip['frame_ids'])
            np.testing.assert_allclose(data['time_s'],clip['times'])
            title(im,26,79+j*290,name,22,LIVE)
        for k,i in enumerate((0,5,8,10,15)):
            x=26+k*244
            rgb=decode_camera(clip['frames'][i])[0] if arr is None else data['rgb'][i]
            im.paste(Image.fromarray(rgb).resize((230,230)),(x,116+j*290))
            if not j:
                title(im,x,im.height-53,f"{clip['times'][i]:.1f} s",20,MUTED)
    return im


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--run',type=Path)
    p.add_argument('--held',type=Path)
    p.add_argument('--render',nargs=2,action='append')
    args=p.parse_args()
    im=outcomes(args.run) if args.run else renders(args.held,args.render)
    im.save(args.out)
