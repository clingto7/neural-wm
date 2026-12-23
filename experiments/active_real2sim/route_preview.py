"""Private, after all sessions close. Show final observed images, never simulated forecasts."""
import argparse
import json
from pathlib import Path
from PIL import Image
from developer_preview import title,BG,LIVE,MODEL,MUTED
from target_client import decode_camera
from m34 import digest


def rows(path):
    report=json.loads((path/'evaluation').read_text())
    starts,ends,probes=[],[],[]
    exploring=True
    with (path/'trace').open() as stream:
        for record in map(json.loads,stream):
            event,d=record['event'],record['data']
            if event=='reply' and 'top' in d:
                frame=d['top']
            if event=='request':
                if d['op']=='end_exploration':
                    exploring=False
                elif d['op']=='deploy':
                    starts.append(digest(frame))
                elif d['op']=='end_attempt':
                    ends.append(frame)
            if exploring and event in ('reply','request'):
                probes.append(digest(d))
    if len(ends)!=2 or len(report['attempts'])!=2 or len(starts)!=2:
        raise ValueError('incomplete session')
    return (probes,starts),list(zip(ends,report['attempts']))


def compare(runs):
    im=Image.new('RGB',(42+294*len(runs),823),BG)
    title(im,24,20,'Push to pose    /    final top-camera observations',28)
    title(im,24,62,'Same probe stream and starting images. Pass threshold 80% IoU.',19,MUTED)
    common=None
    for col,(label,path) in enumerate(runs):
        identity,results=rows(path)
        if common is not None and common!=identity:
            raise ValueError('unmatched sensor data')
        common=identity
        x=25+294*col
        title(im,x,104,label,20,LIVE)
        for j,(frame,a) in enumerate(results):
            y=145+j*338
            rgb,_=decode_camera(frame)
            im.paste(Image.fromarray(rgb).resize((275,275)),(x,y))
            title(im,x,y+290,f"#{j+1}     {a['score']:.1%}     {a['time_s']:.1f} s",20,
                  LIVE if a['success'] else MODEL)
    return im


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--run',nargs=2,action='append',required=True)
    a=p.parse_args()
    compare([(n,Path(f)) for n,f in a.run]).save(a.output)
