"""Private, after paired evaluation. Display the real recorded sensor packets."""
import argparse
import json
from pathlib import Path
from PIL import Image,ImageDraw
from developer_preview import title,BG,LIVE,MODEL,MUTED
from target_client import decode_camera


def observations(path):
    frames=[]
    ends=[]
    with (path/'trace').open() as stream:
        exploring=True
        for row in map(json.loads,stream):
            e,d=row['event'],row['data']
            if e=='request' and d['op']=='end_exploration':
                exploring=False
            if e=='request' and d['op']=='end_attempt':
                ends.append(frame)
            if e=='reply' and 'top' in d:
                frame=d['top']
            if e=='reply' and exploring and 'samples' in d:
                frames.extend(d['samples']['top'])
    if len(ends)!=2:
        raise ValueError('incomplete deployments')
    return [min(frames,key=lambda f:abs(t-f['time_s'])) for t in (10.4,11.1,14.5)]+ends


def comparison(root,seed):
    data=json.loads((root/f'pair{seed}.json').read_text())
    out=Image.new('RGB',(1400,1030),BG)
    title(out,32,28,f'Gaussian probe selection    /    seed {seed}',33)
    projected='min_mask_distance' in data['active']['ranking']['candidates'][0]
    subtitle=('Smallest pairwise projected silhouette distance after retraction, %' if projected
              else 'Predicted motion disagreement across three physical hypotheses, in mm')
    title(out,32,82,subtitle,21,MUTED)
    draw=ImageDraw.Draw(out)
    rank=data['active']['ranking']
    for i,c in enumerate(sorted(rank['candidates'],key=lambda x:x['xy'][1])):
        x=34+i*194
        color=LIVE if c==rank['candidates'][rank['winner']] else MODEL if c==rank['candidates'][0] else MUTED
        score=c['min_mask_distance'] if projected else c['score_m']
        if score is None:
            title(out,x,193,'Off screen',18,color)
            continue
        length=min(170,(170 if projected else 3000)*score)
        title(out,x,128,f"y = {1000*c['xy'][1]:.0f} mm",18,color)
        draw.rectangle((x,167,x+length,178),fill=color)
        title(out,x,193,f"{(100 if projected else 1000)*score:.1f}",20,color)
    for j,key in enumerate(('fixed','active')):
        y=248+j*367
        entry=data[key]
        target=entry['ranking']['candidates'][entry['selected']]['xy'][1]
        title(out,32,y,f"{key.upper()}     /     second sweep at y = {target*1000:.0f} mm",23,LIVE if j else MODEL)
        for i,frame in enumerate(observations(root/f'{key}{seed}')):
            x=32+269*i
            rgb,_=decode_camera(frame)
            out.paste(Image.fromarray(rgb).resize((255,255)),(x,y+41))
            if i<3:
                label=f"Explore   {frame['time_s']:.1f} s"
            else:
                label=f"Task {i-2}    IoU {entry['scores'][i-3]:.1%}"
            title(out,x,y+308,label,19)
    title(out,32,977,'Top camera    /    the task is revealed after exploration. Scores are computed offline.',19,MUTED)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('seed',type=int)
    args=p.parse_args()
    comparison(args.root,args.seed).save(args.root/f'pair{args.seed}.png')
