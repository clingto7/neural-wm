"""Offline inspection of M34 end poses projected into public acquisition frames."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops

from acceptance_video import font, BG, PANEL, WHITE, MUTED, MODEL, LIVE
from target_client import decode_camera


def overlay(frame, world, pose):
    rgb,_ = decode_camera(frame)
    h,w,_ = rgb.shape
    scale = 2
    mask = Image.new("L",(w*scale,h*scale))
    draw = ImageDraw.Draw(mask)
    camera = np.linalg.inv(frame["world_T_camera"])
    for x,y,_,u,v,z in world["boxes_m"]:
        xy = np.array([[x,y,1],[x,v,1],[u,v,1],[u,y,1]])@np.asarray(pose).T
        points = np.column_stack((xy[:,:2],np.full(4,z+world['origin_m'][2]),np.ones(4)))
        q = (points@camera.T)[:,:3]@np.asarray(frame['K']).T
        if np.any(q[:,2]<=0):
            raise ValueError('geometry behind camera')
        draw.polygon([tuple(p) for p in (q[:,:2]/q[:,2:]*scale)],fill=255)
    edge = ImageChops.subtract(mask.filter(ImageFilter.MaxFilter(5)),mask.filter(ImageFilter.MinFilter(3)))
    image = Image.fromarray(rgb).resize(mask.size)
    image.paste(LIVE,(0,0,*image.size),edge)
    return image.resize((396,396),Image.Resampling.LANCZOS)


def render(trace):
    updates=[]
    with trace.open() as stream:
        for line in stream:
            row=json.loads(line)
            if row["event"]=="reply" and "top" in row["data"]:
                frame=row["data"]["top"]
            if row["event"]=="update":
                updates.append((frame,row["data"]["result"]))
            if len(updates)==2:
                break
    if len(updates)!=2:
        raise ValueError('expected two completed probes')
    out = Image.new("RGB",(1296,1136),BG)
    draw=ImageDraw.Draw(out)
    def label(x,y,t,size=20,color=WHITE,bold=False):
        draw.text((x,y),t,font=font(size,bold),fill=color,anchor="lt")
    label(26,22,"Model replay   /   top camera",34,WHITE,True)
    label(26,72,"RGB   Observed final frame",20,WHITE,True)
    label(378,72,"Outline   Estimated box tops after replay",20,LIVE,True)
    label(883,72,"Loss   Whole probe, lower is better",19,MUTED)
    for i,(frame,result) in enumerate(updates):
        for j,(model,pose,branch) in enumerate(zip(result['models'],result['poses'],result['diagnostics']['branches'])):
            x,y=26+420*j,116+i*506
            draw.rectangle((x,y,x+395,y+486),fill=PANEL)
            label(x+12,y+13,f"Probe {i+1}     H{j+1}     /     {frame['time_s']:.1f} s",20,WHITE,True)
            out.paste(overlay(frame,model['world'],pose),(x,y+44))
            loss=branch['residuals']
            label(x+12,y+453,f"Loss    {loss['before']:.6f}  to  {loss['selected']:.6f}",18,MODEL)
    return out


if __name__=='__main__':
    render(Path(sys.argv[1])).save(sys.argv[2])


def outcomes(trace, report):
    """Separate private results card, generated only after evaluation."""
    out=Image.new("RGB",(1224,944),BG)
    draw=ImageDraw.Draw(out)
    def label(x,y,t,size=20,color=WHITE):
        draw.text((x,y),t,font=font(size,True),fill=color,anchor="lt")
    label(26,22,"Push-T    /    frozen policy trials",32)
    label(768,31,"Offline evaluation     IoU threshold 80%",20,MUTED)
    for i,stage in enumerate(("Before","During sweep","After")):
        label(27+400*i,79,stage,19,LIVE)
    rows=[]
    active=None
    with trace.open() as stream:
        for line in stream:
            event=json.loads(line)
            d=event["data"]
            if event["event"]=="request":
                if d["op"]=="deploy":
                    active=[frame]
                if d["op"]=="end_attempt":
                    rows.append([*active,frame])
                    active=None
            if event["event"]=="reply":
                if "top" in d:
                    frame=d["top"]
                if "samples" in d and active is not None and len(active)==1:
                    if len(d["samples"]["top"])>40:
                        active.append(d["samples"]["top"][17])
    if len(rows)!=2 or any(len(row)!=3 for row in rows):
        raise ValueError("expected two complete sweeps")
    for j,(row,attempt) in enumerate(zip(rows,report["attempts"])):
        y=114+j*412
        for i,packet in enumerate(row):
            x=26+400*i
            rgb,_=decode_camera(packet)
            out.paste(Image.fromarray(rgb).resize((370,370)),(x,y))
        label(26,y+380,f"Attempt {j+1}     /     {attempt['time_s']:.1f} s",18)
        label(826,y+380,f"IoU   {attempt['score']:.1%}     {'PASS' if attempt['success'] else 'FAIL'}",
              19,LIVE if attempt['success'] else MODEL)
    return out
