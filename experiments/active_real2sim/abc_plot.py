"""Generate a private side-by-side replay card from two finished trials."""
import argparse
from pathlib import Path
from PIL import Image, ImageDraw
from acceptance_overlay import render
from acceptance_video import font,BG,WHITE,MUTED,LIVE


def compare(original,replay):
    cards=[render(original),render(replay)]
    out=Image.new('RGB',(1490,948),BG)
    draw=ImageDraw.Draw(out)
    def label(x,y,t,size,color=WHITE):
        draw.text((x,y),t,font=font(size,True),anchor='lt',fill=color)
    label(30,25,'Two recorded probes   /   model comparison',31)
    label(31,76,'Same observations and measured motion. Colored outlines show the estimated top faces.',21,MUTED)
    for i,desc in enumerate(('Original    /    20 boxes, one update','Revised    /    2 boxes, impulse model, five updates')):
        x=30+i*735
        label(x,126,desc,22,LIVE)
        for j in range(2):
            for k in range(3):
                a,b=26+420*k,160+506*j
                tile=cards[i].crop((a,b,a+396,b+396))
                out.paste(tile.resize((226,226),Image.Resampling.LANCZOS),(x+236*k,218+334*j))
                label(x+236*k,459+334*j,f'Hypothesis {k+1}',18)
            label(x,178+334*j,('Probe 1    /    6.4 s','Probe 2    /    14.6 s')[j],21)
    label(30,865,'Each row uses the same top camera frame. Pose is carried forward between probes.',20,MUTED)
    label(30,903,'These fits reuse the recorded probes. They do not measure performance on new actions.',20,MUTED)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ('original','replay','out'):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    compare(args.original,args.replay).save(args.out)
