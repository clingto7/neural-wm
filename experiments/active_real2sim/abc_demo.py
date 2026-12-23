"""Train-only model selection and a separate, read-only evaluation command."""
import argparse
import json
from pathlib import Path
import torch
from m31_world import file_hash
from m32 import snapshot
from m33 import load_clip, clip_loss
from visual_refine import fit, PLANAR, EXTRA


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("fit","score"))
    parser.add_argument("source",type=Path)
    parser.add_argument("clip",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--renderer",choices=("soft","raster","splat"),default="soft")
    parser.add_argument("--solver",choices=("legacy","impulse"),default="impulse")
    parser.add_argument("--steps",type=int,default=5)
    parser.add_argument("--open",nargs="+",choices=[*PLANAR,*EXTRA])
    parser.add_argument("--depth",type=float,default=625.)
    args=parser.parse_args()
    saved=json.loads(args.source.read_text())
    key=file_hash(args.clip)
    torch.set_num_threads(1)
    if args.mode=="score" and key==saved['train']:
        raise ValueError("train/held overlap")
    clip=load_clip(args.clip)
    meta=dict(sha256=key,frames=clip["frame_ids"].tolist(),times=clip["times"].tolist(),
              torch=str(torch.__version__),source=file_hash(args.source))
    if args.mode=="fit":
        b=saved["belief"]
        if args.open:
            b=dict(b,opened=args.open)
        initial=snapshot(saved['world'],b)
        selected,_,info=fit(saved["world"],b,clip,steps=args.steps,solver=args.solver,
                            renderer=args.renderer,weights=(1.,args.depth))
        result=dict(meta=meta,train=key,initial=initial,final=snapshot(saved["world"],selected),**info)
    else:
        result=dict(meta=meta)
        with torch.no_grad():
            for key in ("initial","final"):
                model=saved[key]
                _,poses,parts=clip_loss(model["world"],clip,model["belief"]["values"],
                                        solver=saved["solver"],renderer=saved["renderer"],weights=saved["weights"])
                result[key]=dict(mask=parts["mask"].item(),depth_m2=parts["depth_m2"].item(),
                                 end_pose=poses[-1].tolist())
                if 'rgb' in parts:
                    result[key]['rgb']=parts['rgb'].item()
    with args.output.open('x') as out:
        json.dump(result,out,allow_nan=False)


if __name__=="__main__":
    main()
