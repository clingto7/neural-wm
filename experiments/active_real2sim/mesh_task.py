"""M1.4b. Fit, freeze and evaluate with generated visual meshes."""
from pathlib import Path
import sys
from mesh_asset import build
from reconstructed_task import goals
from multi_push import execute, plan, summary


if __name__=="__main__":
    stage,raw,source,root = sys.argv[1:]
    raw,source,root = Path(raw),Path(source),Path(root)
    if stage=="build":
        root.mkdir(exist_ok=False)
        for i in ("0","1"):
            build(raw/i,root/i)
        goals(source,root)
    elif stage=="plan":
        plan(root,source,mesh=True)
    elif stage=="execute":
        execute(root,source)
    elif stage=="feedback":
        from continuous_push import run, summary as feedback_summary
        run(source,root/"feedback",mesh_root=root)
        feedback_summary(root/"feedback")
    elif stage=="summary":
        summary(root)
    else:
        raise ValueError(stage)
