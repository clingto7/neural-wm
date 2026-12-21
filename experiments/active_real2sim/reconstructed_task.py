"""Use M1.2's public goals and probe recordings, swap in measured geometry."""
import json
from pathlib import Path
import sys
from multi_push import SHAPES, SIDES, execute, plan, summary, validate


def goals(source,root):
    rows = list(map(json.loads,(source/"plans.jsonl").read_text().splitlines()))
    validate(rows)
    for i,shape in enumerate(SHAPES):
        tasks = next(r["tasks"] for r in rows if r["shape"]==shape)
        public = {s:[t["goal"] for t in tasks if t["side"]==s and t["mode"]=="nominal"]
                  for s in SIDES}
        with (root/str(i)/"goals.json").open("x") as f:
            json.dump(public,f)


if __name__=="__main__":
    stage,source,root = sys.argv[1:]
    source,root = Path(source),Path(root)
    if stage=="goals":
        goals(source,root)
    elif stage=="plan":
        plan(root,source)
    elif stage=="execute":
        execute(root,source)
    elif stage=="summary":
        summary(root)
    else:
        raise ValueError(stage)
