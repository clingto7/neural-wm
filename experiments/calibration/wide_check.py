"""Metrics after calibration, matching spin_check."""
import json,sys
from pathlib import Path
import numpy as np
import spin_check as check

root = Path(sys.argv[1])
gated = '--gated' in sys.argv
out = root/('gated' if gated else 'wide')
check.labels[:] = ['参考','5C 局部联合 46','五项物性 46','分阶段 92','全局联合 46','全局联合 92']
metrics = {}
for case,(_,_,eye) in check.SHOTS.items():
    ref = np.asarray(json.loads((root/'spin'/(case+'.json')).read_text()))
    clips = [check.video(root/'spin'/(case+'.mp4')),check.video(root/'spin'/(case+'-D.mp4'))]
    row = metrics[case] = {}
    for mode in ('J' if gated else 'PSJK'):
        pred = check.video(out/(case+'-'+mode+'.mp4'))
        q = np.load(out/(case+'-'+mode+'.npy'))
        row[mode] = check.errors(q,ref,pred,clips[0],eye)
        clips.append(pred)
    if not gated:
        check.compare(case,clips,out)
(out/'results.json').write_text(json.dumps(metrics,indent=2))
