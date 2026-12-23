"""Local developer regression launcher. The private audit runs after client exit."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def launch(out,seed,initial,route='compact',cache=None,guard=False,lateral=False,active=False):
    if active and route!='gaussian':
        raise ValueError('active probes require Gaussian observations')
    if (route in ('mesh','mesh-depth')) != bool(cache) or (cache and not cache.is_file()):
        raise ValueError("supply a registered surface cache only for mesh")
    if route!='compact':
        import os
        int(os.environ['TRIAL_GPU'])
    if out.exists():
        raise FileExistsError(out)
    ssh=['ssh','-o','ClearAllForwardings=yes','radar']
    base='cd ~/ws/neural-wm-runs/active-real2sim && '
    directory=subprocess.check_output(ssh+[base+'mktemp -d dev.XXXXXX'],text=True).strip()
    print(directory,flush=True)
    station=(base+'cd code/experiments/active_real2sim && MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 '
             'OMP_NUM_THREADS=1 taskset -c 0-1 ~/ws/.venvs/mesh/bin/python -Bu m24_life_demo.py '
             'serve --protocol main --task pose --panda ~/ws/asid/env/robot/inverse_kinematics/franka/panda.xml '
             f'--audit ../../../{directory}/audit.jsonl --profile B --seed {seed} --budget-s 16')
    method=[sys.executable,'-B','developer_trial.py',str(out)]
    method+=['--route',route]
    if cache:
        method+=['--cache',str(cache)]
    if active:
        method.append('--active')
        if active=='projected':
            method.append('projected')
    if lateral:
        method.append('--lateral')
    if guard:
        method.append('--guard')
    if initial:
        method.append('--initial')
    with subprocess.Popen(ssh+[station],stdin=-1,stdout=-1) as proc:
        rc=subprocess.call(method,stdin=proc.stdout,stdout=proc.stdin)
        proc.stdin.close()
        status=proc.wait()
    meta=dict(active=active,lateral=lateral,guard=guard,route=route,directory=directory,seed=seed,initial=initial,client=rc,station=status)
    (out/'run.json').write_text(json.dumps(meta))
    audit=(base+f'f={directory}/audit.jsonl; ~/ws/.venvs/mesh/bin/python -B '
           'code/experiments/active_real2sim/m24_audit.py "$f" '
           '--trusted-sha256 "$(sha256sum "$f"|cut -d" " -f1)"')
    with (out/'evaluation').open('x') as stream:
        subprocess.run(ssh+[audit],stdout=stream,check=True)
    if rc or status:
        raise RuntimeError(meta)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--seed',type=int,default=22)
    choice=parser.add_mutually_exclusive_group()
    choice.add_argument('--guard',action='store_true')
    choice.add_argument('--initial',action='store_true')
    parser.add_argument('--route',choices=['compact','gaussian','mesh','mesh-depth'],default='compact')
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--lateral',action='store_true')
    parser.add_argument('--active',nargs='?',const='motion',choices=['motion','projected'],default=False)
    launch(**vars(parser.parse_args()))
