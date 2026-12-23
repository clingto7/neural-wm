"""Developer launcher with a private station pipe and post-run scoring."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from m33 import load_clip
from m4_fit import score, Replay, metadata
from m4_probe import explore, save, starts
from target_client import TargetClient


def main(args):
    out = args.out.resolve()
    out.mkdir()
    t = perf_counter()
    cmd = [sys.executable,'-B',str(Path(__file__).with_name('m24_life_demo.py').resolve()),
           'serve','--m4','--realtime','--panda',str(args.panda.resolve()),'--profile','B',
           '--seed','22','--budget-s','16','--audit',str(out/'audit')]
    with subprocess.Popen(cmd, cwd=out, stdin=-1, stdout=-1, text=True) as station:
        try:
            models = explore(TargetClient(station.stdout,station.stdin),args.panda,out,fixed=args.fixed)
        finally:
            station.stdin.close()
        if station.wait(timeout=15):
            raise RuntimeError('station failed')
    clip = load_clip(args.held)
    replay = Replay(models[0])
    result = dict(held=metadata(args.held,clip), exploration_wall_s=perf_counter()-t)
    for label, group in [('initial',starts(models[0]['world'])),('joint',models)]:
        result[label] = [score(m,replay,clip) for m in group]
    save(out/'evaluation.json',result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('panda','held','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--fixed', action='store_true', help='use the preset 42 mm second stroke')
    main(p.parse_args())
