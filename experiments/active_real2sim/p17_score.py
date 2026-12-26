"""Report every A5 perturbation, including non-descent and switching cases."""
import json
from pathlib import Path
import sys
import jax
import jax.numpy as j
import numpy as np

from p17_video import CHANNELS, evidence, loss_function
from p17_grad import STEPS, DIRECTIONS
from p17_window import calibrate
from p17_window_check import load


def assess(root, folder):
    data, video, _ = load(root)
    world = data["saved"]["world"]
    s = calibrate(world, data["rows"]+video, 2800, received=2800)
    folder = Path(folder)
    base = np.load(folder/"base.npz")
    if s.pin != str(base["pin"]):
        raise ValueError("unmatched start")
    rows = evidence(world, video, s, 300)
    loss = loss_function(world, video[0]["top"], rows)
    def score(p):
        return j.cumsum(loss(p), axis=0)/j.arange(1,4)[:,None]
    evaluate = jax.jit(score)
    derivative = jax.jit(lambda p,v:jax.jvp(score,(p,),(v,))[1])
    pose = base["pose"][100::100]
    initial = np.asarray(evaluate(pose))
    print(json.dumps(dict(base=initial.tolist(), channels=CHANNELS,
                          flow_pairs=[len(r[-1]) for r in rows])), flush=True)
    for name in ["render", *DIRECTIONS]:
        if name == "render":
            dp = np.tile([.001,-.002,.0005,0,0,0,.01],(3,1))
        else:
            d = dict(np.load(folder/(name+".npz")))
            np.testing.assert_allclose(d["primal"], base["pose"], atol=1e-10, rtol=0)
            dp = d["tangent"][100::100]
        g = np.asarray(derivative(pose,dp))
        for i,h in enumerate(STEPS):
            if name == "render":
                a,b = pose+h*dp, pose-h*dp
                changes = [0]*3
            else:
                a,b = [d[k+str(i)][100::100] for k in ("plus","minus")]
                diff = d[f"plus{i}_hits"] != d[f"minus{i}_hits"]
                changes = np.cumsum(diff)[99::100].tolist()
            plus, minus = np.asarray(evaluate(a)), np.asarray(evaluate(b))
            fd = (plus-minus)/(2*h)
            delta = np.where(g > 0, minus-initial, plus-initial)
            for k,t in enumerate((100,200,300)):
                for c,key in enumerate(CHANNELS):
                    grad, ref = g[k,c], fd[k,c]
                    if not np.isfinite([grad, ref, delta[k,c]]).all():
                        status = "nonfinite"
                    elif max(abs(grad),abs(ref)) < 1e-10:
                        status = "weak"
                    elif abs(grad-ref) <= .1*max(abs(grad),abs(ref)):
                        status = "agree"
                    else:
                        status = "switch" if changes[k] else "mismatch"
                    print(json.dumps(dict(axis=name, h=h, ms=t, channel=key, ad=grad, fd=ref,
                                          changed=changes[k], status=status, delta=delta[k,c],
                                          descent=bool(grad != 0 and delta[k,c] < 0))))


if __name__ == "__main__":
    assess(*sys.argv[1:])
