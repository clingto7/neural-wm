"""Bounded visual updates using only the supplied training segment."""
from time import perf_counter
import numpy as np
import torch

from m32 import update, validate
from m33 import clip_loss

PLANAR = dict(com_x=.002, com_y=.002, table_friction=.04, tool_friction=.04)
EXTRA = ('mass','Izz','tool_restitution')


def fit(world, belief, clip, *, steps=5, solver="impulse", renderer="soft", weights=(1.,625.)):
    start = perf_counter()
    validate(belief)
    initial = belief["values"]
    scales = dict(PLANAR)
    if solver=="impulse":
        scales.update(mass=.05*initial['mass'],Izz=.05*initial['Izz'],tool_restitution=.02)
    names = belief['opened']
    if not names or set(names)-scales.keys() or not 1<=steps<=32 or not any(weights):
        raise ValueError('unsupported parameters, loss or step budget')
    # Normalized projected gradient; halve the trust radius on a rejected trial.
    best = None
    history = []
    candidate = belief
    radius = 1.
    for i in range(steps+1):
        active = {k:torch.tensor(candidate['values'][k],dtype=torch.float64,requires_grad=True) for k in names}
        loss, poses, parts = clip_loss(world,clip,dict(candidate['values'],**active),
                                       weights=weights,solver=solver,renderer=renderer)
        if not any(c['foreground'] for c in parts['counts']):
            raise ValueError('no valid foreground')
        if not torch.isfinite(loss) or not torch.isfinite(poses).all():
            raise ValueError('nonfinite simulation')
        gradients = torch.autograd.grad(loss,tuple(active.values()))
        g = np.array([float(v)*scales[k] for k,v in zip(names,gradients)])
        if not np.isfinite(g).all():
            raise ValueError('nonfinite gradient')
        score = loss.item()
        accepted = best is None or score < best[0]-1e-10
        history.append(dict(objective=score,mask=parts['mask'].item(),depth_m2=parts['depth_m2'].item(),
                            gradient={k:v.item() for k,v in zip(names,gradients)},
                            parameters={k:v.item() for k,v in active.items()},accepted=accepted,radius=radius))
        if 'rgb' in parts:
            history[-1]['rgb']=parts['rgb'].item()
        if accepted:
            best = score, candidate, poses.detach(), g, i
        else:
            radius *= .5
        norm = abs(best[3]).max()
        if norm<1e-10 or i==steps:
            break
        for _ in range(12):
            changes = {k:float(np.clip(best[1]['values'][k]-radius*scales[k]*x/norm,*belief['bounds'][k]))
                       for k,x in zip(names,best[3])}
            try:
                candidate = update(best[1],changes)
                break
            except ValueError:
                radius *= .5
        else:
            break
    return best[1], best[2], dict(history=history,selected_step=best[4],solver=solver,
                                 weights=weights,renderer=renderer,fit_s=perf_counter()-start)
