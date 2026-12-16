"""An impulse is applied at a world point. No object index in the action."""
import numpy as np
import mujoco as mj


def simulate(floor,boxes,point,impulse,density=400.,friction=.25):
    def vec(x):
        return ' '.join(map(str,x))
    bodies = ''.join(f'<body pos="{vec(b[:3])}"><freejoint/><geom type="box" '
                     f'size="{vec(b[3:])}" density="{density}"/></body>' for b in boxes)
    model = mj.MjModel.from_xml_string(
        '<mujoco><option timestep=".001" iterations="40"/>'
        f'<default><geom friction="{friction} .001 .001" solref=".005 1"/></default>'
        f'<worldbody><geom type="plane" size="0 0 .01" pos="0 0 {floor}"/>'
        f'{bodies}</worldbody></mujoco>')
    data = mj.MjData(model)
    mj.mj_forward(model,data)
    hit = np.where((np.abs(boxes[:,:3]-point)<=boxes[:,3:]+1e-8).all(axis=1))[0]
    if len(hit)!=1:
        raise ValueError(f'Impulse must hit exactly one proxy, got {len(hit)}')
    mj.mj_applyFT(model,data,np.array(impulse)/model.opt.timestep,np.zeros(3),
                  np.asarray(point),int(hit[0])+1,data.qfrc_applied)
    trace = []
    depth = 0.
    for i in range(601):
        if i%10==0:
            mj.mj_forward(model,data)
            trace.append(np.column_stack((data.xpos[1:],data.xmat[1:])))
        if data.ncon:
            depth = max(depth,-data.contact.dist.min())
        if i==600:
            break
        mj.mj_step(model,data)
        data.qfrc_applied[:] = 0
    return np.array(trace),float(depth*1000)
