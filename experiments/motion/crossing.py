"""Two independent sliding discs, orthographic 200 px/m, 30 Hz, t=0..1 s.
A passes behind B on another plane. Fixed stripe appears in reference only.
No masks, correspondences, or tracks enter the objective.
"""
import sys
from motion import j, jax, np, X, disc, objective, features, adam, route, MODES

T = j.arange(31)/30
BG = j.array([.78,.78,.78])


def positions(mu,speed):
    t = j.minimum(T,speed/(9.81*mu[:,None]))
    dist = speed*t-4.905*mu[:,None]*t*t
    return j.array([[54.],[330.]])+j.array([[200.],[-200.]])*dist


def render(p,speed):
    x = positions(p[:2],speed)
    frame = BG
    for i in range(2):
        a = disc(x[i],j.full_like(T,108.),j.full_like(T,p[i+2]))
        frame = frame+a*(p[4+3*i:7+3*i]-frame)
    return frame


def losses(p,ref,target):
    pred = render(p,1.56)
    d = pred-ref
    centered = 1000*j.mean((d-d.mean(0))**2)
    return j.append(objective(pred,ref,target),centered)


grad = jax.jit(jax.jacrev(losses))


def fit(p,mode,ref):
    target = features(ref)
    lr = np.array([.004]*2+[.4]*2+[.025]*6)
    m = v = 0.
    for i in range(1,61):
        gradients = np.asarray(grad(p,ref,target))
        rgb,motion,centered = gradients
        if mode == 'center':
            g = centered
        elif mode == 'center_split':
            g = np.r_[centered[:2],rgb[2:]]
        elif mode == 'motion_only':
            g = motion
        else:
            g = route(gradients[:2],mode,2,2)
        p,m,v = adam(p,g,m,v,i,lr*(1 if i<=40 else .2),
                     [.005]*2+[9]*2+[0]*6,[.15]*2+[27]*2+[1]*6)
    assert np.isfinite(p).all()
    return p


def main():
    truth = j.array([.045,.095,16,19,.2,.4,.88,.9,.28,.13])
    clean = render(truth,1.56)
    seeds = [[.115,.025],[.025,.125],[.08,.065],[.115,.125]]
    control = '--control' in sys.argv
    speed = 1.12 if control else 1.27
    modes = ['rgb','center','center_split','motion_only','split','radius'] if control else MODES
    print('held speed',speed)
    for case,ref in [('clean',clean),('stripe',j.where((abs(X-200)<34)[...,None],.4,clean)),
                     ('dim',.7*clean)]:
        for mode in modes:
            fits = []
            for mu in seeds:
                p = np.array(mu+[20.,15.,.8,.34,.2,.25,.42,.8])
                fits.append(fit(p,mode,ref))
            # Independent intervention with different speed. Score only.
            err = np.array([positions(p[:2],speed)-positions(truth[:2],speed) for p in fits])
            rmse = np.sqrt((err**2).mean((1,2)))/2
            print(case,mode,'cm',rmse.round(3),'mean',round(rmse.mean(),3),
                  'size MAE px',round(np.abs(np.array(fits)[:,2:4]-np.array(truth[2:4])).mean(),2),
                  'color MAE',round(np.abs(np.array(fits)[:,4:]-np.array(truth[4:])).mean(),3))


if __name__ == '__main__':
    main()
