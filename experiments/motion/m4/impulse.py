"""Observability diagnostic only. At t=0 apply +x COM impulse J=0.09 N s
from rest via v=J/m; compare imposed 0.5 m/s. No mass fitting here."""
from bank import j, jax, roll, anchors, N
p,_,_ = anchors(4100,N)
for impulse in (False,True):
    def trajectory(m):
        v = .09/m if impulse else j.full((N,),.5)
        return roll(p.at[:,4].set(m),j.full((N,),.32),v)[:,:7,:3]
    q,dq = jax.jvp(trajectory,(p[:,4],),(.1*p[:,4],))
    mm = j.linalg.norm(dq[:,-1],axis=1)*1000
    print('impulse' if impulse else 'velocity','frame 6, 10% mass sensitivity (mm)',float(mm.min()),float(mm.mean()),float(mm.max()))
    assert bool(j.all(mm>1)) if impulse else bool(j.all(mm<1e-6))
