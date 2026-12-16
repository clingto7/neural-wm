"""Local motion sensitivity gate. Inputs are predicted poses and their derivatives only."""
import sys,json
from pathlib import Path
from scipy.optimize import lsq_linear
import numpy as np
from spin_probe import dynamics,jnp,SHOTS

NAMES = ['b','mu','g','stiffness','mass']


def gate(q,j,p,n):
    # World displacements of rigid landmarks normalized to a 10% parameter perturbation.
    w,x,y,z = q[:n,3:].T
    # In-plane experiment rotates about y. y angular displacement at the rim.
    angular = 2*(w[:,None]*j[:n,5,:]-y[:,None]*j[:n,3,:])
    signal = np.concatenate([j[:n,:3,:],.0865*angular[:,None,:]],axis=1)
    mat = signal.reshape(-1,5)*(.1*p*1000)/np.sqrt(n)
    strength = np.linalg.norm(mat,axis=0)
    independent = []
    for i in range(5):
        a = np.delete(mat,i,axis=1)
        projection = a@lsq_linear(a,mat[:,i],bounds=(-1.,1.)).x
        independent.append(float(np.linalg.norm(mat[:,i]-projection)))
    # Keep one representative for near-collinear columns instead of dropping both.
    residual = mat.copy()
    chosen = []
    for _ in NAMES:
        size = np.linalg.norm(residual,axis=0)
        idx = int(size.argmax())
        if size[idx]<.5:
            break
        chosen.append(NAMES[idx])
        basis = residual[:,idx]/size[idx]
        residual -= np.outer(basis,basis@residual)
    return dict(representatives=chosen,rms_mm=strength.tolist(),unique_mm=independent,
                active=[k for k,t in zip(NAMES,independent) if t>=.5])


if __name__=='__main__':
    out = Path(sys.argv[1])
    sim,diff = dynamics()
    p = np.array([110.,.006,9.81,40000.,.18])
    logs = {}
    for case in ('train','roll'):
        j,q = map(np.asarray,diff(jnp.array(p),*SHOTS[case][:2]))
        logs[case] = {n:gate(q,j,p,n) for n in (7,15,31)}
    print(logs)
    (out/'sensitivity.json').write_text(json.dumps(logs,indent=2))
