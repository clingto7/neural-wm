"""Offline evaluation only. Never imported by fitting scripts."""
import json
import sys
from pathlib import Path
from motion import ROOT, SHOTS, dynamics, np, j

def main():
    sim,_ = dynamics()
    truth = {k:np.asarray(json.loads((ROOT/(k+'.json')).read_text())) for k in SHOTS}
    print('case mode b mu radius_mm | xyz_rmse_cm train slow side roll | speed_rmse_m/s slow roll')
    def score(case,mode,p):
        errors = []
        speed = {}
        for k,(h,v,_) in SHOTS.items():
            q = np.asarray(sim(j.array(p[:2]),h,v))
            d = q[:,:3]-truth[k][:,:3]
            errors.append(100*np.sqrt(np.mean(np.sum(d*d,1))))
            speed[k] = np.sqrt(np.mean(np.sum((30*np.diff(d,axis=0))**2,1)))
        print(case,mode,round(p[0],2),round(p[1],5),round(1000*p[2],1),
              *np.round(errors,3),*np.round([speed['slow'],speed['roll']],4))
    score('initial','-', [110.,.006,.07])
    for name in sys.argv[1:]:
        rows = [json.loads(line) for line in Path(name).read_text().splitlines() if line.startswith('["')]
        assert len(rows)==16 and len({(r[0],r[1]) for r in rows})==16
        print(name)
        for case,mode,p,_ in rows:
            score(case,mode,p)

if __name__ == '__main__':
    main()
