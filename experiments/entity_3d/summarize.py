import sys,json,numpy as np
from pathlib import Path
rows=json.loads((Path(sys.argv[1])/'scores.json').read_text())
print(len(rows),'worlds')
for name in ['initial','separate','mass','structure','stop','joint']:
    v=[r[name] for r in rows]
    print(name,sum(q['count']==r['k'] for q,r in zip(v,rows)),sum(q['exact'] for q in v),
          {k:round(float(np.mean([q[k] for q in v])),5) for k in ['pair','air_cm','late_cm','speed','mass_mae_g']})
for r in rows:
    j=r['joint']
    if not j['exact']:
        print('miss',r['seed'],r['k'],r['driven'],r['train_contact_mm'],j['count'],j['labels'],r['labels'],np.mean(j['late_cm']))
for group in [True,False]:
    rr=[r for r in rows if (r['driven']==r['k'])==group]
    if rr:
        print('all driven?',group,len(rr),sum(r['joint']['exact'] for r in rr),
              [np.mean([r['joint'][s] for r in rr]) for s in ['air_cm','late_cm','mass_mae_g']])
print('max train penetration',max(r['train_contact_mm'] for r in rows))
print('first two count correct',sum(r['prefix_count']==r['k'] for r in rows))
for k in ['air_cm','late_cm']:
    print('wins vs mass',k,sum(np.mean(r['joint'][k])<np.mean(r['mass'][k]) for r in rows if r['k']>1))
print('median time',np.median([r['seconds'] for r in rows]))
