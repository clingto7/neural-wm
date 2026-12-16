"""Integrity checks for the 5G fixture. No simulation or GPU required."""
import hashlib,json,sys
from pathlib import Path
import numpy as np

world,aligned,support=map(Path,sys.argv[1:])
read=lambda key:json.loads((world/(key+'.json')).read_text())
digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
m=read('manifest')
assert m['schema']=='neural-wm/5g/1'
for name,h in m['hashes'].items():
    assert digest(world/name)==h,name
for name,h in m['input_hashes'].items():
    assert digest(support/Path(name).name if name.startswith('support/') else aligned/name)==h,name
assert not any(k.startswith(('side','roll','slow')) or k.endswith('.json') for k in m['input_hashes'])
yy,xx=np.mgrid[:220,:380]
xx,yy=(xx+.5-190)*.005,(110-yy-.5)*.005
for i,g in enumerate(read('geometry')):
    src=np.load(support/f'map{i}.npz')['support']
    mask=sum(((abs(xx-x)<a)&(abs(yy-y)<b)).astype(int) for x,y,z,a,b,c in g['boxes'])
    assert np.array_equal(mask,src)
    cloud=np.load(world/g['surface'])
    assert len(cloud['xyz'])==len(cloud['rgb'])==g['samples']==src.sum()
    print(i,g['samples'],len(g['boxes']))
p,a,e=map(read,['physics','appearance','evaluation'])
assert p['params']==m['contacts'][1]
assert p['min_clearance_m']>1e-4 and max(p['initial_parity'],a['final_parity'])<1e-3
for log in [p,a]:
    assert len(log['steps'])==46 and np.isfinite(log['steps']).all()
grads=np.linalg.norm(np.array(p['steps'])[:,-5:],axis=0)
print('physical gradient L2',grads)
assert len(p['params'])==5 and grads[:4].min()>0
assert np.min(a['steps'][0][1:])>0
for group,stats in read('updates').items():
    assert 0<stats['changed']<=stats['total'] and min(stats['by_field'])>0
    print(group,stats)
assert e['side']['final']['cm']==e['slow']['final']['cm']
for k in ['train','slow','side','roll']:
    assert np.load(world/(k+'.npz'))['frames'].shape==(31,216,1920,3)
    print(k,[round(e[k][j]['cm'],4) for j in ('initial','geometry','physics','final')], [round(e[k][j]['ball_mae'],3) for j in ('physics','final')])
for i in range(4):print(e[f'map{i}'])
print(m['gpu'],m['counts'],m['contacts'],p['initial_parity'],a['final_parity'],p['min_clearance_m'],a['steps'][0],a['steps'][-1])
