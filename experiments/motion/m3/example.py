"""Reproduce the two M2b labels for seed 500, training world 0."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'m2'))
from gate import generate,options,render

inputs,(world,*_) = generate(64,500,False,False)
prior,start,v,obs = inputs
p,x,old,new = options(inputs)
clean = render(world,start,v)
for i in range(2):
    print('object',i,'mu',float(prior[0,i,0]),'->',float(p[0,i,0]))
    for name,ref in [('observed',obs),('clean',clean)]:
        before = (old[0,i]-ref[0]).square().mean()
        after = (new[0]-ref[0]).square().mean()
        print(name,float(before),float(after),float(before-after))
    assert bool(before>after)==(i==0)
