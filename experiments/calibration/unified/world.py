"""One map drives the visible surface and simulation. Units are SI."""
import json
from pathlib import Path
from functools import lru_cache
import numpy as np
import mujoco as mj

DT=1/960
ACTIONS={'throw':(.44,.67),'slow':(.285,.48),'roll':(0.,.56)}


class World:
    def __init__(self,path):
        self.path=Path(path)
        def read(name):
            return json.loads((self.path/(name+'.json')).read_text())
        self.maps=[read(f'map{i}') for i in range(4)]
        self.views=read('views')
        self.contacts=read('contacts')

    def reset(self,stage,action):
        h=self.maps[stage]['height']
        if action in ACTIONS:
            gap,speed=ACTIONS[action]
            return [.11,-.10,h+.0865+gap,1,0,0,0],[speed,0,0,0,0,0]
        if action=='pair':
            return [.075,-.1,h+.0305,1,0,0,0,.22,-.1,h+.0305,1,0,0,0],[.62,0,0,0,0,0]+[0]*6
        if action!='drop':
            raise ValueError('unknown action')
        return [v for x,y in [(-.49,-.13),(.22,-.1),(.46,.20),(-.20,-.26)] for v in (x,y,h+.26,1,0,0,0)],[0]*24

    @lru_cache(maxsize=32)
    def model(self,stage,fit,action):
        meta=self.maps[stage]
        b,mu,*extra=self.contacts[fit]
        gravity,stiffness,mass=extra or (9.81,40000.,.18)
        numbers=lambda xyz:' '.join(map(str,xyz))
        solids=''.join(f'<geom name="surface{i}" type="box" pos="{numbers(box[:3])}" size="{numbers(box[3:])}"/>'
                       for i,box in enumerate(meta['boxes']+meta['props']))
        count,r={'pair':(2,.03),'drop':(4,.025)}.get(action,(1,.0865))
        bodies=''.join(f'<body><freejoint/><geom name="ball{j}" type="sphere" size="{r}" mass="{mass if count==1 else .08}"/></body>' for j in range(count))
        # Calibrated contact applies to the full-size ball on the support only.
        pairs=''.join(f'<pair geom1="surface{i}" geom2="ball0" solref="-{stiffness} -{b}" friction="{mu} {mu} .005 .0001 .0001" condim="3"/>'
                      for i in range(len(meta['boxes']))) if count==1 else ''
        xml=f"""<mujoco><option gravity="0 0 -{gravity}" timestep="{DT}" iterations="8" cone="elliptic"/>
        <default><geom friction=".1 .001 .001" solref=".006 .55"/></default>
        <worldbody>{solids}{bodies}</worldbody><contact>{pairs}</contact></mujoco>"""
        return mj.MjModel.from_xml_string(xml)

    def advance(self,stage,fit,action,state=None,ticks=0,impulse=None,drag=None):
        model=self.model(stage,fit,action)
        d=mj.MjData(model)
        if state is None:
            d.qpos[:],d.qvel[:]=self.reset(stage,action)
        else:
            d.qpos[:],d.qvel[:]=state['q'],state['v']
            d.qacc_warmstart[:]=state['a']
        if drag:
            idx,x,y,z=drag
            d.qpos[7*idx:7*idx+3]=[x,y,z]
            d.qvel[6*idx:6*idx+6]=0
            d.qacc_warmstart[:]=0
        if impulse:
            idx,x,y,z=impulse
            d.qvel[6*idx:6*idx+3]+=np.array([x,y,z])/model.body_mass[idx+1]
        hit=None
        if action=='pair':
            for k in range(ticks):
                mj.mj_step(model,d)
                if hit is None and d.ncon and (model.geom_bodyid[d.contact.geom]>0).all(1).any():
                    hit=k
        elif ticks:
            mj.mj_step(model,d,nstep=ticks)
        return dict(q=d.qpos.tolist(),v=d.qvel.tolist(),a=d.qacc_warmstart.tolist(),hit=hit)

    def trace(self,stage,fit,action):
        state=self.advance(stage,fit,action)
        frames=[state['q']]
        for _ in range(30):
            state=self.advance(stage,fit,action,state,32)
            frames.append(state['q'])
        return np.array(frames)
