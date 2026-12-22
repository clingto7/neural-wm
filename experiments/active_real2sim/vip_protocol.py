"""Only typed, bounded experiment commands cross the operator boundary."""
import math

OPS = {"build":(0,1), "simulate":(0,1,2), "identify":(0,), "train":(1,3),
       "push":tuple(range(48)), "deploy":(0,), "stop":(0,), "check":(0,)}
BUDGET = 20


def valid(op,value):
    return type(op) is str and type(value) is int and value in OPS.get(op,())


def vector(x,n):
    return type(x) is list and len(x)==n and all(
        type(v) in (float,int) and math.isfinite(v) and abs(v)<=10000 for v in x)


def public(data):
    """Reject unrecognized fields, nested payloads, strings and nonfinite numbers."""
    if type(data) is not dict or not {"step","observed","goal","done"}<=data.keys():
        return False
    if type(data["step"]) is not int or not 0<=data["step"]<=4 or type(data["done"]) is not bool:
        return False
    sizes = {"observed":3,"goal":3,"scan":2,"policy":3,"executed":1,"error":1}
    tables = {"options":(48,7),"ranking":(10,4),"residuals":(10,4)}
    for key,x in data.items():
        if key in ("step","done"):
            continue
        if key in sizes and vector(x,sizes[key]):
            continue
        if key in tables:
            n,m = tables[key]
            if type(x) is list and len(x)<=n and all(vector(r,m) for r in x):
                continue
        return False
    return True
