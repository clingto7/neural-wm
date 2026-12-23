"""Private post-hoc geometric sensitivity. No dynamics or achievable success claims."""
import json
import math
from pathlib import Path
import sys

from geometry import Solid
from m4_eval import overlap


def scores(row, goal, shape):
    x,y,a = goal
    w,i,j,k = row["object_quat_wxyz"]
    yaw = math.atan2(2*(w*k+i*j),1-2*(k*k+j*j))
    c,s = math.cos((a-yaw)/2),math.sin((a-yaw)/2)
    turn = [c*w-s*k,c*i-s*j,c*j+s*i,c*k+s*w]
    shift = [x,y,row["object_xyz_m"][2]]
    return [overlap("pose",r,goal,shape) for r in (
        row,dict(row,object_xyz_m=shift),dict(row,object_quat_wxyz=turn),
        dict(row,object_xyz_m=shift,object_quat_wxyz=turn))]


def cases(path):
    with path.open() as stream:
        for line in stream:
            if not line.startswith('{"lifecycle"'):
                continue
            r = json.loads(line)["lifecycle"]
            if r["event"]=="session":
                if r["task"]!="pose":
                    raise ValueError("expected pose")
                shape = Solid(*r["asset"]["shape"])
            elif r["event"]=="reset":
                goal = r["goal"]
            elif r["event"]=="end_attempt" and r["trial"]==1:
                yield scores(r,goal,shape)


if __name__=="__main__":
    for directory in sys.argv[1:]:
        for values in cases(Path(directory)/"audit"):
            print(Path(directory).name,*[round(x,4) for x in values])
