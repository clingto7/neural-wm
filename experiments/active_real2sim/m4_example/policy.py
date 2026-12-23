"""Hold current arm position once, then stop. Not a task solution."""
import json
import sys

for line in sys.stdin:
    observation = json.loads(line)["observation"]
    if "encoder" in observation:
        q = observation["encoder"]["joint_rad"]
        print(json.dumps(dict(op="trajectory", level="L0", waypoints=[dict(steps=50, target=q)])))
    else:
        print(json.dumps(dict(op="end_attempt", reason="stopped")))
