"""Private development evaluator. Only the station sees the seed during capture."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def drop(table):
    import mujoco as mj
    from m51_table import table_geom

    geom = table_geom(table)
    pos, size = (" ".join(map(str, geom[key])) for key in ("pos", "size"))
    model = mj.MjModel.from_xml_string(f"""
        <mujoco><worldbody>
          <geom type="{geom['type']}" pos="{pos}" size="{size}"/>
          <body><freejoint/><geom type="sphere" size=".01"/></body>
        </worldbody></mujoco>""")
    left, right, bottom, top = table["support_m"]
    x, y = (left + right) / 2, (bottom + top) / 2
    z = table["top_m"]
    for i, xy in enumerate([(x, y), (left-.03, y), (right+.03, y),
                            (x, bottom-.03), (x, top+.03)]):
        data = mj.MjData(model)
        data.qpos[:3] = [*xy, z+.05]
        mj.mj_step(model, data, nstep=200)
        if i == 0:
            assert abs(data.qpos[2] - z - .01) < .002
        else:
            assert data.qpos[2] < z - .3


def check(root, seed):
    audit = root / f"{seed}.audit"
    frozen = root / f"{seed}.json"
    command = [sys.executable, "-B", str(Path("m5_station.py").resolve()), "--version", "m5.1",
               "--panda", os.environ["M4_PANDA"], "--audit", str(audit),
               "--split", "dev", "--seed", str(seed)]
    with subprocess.Popen(command, cwd=root, stdin=-1, stdout=-1) as station:
        try:
            subprocess.run([sys.executable, "-B", "m51_table.py", str(frozen)],
                           stdin=station.stdout, stdout=station.stdin, check=True, timeout=60)
        finally:
            station.stdin.close()
            station.stdout.read()
    if station.returncode:
        raise RuntimeError("station failed")
    table = json.loads(frozen.read_text())
    print(seed, table)
    with audit.open() as stream:
        session = next(row["lifecycle"] for row in map(json.loads, stream)
                       if row.get("lifecycle", {}).get("event") == "session")
    center = np.array(session["table_center"])
    half = np.array(session["table_half"])
    truth = np.column_stack((center-half, center+half)).ravel()
    errors = [abs(x-y) for x, y in zip(table["bounds_m"], truth) if x is not None]
    assert table["frame"] == 0 and table["time_s"] == 0
    assert abs(table["top_m"] - session["table_top"]) < .01
    assert errors and max(errors) < .012
    subprocess.run([sys.executable, "-B", __file__, str(frozen)], check=True)
    print("height / known edge errors (mm)", 1000*abs(table["top_m"]-session["table_top"]),
          np.round(np.array(errors)*1000, 3))
    return np.r_[session["table_top"], center, half]


if __name__ == "__main__":
    if len(sys.argv) == 2:
        drop(json.loads(Path(sys.argv[1]).read_text()))
    else:
        root = Path(tempfile.mkdtemp(dir=os.environ["D"], prefix="m51-table-"))
        print(root, flush=True)
        fixtures = [check(root, seed) for seed in (24, 91, 42)]
        assert (np.ptp(fixtures, axis=0) > 0).all()
