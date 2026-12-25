"""Public M5.1 reset -> authored hypothesis -> numerical previews -> review."""
from dataclasses import dataclass
import json
import hashlib
import os
from pathlib import Path
import sys
import time

import numpy as np

import m32
import m51_scene
import m51_search as search
from m51_dev import save


@dataclass
class Proposal:
    scene: dict
    shortlist: dict
    world: dict
    videos: list

    def __post_init__(self):
        self._binding = self.binding()

    def binding(self):
        return digest([self.scene, self.shortlist, self.world,
                       [None if v is None else
                        {k: hashlib.sha256(a.tobytes()).hexdigest() for k, a in v.items()}
                        for v in self.videos]])


def _text(data, key):
    if not isinstance(data.get(key), str) or not data[key].strip():
        raise ValueError(key)


def propose(scene, panda, hypothesis):
    start = time.monotonic()
    for key in ("rationale", "reject_if"):
        _text(hypothesis, key)
    objective = hypothesis.get("objective")
    if objective not in ("sensitivity", "disagreement"):
        raise ValueError("objective")
    mus = {k: hypothesis.get(k+"_mu") for k in ("base", "alternative")}
    if any(type(x) not in (int, float) or not 1e-5 <= x <= 10 for x in mus.values()):
        raise ValueError("expected friction in [1e-5,10]")
    if mus["base"] == mus["alternative"]:
        raise ValueError("identical hypotheses")
    obs, cap = scene["initial"], scene["capabilities"]
    if obs["frame"] != 0 or cap["version"] != "m5.1":
        raise ValueError("expected M5.1 reset")
    base = m51_scene.estimate(obs, panda)
    members = {k: dict(base, belief=m32.update(base["belief"], {"table_friction": mu}))
               for k, mu in mus.items()}
    grid = search.candidates(base["world"], cap["workspace_m"])
    rows, videos = [], []
    for actions in grid:
        row, video = search.preview(members, obs, actions, panda)
        rows.append(row)
        videos.append(video)
    public = dict(search.choose(rows, objective), frame=0, hypothesis=hypothesis,
                  scene_sha256=digest(scene), rows=rows, budget_ticks=5600, proposal_s=time.monotonic()-start,
                  diagnostics=["m51_diagnostics", "m51_disagreement"],
                  optimizer="m51_search.choose", objective=objective)
    return Proposal(scene, public, base["world"], videos)


def resolve(client, proposal, decision):
    if proposal.binding() != proposal._binding:
        raise ValueError("proposal changed since preview")
    if set(decision) != {"index", "reason"}:
        raise ValueError("expected index and reason")
    _text(decision, "reason")
    result = dict(decision=decision, frame=0, budget_ticks=proposal.shortlist["budget_ticks"])
    if decision["index"] is None:
        return result
    index = decision["index"]
    rows = proposal.shortlist["rows"]
    if type(index) is not int or not 0 <= index < len(rows) or rows[index].get("failure"):
        raise ValueError("review must select a feasible row")
    from m51_agent import packet
    if packet(client.call("capabilities"), client.call("sense")) != proposal.scene:
        raise ValueError("reset differs from preview")
    from m51_disagreement import _image
    start = time.monotonic()
    result.update(actions=rows[index]["actions"], scene_sha256=digest(proposal.scene),
                  shortlist_sha256=digest(proposal.shortlist))
    try:
        tops = search.execute(client, result["actions"], result)
        result["top"] = tops
        observed = np.stack([_image(top, proposal.world) for top in tops])
        result.update(search.evaluate(proposal.videos[index], observed))
        result["updated_mu"] = proposal.shortlist["hypothesis"][result["selected"]+"_mu"]
    except (ValueError, RuntimeError, EOFError) as exc:
        result["failure"] = str(exc)
    result["execution_s"] = time.monotonic()-start
    return result


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def comparable(public):
    data = json.loads(json.dumps(public, allow_nan=False))
    del data["preview_s"], data["proposal_s"]
    for row in data["rows"]:
        del row["wall_s"]
    return data


def main():
    from target_client import TargetClient
    mode, scene_path = sys.argv[1:]
    if mode == "execute" and Path("result.json").exists():
        raise FileExistsError("use a fresh trial directory")
    scene = json.loads(Path(scene_path).read_text())
    hypothesis = json.loads(Path("hypothesis.json").read_text())
    proposal = propose(scene, os.environ["M4_PANDA"], hypothesis)
    path = Path("shortlist.json")
    if mode == "preview":
        save(path, proposal.shortlist)
    elif mode == "execute":
        reviewed = json.loads(path.read_text())
        if digest(comparable(reviewed)) != digest(comparable(proposal.shortlist)):
            raise ValueError("reviewed candidates differ from fresh previews")
        decision = json.loads(Path("decision.json").read_text())
        result = resolve(TargetClient(sys.stdin, sys.stdout), proposal, decision)
        result.update(reviewed_sha256=digest(reviewed), replay_s=proposal.shortlist["proposal_s"])
        if "top" in result:
            save(Path("top.json"), result.pop("top"))
        save(Path("result.json"), result)
        if "failure" in result:
            raise RuntimeError(result["failure"])
    else:
        raise ValueError("expected preview or execute")


if __name__ == "__main__":
    main()
