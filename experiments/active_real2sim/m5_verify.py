"""Private acceptance matrix verifier. No method receives these records."""

import argparse
import json
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(root):
    assets = {"dev": set(), "unseen": set()}
    rows = []
    for family in ("shape", "scan"):
        reference = None
        for task in ("pose", "region"):
            for mode in ("image", "numeric"):
                folder = root / f"{family}-{task}-{mode}"
                data = json.loads((folder / "summary.json").read_text())
                info = data["station"]
                require(
                    (info["task"], info["mode"], info["fixture"]) == (task, mode, "m5.1"),
                    "wrong protocol",
                )
                asset = info["asset"]
                identity = (
                    asset["sha256"] if "sha256" in asset else (asset["generator"], asset["seed"])
                )
                assets[info["split"]].add(identity)
                private = []
                public = []
                with (folder / "audit").open() as stream:
                    for line in stream:
                        event = json.loads(line)
                        if "lifecycle" in event:
                            private.append(event["lifecycle"])
                        if event.get("event") == "response":
                            public.append(event["data"])
                require(private[0] == info, "session metadata mismatch")
                require(
                    [r["binding"]["policy"] for r in private if r["event"] == "deploy"]
                    == [data["policy"]] * 3,
                    "policy changed",
                )
                starts = [r["initial"] for r in private if r["event"] == "sample"]
                goals = [r["goal"] for r in private if r["event"] == "reset"]
                require(
                    len(starts) == 3 and goals[0] == goals[2] and starts[0] != starts[2],
                    "bad retry",
                )
                key = (identity, info["table_top"], info["color"], starts, goals)
                if reference is None:
                    reference = key
                require(reference == key, "mismatched paired instances")
                require(
                    [(s["case"], s["trial"]) for s in data["scores"]] == [(0, 1), (1, 1), (0, 2)],
                    "missing or reordered score",
                )
                require(
                    not any(
                        set(r)
                        & {
                            "score",
                            "object",
                            "table_top",
                            "seed",
                            "success",
                            "mass",
                            "friction",
                            "metric",
                            "contact_ticks",
                            "asset",
                        }
                        for r in public
                    ),
                    "private field on public interface",
                )
                phase = "exploration"
                seen = 0
                for packet in public:
                    if "task" in packet:
                        require(
                            phase == "exploration" and packet.get("phase") == "development",
                            "unexpected task disclosure",
                        )
                    if "goal" in packet:
                        require(phase == "deployment", "premature goal disclosure")
                        seen += 1
                    phase = packet.get("phase", phase)
                require(seen >= 3 and phase == "rework", "missing deployed observations")
                rows.append(data)
    require(all(assets.values()) and not assets["dev"] & assets["unseen"], "asset split overlap")
    for name in ("cross", "cross-mesh"):
        a, b = json.loads((root / (name + ".json")).read_text())["runs"]
        for key in (
            "source",
            "mass_kg",
            "inertia",
            "boxes",
            "height",
            "commands",
            "goal",
            "half",
            "friction",
            "tool_friction",
        ):
            require(a[key] == b[key], "cross-solver input mismatch: " + key)
        require(min(a["contact_ticks"], b["contact_ticks"]) > 0, "missing contacts")
    return {
        "sessions": len(rows),
        "attempts": sum(len(r["scores"]) for r in rows),
        "peak_lag_s": max(r["peak_lag_s"] for r in rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(verify(parser.parse_args().root))
