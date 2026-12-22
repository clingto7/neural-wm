"""Fixed workstation-coordinate diagnostic motions, independent of object state."""
import argparse
import json


def commands(split):
    if split not in ("train", "continuous", "held"):
        raise ValueError("unrecognized split")
    x, stop = (-.014, -.04) if split == "held" else (0., -.02)
    paths = [((x, -.16), (x, stop))]
    if split == "continuous":
        paths.append(((-.16, .065), (.015, .065)))

    def path(*points):
        return dict(op="trajectory", level="L1", waypoints=[
            dict(steps=n, target=p) for n, p in points])

    yield {"op": "sense"}
    for i, (start, end) in enumerate(paths):
        yield path((1800 if i else 600, [*start, .19]), (1350, [*start, .029]))
        yield path((1450, [*end, .029]), (1400, [*end, .19]),
                   (1800 if i else 1200, [0., -.16, .19]))
        yield {"op": "sense"}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=["train", "continuous", "held"])
    for request in commands(cli.parse_args().split):
        print(json.dumps(request))
