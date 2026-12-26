"""Independent recheck of logged acceptance conditions, not a training dependency."""
import json
from pathlib import Path
import tempfile
import sys
import numpy as np
from p17_fit_audit import audit
from p17_forecast import seal
from p17_window import digest


def read(path):
    return json.loads(Path(path).read_text())


def verify(directory):
    base = Path(directory)
    source = base/"continuous"
    results = read(base/"results.json")
    original = read(base/"public-seal.json")
    pin = (base/"pin").read_text().strip()
    if digest(original) != pin:
        raise ValueError("unsealed forecasts")
    for mode in ("all","subset"):
        for i in range(2):
            name = f"{mode}-{i}.jsonl"
            a, b = [base/f/name for f in ("fit1", "fit2")]
            print(audit(b))
            if a.read_bytes() != b.read_bytes():
                raise ValueError("repeat diverged")
    # Only the reset samples survive: no later images, encoders or station audit.
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        data = read(source/"public.json")
        (root/"public.json").write_text(json.dumps(dict(saved=data["saved"],rows=data["rows"][:1])))
        (root/"top.json").write_text(json.dumps(read(source/"top.json")[:1]))
        repeat = root/"forecast.json"
        seal(root, base/"fit2/all-0.jsonl", base/"actions.json", repeat)
        if digest(read(repeat)) != pin:
            raise ValueError("forecast changed without suffix")
    expected = {"T-T-T", "T-E-T", "P-T-T", "T-T-L", "P-T-L", "public", "carry-L", "frozen"}
    if set(results["predictions"]) != expected:
        raise ValueError("missing intervention")
    scores = {}
    for key, row in results["predictions"].items():
        if key in original and row != original[key]:
            raise ValueError("public predictions modified")
        values = []
        for i,(command,pred,target) in enumerate(zip(read(base/"actions.json"),row["cases"],
                                                    results["target"],strict=True)):
            if pred["commands"] != digest(command) or np.shape(pred["xy"]) != (3801,2):
                raise ValueError("incorrect commands or missing predictions")
            mse = np.mean(np.sum((np.array(pred["xy"])-target)**2,axis=1))
            values.append(float(1000*np.sqrt(mse)))
            np.testing.assert_allclose(values[-1], results["summary"][key]["errors"][i]["rms_mm"])
        scores[key] = values
    diff = np.subtract(scores["frozen"], scores["public"])
    print("RMS gain mm", diff.tolist(), "mean", float(diff.mean()),
          "positive signal", bool(np.all(diff>0) and diff.mean()>=1))


if __name__ == "__main__":
    verify(sys.argv[1])
