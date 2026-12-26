"""Reproduce the published M5.1 continuous dev commands via the public client."""
import json
import sys
from m51_heldout import seal
from m51_replay_check import capture

if __name__ == "__main__":
    cases = json.loads(seal())["cases"]
    commands = next(c["commands"] for c in cases if c["stratum"] == "continuous")
    result = capture(sys.argv[1], keep_video=True, commands=commands)
    print(result["longest_ms"], result["receipts"])
