"""Lossless archive of actually delivered top RGB frames from unsuccessful first attempts."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from target_client import decode_camera


def streams(path):
    attempt = None
    with path.open() as stream:
        for line in stream:
            if not (line.startswith('{"lifecycle"') or '"event":"response"' in line[:100]):
                continue
            row = json.loads(line)
            if "lifecycle" in row:
                r = row["lifecycle"]
                if r["event"]=="deploy":
                    attempt = (r["case"],r["trial"])
                if r["event"]=="end_attempt":
                    attempt = None
            elif attempt is not None:
                r = row["data"]
                for frame in ([r["top"]] if "top" in r else r.get("samples",{}).get("top",[])):
                    yield attempt,frame


def archive(audit,cases,root):
    collected = {k:[] for k in cases}
    for (case,trial),frame in streams(audit):
        if trial==1 and case in cases:
            seq = collected[case]
            pixels = decode_camera(frame)[0]
            if seq and seq[-1][0]==frame["time_s"] and seq[-1][1]==pixels.tobytes():
                continue
            seq.append((frame["time_s"],pixels.tobytes()))
    root.mkdir()
    for case,frames in collected.items():
        stamps = [time for time,_ in frames]
        raw = b"".join(pixels for _,pixels in frames)
        path = root/f"{case}.mkv"
        if frames:
            # One encoded frame per delivered observation. Presentation is by index.
            subprocess.run(["ffmpeg","-v","error","-nostdin","-f","rawvideo","-pix_fmt","rgb24",
                            "-s","160x160","-framerate","10","-i","pipe:0","-c:v","ffv1",
                            "-threads","1","-pix_fmt","bgr0",path],input=raw,check=True)
            recovered = subprocess.check_output(["ffmpeg","-v","error","-nostdin","-threads","1",
                                                  "-i",path,"-f","rawvideo","-pix_fmt","rgb24","pipe:1"])
            if raw!=recovered:
                raise ValueError("RGB roundtrip mismatch")
        path.with_suffix(".json").write_text(json.dumps(dict(time_s=stamps,shape=[160,160,3],
                index_fps=10,raw_sha256=hashlib.sha256(raw).hexdigest(),
                note="Sparse observations only. Do not infer motion speed from playback.")))
    return sum(map(len,collected.values()))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sessions",type=Path)
    p.add_argument("results",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    args.out.mkdir()
    for session in json.loads(args.results.read_text())["results"]:
        cases = {a["case"] for a in session["attempts"] if a["trial"]==1 and not a["success"]}
        if cases:
            name = session["name"]
            print(name,archive(args.sessions/name/"audit",cases,args.out/name))
