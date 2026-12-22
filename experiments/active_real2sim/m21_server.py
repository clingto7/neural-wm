"""Private target-world JSONL endpoint. One continuous rig per input stream."""
import json


def emit(stream, data):
    print(json.dumps(data, allow_nan=False, separators=(",", ":")), file=stream, flush=True)


def serve(rig, source, output, audit):
    for seq, line in enumerate(source):
        def log(event, data):
            emit(audit, dict(seq=seq, event=event, data=data))

        def record(t, velocity, encoders):
            log("execution", dict(time_s=t, velocity_cmd_rad_s=velocity, joint_rad=encoders))

        log("request", line.rstrip("\n"))
        try:
            request = json.loads(line, object_pairs_hook=unique_fields)
            if request != {"op": "observe"} and not valid_jog(request):
                raise ValueError
        except (ValueError, RecursionError):
            reply = {"error": "invalid_request"}
            log("rejected", reply)
            emit(output, reply)
            continue
        try:
            if request == {"op": "observe"}:
                t, joints = rig.encoders()
                if joints.shape != (7,) or joints.dtype.kind != "f":
                    raise ValueError
                reply = dict(time_s=float(t), joint_rad=joints.tolist(),
                             calibration=dict(encoder_offset_rad=[0.] * 7))
                log("observation", reply)
            else:
                rig.jog(request["delta_rad"], record)
                reply = {"ok": True}
                log("ack", reply)
        except Exception:
            reply = {"error": "unavailable"}
            log("aborted", reply)
            emit(output, reply)
            return
        emit(output, reply)


def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def valid_jog(request):
    if not isinstance(request, dict) or set(request) != {"op", "delta_rad"}:
        return False
    delta = request["delta_rad"]
    return (request["op"] == "jog" and type(delta) in (float, int)
            and -.01 <= delta <= .01)


if __name__ == "__main__":
    import argparse
    import sys
    from pathlib import Path
    from m21_panda import PandaRig

    parser = argparse.ArgumentParser()
    parser.add_argument("--panda", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    with args.audit.open("x") as audit:
        serve(PandaRig(args.panda), sys.stdin, sys.stdout, audit)
