"""Server-owned sensor session. Only snapshot dictionaries cross the JSONL boundary."""
import base64

import numpy as np


def raw(array):
    return dict(shape=list(array.shape), dtype=array.dtype.str,
                data=base64.b64encode(array.tobytes()).decode("ascii"))


def reject(request, rig, record):
    raise ValueError("disabled in sensor mode")


class Sensors:
    def __init__(self, device, profile="B", seed=22, *, ready_at_reset=False):
        if profile not in ("ideal", "A", "B", "C"):
            raise ValueError("unknown sensor profile")
        self.device = device
        self.profile = profile
        self.ready_at_reset = ready_at_reset
        noise, mounting, timing = np.random.SeedSequence(seed).spawn(3)
        self.noise = np.random.default_rng(noise)
        self.timing = np.random.default_rng(timing)
        rng = np.random.default_rng(mounting)
        self.mount = {name: rng.normal(0, .003, 3) for name in ("top", "wrist")}
        self.clock = {name: self.timing.uniform(-.002, .002)
                      for name in ("top", "wrist", "encoder")}
        self.reset_stream()

    def reset_stream(self):
        """Benchmark-only epoch boundary, retaining the installed calibration."""
        self.last = None
        self.latest = {}
        self.pending = []
        self.next_video = None

    def wrap_record(self, record, on_sample):
        """Pass into a motion executor in place of its private audit callback."""
        def tick(t, velocity, encoders):
            record(t, velocity, encoders)
            on_sample(self.snapshot())
        return tick

    def extensions(self):
        return dict(sense=self.sense, observe=reject, jog=reject)

    def sense(self, request, rig, record):
        if request != {"op": "sense"}:
            raise ValueError("invalid snapshot")
        return self.snapshot()

    def snapshot(self):
        t, q = self.device.encoders()
        if t == self.last:
            return dict(self.latest)
        if self.last is not None and t < self.last:
            self.reset_stream()
        if self.profile != "ideal":
            q = q + self.noise.normal(0, .0008, 7)
        tcp, cameras = self.device.calibration(q)
        frame = dict(encoder=dict(time_s=t, joint_rad=q.tolist(), world_T_tcp=tcp.tolist()))
        video_due = self.next_video is None or t + 1e-10 >= self.next_video
        if video_due:
            self.next_video = (np.floor((t + 1e-10) * 10) + 1) / 10
        for name, (K, pose) in cameras.items():
            if not video_due:
                continue
            rgb, depth = self.device.images(name)
            if self.profile != "ideal":
                rgb = np.clip(np.rint(rgb + self.noise.normal(0, 2., rgb.shape)), 0, 255).astype("u1")
                depth = np.maximum(0, depth + self.noise.normal(0, .001, depth.shape)).astype("<f4")
            if self.profile in ("B", "C"):
                pose = pose.copy()
                pose[:3, 3] += pose[:3, :3] @ self.mount[name]
            frame[name] = dict(time_s=t, rgb=raw(rgb), depth_m=raw(depth),
                               K=K.tolist(), world_T_camera=pose.tolist())
        if self.profile == "C":
            for name, sample in frame.items():
                sample["time_s"] += self.clock[name]
                # Interactive endpoints start each epoch with a ready sensor
                # pair. Keep clock offsets and noise, then resume loss and delay.
                if self.ready_at_reset and self.last is None:
                    self.latest[name] = sample
                elif self.timing.random() >= .05:
                    self.pending.append((t + self.timing.uniform(.001, .008), name, sample))
            for due, name, sample in self.pending:
                if due <= t and sample["time_s"] > self.latest.get(name, {}).get("time_s", -np.inf):
                    self.latest[name] = sample
            self.pending = [item for item in self.pending if item[0] > t]
        else:
            self.latest.update(frame)
        self.last = t
        return dict(self.latest)


def calibration(m,d,name,n):
    i = m.camera(name).id
    f = n/(2*np.tan(np.deg2rad(m.cam_fovy[i])/2))
    K = np.array([[f,0,n/2],[0,f,n/2],[0,0,1.]])
    R = (d.cam_xmat[i].reshape(3,3) @ np.diag([1,-1,-1])).T
    return K,d.cam_xpos[i].copy(),R
