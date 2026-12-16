import base64
import json
from functools import lru_cache

import numpy as np
import pybullet as bullet

if __package__:
    from . import bounce, sliding
else:
    import bounce
    import sliding


WIDTH, HEIGHT = 192, 144
FPS = 20
SAMPLES = {"ball": list(range(168, 673, 72)), "block": sliding.SAMPLES}
CALIBRATION = {"ball": {"D": bounce.CALIBRATION}, "block": sliding.ACTIONS}
TESTS = {"ball": bounce.HOLDOUT, "block": sliding.HOLDOUT}
TARGET = {"ball": bounce.REFERENCE, "block": sliding.REFERENCE}
DEFAULT = {"ball": bounce.DEFAULT, "block": sliding.DEFAULT}
TEMPERATURE = 0.04
RGB_TEMPERATURE = 0.0001
MODES = ("mask", "rgb", "dim", "shift")


def observation_pixels(pixels, mode):
    if mode == "dim":
        return np.rint(pixels * 0.7).astype(np.uint8)
    if mode == "shift":
        image = pixels.reshape(HEIGHT, WIDTH, 3)
        return np.pad(image[:, :-4], ((0, 0), (4, 0), (0, 0)), mode="edge").reshape(-1, 3)
    return pixels


class Camera:
    def __init__(self, scene, video=False, mode="mask"):
        eye, focus = (([2, -4, 2.6], [0, 0, 1.55]) if scene == "ball"
                      else ([3.3, -3.4, 2.4], [2, 0, 0]))
        self.view = bullet.computeViewMatrix(eye, focus, [0, 0, 1])
        self.projection = bullet.computeProjectionMatrixFOV(48, WIDTH / HEIGHT, 0.1, 25)
        self.samples = set(SAMPLES[scene])
        self.video = video
        self.mode = mode
        self.observations = []
        self.frames = []
        self.background = None

    def __call__(self, client, body, step):
        if step == 0:
            bullet.changeVisualShape(body, -1, rgbaColor=[1, 0.44, 0.12, 1], physicsClientId=client)
        capture = step % (bounce.HZ // FPS) == 0 if self.video else step in self.samples
        if not capture:
            return
        use_mask = self.mode == "mask"
        _, _, rgba, _, labels = bullet.getCameraImage(
            WIDTH, HEIGHT, self.view, self.projection, shadow=1, lightDirection=[-2, -3, 5],
            flags=0 if use_mask else bullet.ER_NO_SEGMENTATION_MASK,
            renderer=bullet.ER_TINY_RENDERER, physicsClientId=client)
        if self.video or not use_mask:
            pixels = np.asarray(rgba, dtype=np.uint8).reshape(-1, 4)[:, :3]
            pixels = observation_pixels(pixels, self.mode)
        if use_mask:
            mask = np.asarray(labels, dtype=np.int32) == body
            self.observations.append(mask)
        else:
            self.observations.append(pixels)
        if self.video:
            if self.background is None:
                self.background = pixels
            changed = np.flatnonzero(np.any(pixels != self.background, axis=1))
            frame = dict(indices=base64.b64encode(changed.astype("<u4").tobytes()).decode(),
                         rgb=base64.b64encode(pixels[changed].tobytes()).decode())
            if use_mask:
                frame["mask"] = base64.b64encode(np.packbits(mask).tobytes()).decode()
            self.frames.append(frame)

    def clip(self):
        return dict(base=base64.b64encode(self.background.tobytes()).decode(), frames=self.frames)


def render(simulate, scene, action, parameters, mode):
    camera = Camera(scene, mode=mode)
    simulate(action, parameters, camera)
    return np.stack(camera.observations)


def iou(observed, candidate):
    overlap = np.count_nonzero(observed & candidate, axis=1)
    union = np.count_nonzero(observed | candidate, axis=1)
    return overlap / np.maximum(union, 1)


def rgb_mae(observed, candidate):
    return np.abs(np.subtract(observed, candidate, dtype=np.int16)).mean(axis=(1, 2)) / 255


class VisualLab:
    def __init__(self, reference, simulation, source, replica, search):
        self.oracle = {"ball": reference, "block": source}
        self.predict = {"ball": simulation, "block": replica}
        self.search = search

    def visual_fit(self, scene, action, observed, mode):
        if mode == "mask" and not observed.any(axis=1).all():
            raise ValueError("Missing foreground in calibration")

        def loss(parameters):
            candidate = render(self.predict[scene], scene, action, parameters, mode)
            if mode == "mask":
                return 1 - float(iou(observed, candidate).mean())
            return float(rgb_mae(observed, candidate).mean())

        if scene == "ball":
            return self.search(loss)[0]
        losses = np.array([[loss((mass, friction)) for friction in sliding.FRICTIONS]
                           for mass in sliding.MASSES])
        return -losses / (TEMPERATURE if mode == "mask" else RGB_TEMPERATURE)

    def state_fit(self, scene, action, observed):
        def residual(parameters):
            predicted = np.asarray(self.predict[scene](action, parameters))
            return predicted[SAMPLES[scene]] - observed

        if scene == "ball":
            return self.search(lambda value: np.mean(residual(value) ** 2))[0]
        return np.array([[-0.5 * np.sum((residual((mass, friction)) / sliding.SIGMA) ** 2)
                          for friction in sliding.FRICTIONS] for mass in sliding.MASSES])

    @lru_cache(maxsize=4)
    def state_evidence(self, scene, label):
        action = CALIBRATION[scene][label]
        trace = np.asarray(self.oracle[scene](action, TARGET[scene]))
        return self.state_fit(scene, action, trace[SAMPLES[scene]])

    @lru_cache(maxsize=16)
    def evidence(self, scene, label, mode):
        action = CALIBRATION[scene][label]
        observed = render(self.oracle[scene], scene, action, TARGET[scene], mode)
        visual = self.visual_fit(scene, action, observed, "mask" if mode == "mask" else "rgb")
        return visual, self.state_evidence(scene, label)

    def estimates(self, scene, history, mode):
        if not history:
            return DEFAULT[scene], DEFAULT[scene]
        if scene == "ball":
            return self.evidence(scene, "D", mode)
        evidence = [self.evidence(scene, label, mode) for label in history]
        return tuple(sliding.estimate(sliding.probabilities(sum(terms)))
                     for terms in zip(*evidence, strict=True))

    @lru_cache(maxsize=32)
    def report(self, scene, history, mode):
        visual, state = self.estimates(scene, history, mode)
        parameters = {"default": DEFAULT[scene], mode: visual, "state": state}
        results = []
        for action in TESTS[scene]:
            actual = self.oracle[scene](action, TARGET[scene])
            results.append({name: 100 * bounce.rmse(actual, self.predict[scene](action, value))
                            for name, value in parameters.items()})
        return dict(scene=scene, mode=mode, history=history, parameters=parameters, errors=results,
                    tests=TESTS[scene], actions=CALIBRATION[scene], samples=SAMPLES[scene])

    def request(self, scene, label, history, mode="mask"):
        if mode not in MODES or scene not in CALIBRATION or len(history) > (1 if scene == "ball" else 6):
            raise ValueError
        if any(item not in CALIBRATION[scene] for item in history):
            raise ValueError
        if label in ("1", "2", "3"):
            action = TESTS[scene][int(label) - 1]
        elif label in CALIBRATION[scene]:
            action = CALIBRATION[scene][label]
        else:
            raise ValueError
        report = self.report(scene, history, mode)
        reference = Camera(scene, True, mode)
        prediction = Camera(scene, True, "mask" if mode == "mask" else "rgb")
        self.oracle[scene](action, TARGET[scene], reference)
        self.predict[scene](action, report["parameters"][mode], prediction)
        metric = iou if mode == "mask" else rgb_mae
        scores = metric(np.stack(reference.observations), np.stack(prediction.observations))
        return dict(**report, width=WIDTH, height=HEIGHT, fps=FPS, hz=bounce.HZ,
                    oracle=reference.clip(), prediction=prediction.clip(),
                    **{"iou" if mode == "mask" else "mae": scores.tolist()})

    def evaluate(self, mode):
        for scene, sequences in (("ball", ["D"]), ("block", ["A", "B", "AB", "BB", "ABC"])):
            for history in sequences:
                print(json.dumps(self.report(scene, history, mode)), flush=True)
