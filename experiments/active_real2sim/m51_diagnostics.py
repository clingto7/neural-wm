"""Finite perturbations of predicted sensor readings in an estimated world."""
import numpy as np


def diagnose(predict, center, scales, noise):
    """predict(parameters) returns sensor array and estimated contact schedule."""
    names = list(scales)
    steps = np.array(list(scales.values()))
    noise = np.asarray(noise, dtype=float)
    for scale in (steps, noise):
        if not scale.size or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("expected finite positive scales")
    shape = None

    def sample(direction):
        values = {k: center[k]+d for k, d in zip(names, steps*direction)}
        y, contact = predict(values)
        nonlocal shape
        y = np.asarray(y, dtype=float)
        if not y.size or not np.isfinite(y).all() or shape not in (None, y.shape):
            raise ValueError("invalid or unaligned observations")
        shape = y.shape
        return (y/np.broadcast_to(noise, shape)).ravel(), contact

    base, schedule = sample(np.zeros(len(names)))

    def pair(direction):
        plus, a = sample(direction)
        minus, b = sample(-direction)
        switched = not (np.array_equal(a, schedule) and np.array_equal(b, schedule))
        return plus-base, minus-base, switched

    axes = [pair(axis) for axis in np.eye(len(names))]
    jac = np.column_stack([(a-b)/2 for a, b, _ in axes])
    _, singular, directions = np.linalg.svd(jac, full_matrices=jac.shape[0] < len(names))
    checks = []
    norm = np.linalg.norm
    for direction in directions:
        a, b, switched = pair(direction)
        linear = jac @ direction
        checks.append(dict(observed=float(max(norm(a), norm(b))), switch=switched,
                           error=float(max(norm(a-linear), norm(b+linear)))))
    axis_switch = [s for _, _, s in axes]
    curvature = [float(norm(a+b)/2) for a, b, _ in axes]
    valid = (not any(axis_switch) and max(curvature) <= 1
             and all(not c["switch"] and c["error"] <= 1 for c in checks))
    return dict(names=names, response=norm(jac, axis=0).tolist(),
                singular=np.pad(singular, (0, len(names)-len(singular))).tolist(),
                axis_switch=axis_switch, curvature=curvature, local_valid=valid,
                directions=directions.tolist(), checks=checks,
                rank=int(sum(singular >= 1)) if valid else None)


def candidate(saved, actions, panda, scales, *, noise=.0008, through=None):
    """Replay sequential packets from reset, observing seven encoder means at 100 Hz."""
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import m32
    import m51_attributes
    from m4_world import World

    end = actions[-1]["points"][-1]["frame"] if through is None else through
    if end < 10 or end % 10:
        raise ValueError("use a positive 10 ms endpoint")

    def predict(values):
        estimate = dict(saved, belief=m32.update(saved["belief"], values))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"world"
            m51_attributes.export_snapshot(estimate, panda, path)
            world = World(path)
            try:
                m, d = world.model, world.data
                tip = m.geom("tip").id
                body = m.body("estimate").id
                readings, hits = [], []
                servo = world.system0
                for action in actions:
                    servo.submit(action)
                    while servo.pending:
                        servo.tick(lambda *_: None)
                        pairs = d.contact.geom
                        hits.append(bool(np.any((pairs == tip) &
                                                (m.geom_bodyid[pairs[:, ::-1]] == body))))
                        if servo.frame % 10 == 0:
                            readings.append(world.encoders()[1])
                        if servo.frame == end:
                            if any(w.number for w in d.warning):
                                raise ValueError("unstable estimate")
                            return readings, hits
                raise ValueError("candidate shorter than requested window")
            finally:
                world.close()

    return diagnose(predict, saved["belief"]["values"], scales, noise)
