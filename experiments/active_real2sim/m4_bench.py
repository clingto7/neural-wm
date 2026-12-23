"""Compare identical control windows on one exported M4 Panda model."""
import argparse
from contextlib import closing
from importlib.util import find_spec
import json
from pathlib import Path
import platform
import resource
from time import perf_counter

import numpy as np
import mujoco as mj

from m4_batch import NativeBatch, state
from m4_world import World, digest
from m4_world_check import push


def contact_window(world, tick, steps):
    world.reset()
    rows = []
    def record(*_):
        if tick <= round(world.data.time*1000) <= tick+steps:
            d = world.data
            rows.append((state(world.model, d), np.r_[d.ctrl,d.qfrc_applied]))
    for cmd in push():
        world.execute(cmd, record=record)
    x,u = map(np.stack, zip(*rows))
    if len(x) != steps+1:
        raise ValueError("window outside trajectory")
    return x[0], u[1:], x[1:]


def mjx_runner(m, impl):
    import jax
    import jax.numpy as jnp
    from mujoco import mjx
    jax.config.update("jax_enable_x64", impl != "warp")
    model = mjx.put_model(m, impl=impl)
    start = mjx.make_data(m, impl=impl)

    def simulate(initial, commands):
        d = start.replace(time=initial[0], qpos=initial[1:15], qvel=initial[15:])
        def tick(d,u):
            d = mjx.step(model, d.replace(ctrl=u[:7], qfrc_applied=u[7:]))
            return d, jnp.concatenate((d.time[None], d.qpos, d.qvel))
        return jax.lax.scan(tick, d, commands)[1]

    run = jax.jit(jax.vmap(simulate))
    return lambda x,u: np.asarray(run(jnp.asarray(x),jnp.asarray(u))), jax


def bench(path, out, batch, steps, workers, repeats, backend):
    if min(batch, steps, workers, repeats) < 1:
        raise ValueError("all counts must be positive")
    out.mkdir()
    w = World(path)
    m = w.model
    tick = 2600
    start, inputs, reference = contact_window(w, tick, steps)
    x = np.tile(start, (batch,1))
    u = np.tile(inputs, (batch,1,1))
    x[:,8] += np.arange(batch)%8 * .001
    summary = dict(backend=backend, machine=platform.machine(), batch=batch,
                   tick=tick, steps=steps, dt_s=m.opt.timestep, repeats=repeats, mujoco=mj.__version__,
                   manifest_sha256=digest(path/"manifest.json"), gpu_memory=None,
                   warp_installed=bool(find_spec("warp") and find_spec("mujoco_warp")))
    warm = perf_counter()
    if backend == "native":
        pool = NativeBatch([m]*batch, workers)
        summary.update(device="cpu", workers=pool.workers)
        run = pool.run
    else:
        if backend == "warp" and not summary["warp_installed"]:
            summary.update(unavailable="missing warp or mujoco_warp")
            (out/"summary.json").write_text(json.dumps(summary,indent=2))
            print(summary)
            return
        run, jax = mjx_runner(m, backend)
        summary.update(device=str(jax.devices()[0]), jax=jax.__version__)
    y0 = run(x,u)
    summary.update(warmup_s=perf_counter()-warm)
    times = []
    for _ in range(repeats):
        start = perf_counter()
        y = run(x,u)
        times.append(perf_counter()-start)
    if backend == "native":
        pool.close()
    else:
        summary["gpu_memory"] = jax.devices()[0].memory_stats()
    if not np.isfinite(y).all():
        raise ValueError("nonfinite rollout")
    with closing(NativeBatch([m], 1)) as serial:
        ref = np.stack([serial.run(x[i:i+1],u[i:i+1])[0] for i in range(batch)])
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary.update(seconds=times, ticks_per_s=float(batch*steps/np.median(times)),
                   rss_peak_mib=rss/(1024**2 if platform.system()=="Darwin" else 1024),
                   repeat_max_abs=float(np.max(abs(y-y0))),
                   serial_vs_source_max_abs=float(np.max(abs(ref[0]-reference))),
                   xy_rmse_mm=1000*np.sqrt(np.mean(np.sum((y[:,:,8:10]-ref[:,:,8:10])**2,axis=2))),
                   joint_rmse_rad=np.mean((y[:,:,1:8]-ref[:,:,1:8])**2)**.5)
    np.savez_compressed(out/"batch.npz", states=y, serial=ref, inputs=u, starts=x)
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--batch",type=int,default=2)
    p.add_argument("--steps",type=int,default=96)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--backend",choices=("native","jax","warp"),default="native")
    bench(**vars(p.parse_args()))
