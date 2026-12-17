"""B2. Motion initialization and shared rigid transforms from calibrated static views."""
import argparse
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial.transform import Rotation
from appearance import refine

angles = np.arange(16)*np.pi/8
DIR = np.array([np.cos(angles), np.sin(angles)])


def evidence(frames):
    # Modal background in quantized RGB. Ties and short runs are ambiguous.
    colors = frames.astype(np.int32) >> 3
    keys = colors @ np.array([1024, 32, 1], dtype='i')
    ordered = np.sort(keys, axis=0)
    count = best = np.ones_like(keys[0])
    mode = ordered[0]
    for a, b in zip(ordered, ordered[1:]):
        count = np.where(a == b, count+1, 1)
        mode = np.where(count > best, b, mode)
        best = np.maximum(count, best)
    bg = np.stack([mode//1024, mode//32 % 32, mode % 32], -1)*8+4
    return np.max(abs(frames-bg), axis=-1) > 24


def regions(mask):
    labels, _ = ndimage.label(ndimage.binary_fill_holes(ndimage.binary_closing(mask)))
    for i, box in enumerate(ndimage.find_objects(labels), 1):
        y, x = np.where(labels[box] == i)
        if len(y) >= 32:
            pixels = np.column_stack((x+box[1].start, y+box[0].start))+.5
            yield pixels, (pixels@DIR).max(0)


def project(xyz, matrix):
    p = xyz @ matrix[:, :3].T + matrix[:, 3]
    return p[:, :2]/np.maximum(p[:, 2:], 1.e-6), p[:, 2]


def observe(path, xyz, color):
    with np.load(path) as data:
        matrix = data['K'] @ data['V'][:3]
        frames = data['rgb']
        times = data['t']
    changed = evidence(frames)
    parts = [list(regions(im)) for im in changed]
    h, w = frames.shape[1:3]
    uv, depth = project(xyz, matrix)
    x, y = np.floor(uv).astype(int).T
    j = np.flatnonzero((depth > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h))
    z = np.full((h, w), np.inf)
    np.minimum.at(z, (y[j], x[j]), depth[j])
    j = j[depth[j] < z[y[j], x[j]]+.015]
    similar = abs(frames[0, y[j], x[j]]-color[j]*255).mean(1) < 45
    visible = np.zeros(len(xyz), bool)
    visible[j[similar]] = True
    proposals = []
    for pixels, _ in parts[0]:
        mask = np.zeros((h, w), bool)
        mask[tuple(pixels.astype(int).T[::-1])] = True
        subset = j[similar & mask[y[j], x[j]]]
        if len(subset) >= 16:
            proposals.append(subset)
    return matrix, times, parts, visible, proposals, changed


def initialize(obs, xyz):
    n = len(xyz)
    # Fuse connected *temporal evidence*, not clusters of static 3-D geometry.
    seen = np.sum([o[3] for o in obs], axis=0)
    proposals = [p for o in obs for p in o[4]]
    votes = np.bincount(np.concatenate(proposals), minlength=n) if proposals else np.zeros(n)
    confidence = votes/np.maximum(seen, 1)
    # Require independent rays to support the initial change. Visibility
    # determines affirmative votes; occluded points may share the silhouette.
    rays = np.zeros(n)
    for matrix, _, _, _, _, changed in obs:
        uv, depth = project(xyz, matrix)
        x,y = np.floor(uv).astype(int).T
        mask = ndimage.binary_dilation(changed[0],iterations=2)
        ok = (depth>0)&(x>=0)&(x<mask.shape[1])&(y>=0)&(y<mask.shape[0])
        rays[ok] += mask[y[ok], x[ok]]
    confidence[rays < min(2, len(obs))] = 0
    groups = []
    for p in sorted(proposals, key=len, reverse=True):
        s = set(p[confidence[p] > .5])
        if len(s) < 16:
            continue
        overlap = [len(g & s)/min(len(g),len(s)) for g in groups]
        if overlap and max(overlap) > .12:
            groups[np.argmax(overlap)].update(s)
        else:
            groups.append(s)
    labels = np.zeros(n, dtype=int)
    for k, g in enumerate(groups, 1):
        labels[list(g)] = k
    active = np.union1d([0], labels)
    return np.searchsorted(active, labels), confidence


def transform(points, pose):
    return points @ Rotation.from_rotvec(pose[3:]).as_matrix().T + pose[:3]


def support(points, matrix):
    return (project(points, matrix)[0] @ DIR).max(0)


def track(obs, xyz, labels):
    # Robustly align silhouettes in several directions. A single projected
    # outline cannot reliably constrain depth, so penalize acceleration.
    n = labels.max()
    poses = np.zeros((len(obs[0][1]), n, 6))
    pivots = np.zeros((n, 3))
    if n == 0:
        return poses, pivots
    local = []
    for i in range(n):
        p = xyz[labels == i+1]
        pivots[i] = p.mean(0)
        local.append(p-pivots[i])
    poses[0, :, :3] = pivots
    for frame in range(1, len(poses)):
        prev = poses[frame-1]
        guess = prev.copy()
        if frame > 1:
            guess += .95*(prev-poses[frame-2])
        matches = [[] for _ in range(n)]
        for matrix, _, parts, *_ in obs:
            if len(parts[frame]) < n:
                continue
            targets = np.stack([s for _,s in parts[frame]])
            predicted = np.stack([support(transform(p, g), matrix) for p,g in zip(local,guess)])
            cost = np.mean(abs(predicted[:,None]-targets), axis=2)
            for i,j in zip(*linear_sum_assignment(cost)):
                if cost[i,j] < 14:
                    matches[i].append((matrix, targets[j]))
        for i, p in enumerate(local):
            # A single silhouette can pull depth arbitrarily far during
            # occlusion. Keep the inertial prediction if angular size jumps.
            if len(matches[i]) == 1:
                m, target = matches[i][0]
                s = support(transform(p, guess[i]), m)
                if np.median(abs((target+np.roll(target,8)) / (s+np.roll(s,8))-1)) > .15:
                    matches[i].clear()

            def residual(q):
                pred = transform(p, q)
                err = [support(pred, m)-s for m,s in matches[i]]
                err = [e / (1 + (e/1.5)**2)**.25 for e in err]
                return np.concatenate([*err, (q[:3]-guess[i,:3])*60, (q[3:]-prev[i,3:])*18])
            poses[frame,i] = least_squares(residual, guess[i], max_nfev=12).x
    return poses, pivots


def infer(asset, clips, output):
    with np.load(asset) as cloud:
        xyz = cloud['xyz_m'].astype(float)
        obs = [observe(path, xyz, cloud['rgb']) for path in clips]
    times = obs[0][1]
    if not all(np.array_equal(o[1],times) for o in obs):
        raise ValueError('Synchronized clips required')
    initial, confidence = initialize(obs,xyz)
    poses, pivots = track(obs,xyz,initial)
    # Agreement of shared 3-D motion with RGB changes across views and time.
    weights = np.zeros(len(xyz))
    for k, pivot in enumerate(pivots):
        ids = np.flatnonzero(initial == k+1)
        hits = np.zeros(len(ids))
        counts = np.zeros(len(ids))
        for frame, q in enumerate(poses[:,k]):
            world = transform(xyz[ids]-pivot,q)
            for matrix, _, _, _, _, masks in obs:
                uv, depth = project(world,matrix)
                x,y = np.floor(uv).astype(int).T
                ok = (depth>0)&(x>=0)&(x<masks.shape[2])&(y>=0)&(y<masks.shape[1])
                hits[ok] += masks[frame,y[ok],x[ok]]
                counts += ok
        weights[ids] = hits/np.maximum(counts,1)
    labels = np.where(weights >= .5, initial, 0)
    refined = refine(clips,xyz,labels,poses,pivots,project)
    with Path(output).open('xb') as f:
        np.savez_compressed(f, labels=labels, confidence=confidence, initial=initial,
                            motion_support=weights, poses=refined, outline=poses, pivots=pivots, t=times)
    print(output, np.bincount(initial), np.bincount(labels), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('asset')
    parser.add_argument('output')
    parser.add_argument('clips', nargs='+')
    args = parser.parse_args()
    infer(args.asset, args.clips, args.output)
