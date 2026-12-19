"""Appearance-free entity IDs and a neutral background."""

import colorsys

import numpy as np

BACKGROUND = (139, 145, 151)


def color(i):
    return np.round(
        255 * np.array(colorsys.hsv_to_rgb((0.46 + 0.61803399 * i) % 1, 0.76, 0.9))
    ).astype(np.uint8)


def raster(o, entities, step, key):
    h, w = o["depth"].shape
    zbuf = np.full((h, w), np.inf)
    ids = np.zeros((h, w), np.int32)
    for i, body in enumerate(entities, 1):
        q = (body[key][step] - o["eye"]) @ o["camera"].T @ o["k"].T
        uv = q[:, :2] / q[:, 2:]
        for tri in body["faces"]:
            p = uv[tri]
            x, y = np.maximum(0, np.floor(p.min(0)).astype(int))
            u, v = np.minimum([w, h], np.ceil(p.max(0)).astype(int))
            if x >= u or y >= v:
                continue
            mat = np.c_[p, np.ones(3)]
            if abs(np.linalg.det(mat)) < 1e-10:
                continue
            yy, xx = np.mgrid[y:v, x:u]
            weights = np.stack(
                [xx + 0.5, yy + 0.5, np.ones_like(xx)], -1
            ) @ np.linalg.inv(mat)
            z = 1 / np.maximum(weights @ (1 / q[tri, 2]), 1e-9)
            dst = zbuf[y:v, x:u]
            inside = (weights.min(-1) >= 0) & (z < dst)
            dst[inside] = z[inside]
            ids[y:v, x:u][inside] = i
    return ids
