"""Blender-only synthetic oracle. Two separate toys on a sloped plane."""

import sys
from pathlib import Path

import bpy
import numpy as np
import OpenImageIO as oiio
from mathutils import Matrix, Vector

root = Path(sys.argv[-1])
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.render.engine = "CYCLES"
s.cycles.samples = 16
s.cycles.use_denoising = False
s.render.resolution_x, s.render.resolution_y = 512, 320
s.render.resolution_percentage = 100
s.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
s.view_layers[0].use_pass_object_index = True
s.view_layers[0].use_pass_z = True
s.world = bpy.data.worlds.new("Sky")
s.world.color = (0.5, 0.5, 0.5)
eye = np.array([0.18, -1.24, 0.80])
bpy.ops.object.camera_add(location=eye)
s.camera = bpy.context.object
s.camera.rotation_euler = (
    Vector(np.array([0, 0, 0.17]) - eye).to_track_quat("-Z", "Y").to_euler()
)
s.camera.data.lens = 660 * s.camera.data.sensor_width / 512
bpy.context.view_layer.update()
cam = np.diag([1, -1, -1]) @ np.array(s.camera.matrix_world.to_3x3()).T
bpy.ops.object.light_add(type="AREA", location=(-0.38, -0.55, 1.3))
bpy.context.object.data.energy = 19
bpy.context.object.data.size = 0.8


def material(color):
    m = bpy.data.materials.new("cloth")
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = 0.94
    return m


rot = Matrix.Rotation(np.deg2rad(7), 3, "Y")
bpy.ops.mesh.primitive_plane_add(size=10)
plane = bpy.context.object
plane.rotation_euler = rot.to_euler()
plane.data.materials.append(material((0.44, 0.55, 0.49)))
parents = []
for i in range(2):
    obj = bpy.data.objects.new("toy", None)
    s.collection.objects.link(obj)
    obj.rotation_euler = rot.to_euler()
    parents.append(obj)
brown = (0.43, 0.17, 0.052)
tan = (0.93, 0.62, 0.31)
dark = (0.018, 0.008, 0.004)


def part(x, y, z, rx, ry, rz, color, idx=0):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=20)
    obj = bpy.context.object
    obj.parent = parents[idx]
    obj.location = (x, y, z)
    obj.scale = (rx, ry, rz)
    obj.pass_index = idx + 1
    obj.data.materials.append(material(color))
    bpy.ops.object.shade_smooth()
    return obj


part(0, 0, 0.089, 0.073, 0.059, 0.084, brown)
part(0, -0.045, 0.084, 0.048, 0.021, 0.054, tan)
part(0, 0, 0.195, 0.093, 0.076, 0.083, brown)
for sign in (-1, 1):
    part(0.088 * sign, 0.0, 0.10, 0.032, 0.039, 0.061, brown).rotation_euler.y = (
        -sign * 0.52
    )
    part(0.05 * sign, -0.037, 0.034, 0.041, 0.058, 0.034, brown)
    part(0.05 * sign, -0.086, 0.034, 0.025, 0.013, 0.022, tan)
    part(0.073 * sign, 0.0, 0.257, 0.038, 0.024, 0.038, brown)
    part(0.073 * sign, -0.019, 0.257, 0.023, 0.009, 0.023, tan)
    part(0.035 * sign, -0.071, 0.212, 0.009, 0.009, 0.011, dark)
    part(0.035 * sign - 0.002, -0.079, 0.216, 0.003, 0.003, 0.003, (1, 1, 1))
part(0, -0.072, 0.174, 0.046, 0.026, 0.032, tan)
part(0, -0.097, 0.185, 0.016, 0.009, 0.011, dark)
part(0, -0.015, 0.143, 0.071, 0.061, 0.013, (0.58, 0.018, 0.02))
ball = part(0, 0, 0.068, 0.068, 0.068, 0.068, (0.05, 0.15, 0.57), 1)
ball.data.materials.append(material((0.96, 0.72, 0.08)))
for poly in ball.data.polygons:
    if abs(poly.center.z) < 0.29:
        poly.material_index = 1
parents[1].location = rot @ Vector((0.21, 0, 0))
rgb = []
labels = []
states = []
z = 0.143
v = 0.0
dx = 0.0
vx = 0.0
dt = 1 / 960
g = np.array(rot).T @ np.array([0.0, 0.0, -9.81])
path = root / "frame.exr"
for frame in range(31):
    states.append((dx, z))
    parents[0].location = rot @ Vector((-0.155 + dx, 0, max(z, 0)))
    parents[0].scale = (1, 1, 1 + min(z, 0) / 0.295)
    s.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    im = oiio.ImageInput.open(str(path))
    names = list(im.spec().channelnames)
    pixels = im.read_image()
    j = 1
    while im.seek_subimage(j, 0):
        names.extend(im.spec().channelnames)
        pixels = np.concatenate((pixels, im.read_image()), axis=2)
        j += 1
    im.close()

    def channel(key, names=names, pixels=pixels):
        return pixels[:, :, next(i for i, n in enumerate(names) if key in n)]

    if not frame:
        depth = channel(".Depth.")
    labels.append(channel(".Object Index.").astype("uint8"))
    rgb.append(
        np.uint8(
            255
            * np.clip(np.stack([channel(".Combined." + c) for c in "RGB"], -1), 0, 1)
            ** (1 / 2.2)
        )
    )
    for _ in range(32):
        force = max(0.0, -1600 * z - 13 * v) if z < 0 else 0.0
        v += dt * (g[2] + force)
        vx = 0 if z <= 0 else vx + g[0] * dt
        z += v * dt
        dx += vx * dt
path.unlink()
np.savez_compressed(
    root / "observations.npz",
    rgb=np.array(rgb)[None],
    depth=depth,
    k=[[660.0, 0, 256], [0, 660.0, 160], [0, 0, 1]],
    eye=eye,
    camera=cam,
)
np.savez(root / "truth.npz", states=states, labels=labels, normal=np.array(rot)[:, 2])
