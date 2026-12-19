"""Blender Cycles reference RGB, direct instance pass and optical depth."""

import sys
from pathlib import Path

import bpy
import numpy as np
import OpenImageIO as oiio
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).parent))
from world import EYE, FPS, HALF, MATERIALS, TARGET, F, H, W

root = Path(sys.argv[-1])
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.render.engine = "CYCLES"
s.cycles.samples = 32
s.cycles.use_denoising = False
s.render.resolution_x, s.render.resolution_y = W, H
s.render.resolution_percentage = 100
s.render.fps = FPS
s.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
s.view_layers[0].use_pass_object_index = True
s.view_layers[0].use_pass_z = True
s.world = bpy.data.worlds.new("Studio")
s.world.color = (0.5, 0.5, 0.5)
bpy.ops.object.camera_add(location=EYE)
s.camera = bpy.context.object
s.camera.rotation_euler = Vector(TARGET - EYE).to_track_quat("-Z", "Y").to_euler()
s.camera.data.lens = F * s.camera.data.sensor_width / W
bpy.ops.object.light_add(type="AREA", location=(-0.45, -0.35, 1.8))
bpy.context.object.data.energy = 16
bpy.context.object.data.size = 1.2


def material(name, color):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = 0.83
    return mat


bpy.ops.mesh.primitive_plane_add(size=10)
bpy.context.object.data.materials.append(material("table", (0.72, 0.64, 0.53)))
if "--cup" in sys.argv:
    ref = np.load(root / "reference.npz")
    mesh = bpy.data.meshes.new("Ceramic")
    mesh.from_pydata(ref["vertices"].tolist(), [], ref["faces"].tolist())
    box = bpy.data.objects.new("Cup", mesh)
    s.collection.objects.link(box)
    box.data.materials.append(material("glaze", (0.025, 0.25, 0.48)))
else:
    bpy.ops.mesh.primitive_cube_add(size=2)
    box = bpy.context.object
    box.scale = HALF
    box.data.materials.append(material("carton", (0.04, 0.27, 0.39)))
    box.data.materials.append(material("lid", (0.93, 0.38, 0.07)))
    for face in box.data.polygons:
        if face.normal.z > 0.9:
            face.material_index = 1

box.rotation_mode = "QUATERNION"
box.pass_index = 1
keys = MATERIALS
if "--series" in sys.argv:
    from interventions import TRAIN

    keys = range(len(np.load(root / "series.npy")))
    bpy.ops.mesh.primitive_cube_add(size=2)
    barrier = bpy.context.object
    barrier.scale = (1, 0.01, 0.1)
    barrier.data.materials.append(material("stop", (0.47, 0.38, 0.29)))
for mu in keys:
    if "--series" in sys.argv:
        wall = TRAIN[mu % len(TRAIN)].wall
        barrier.hide_render = wall is None
        barrier.location = (0, (wall or 0) + 0.01, 0.1)
    frames, masks = [], []
    for i, pose in enumerate(np.load(root / f"poses-{mu}.npy")):
        box.location, box.rotation_quaternion = pose[:3], pose[3:]
        path = root / "frame.exr"
        s.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        im = oiio.ImageInput.open(str(path))
        names = list(im.spec().channelnames)
        pixels = im.read_image()
        part = 1
        while im.seek_subimage(part, 0):
            names.extend(im.spec().channelnames)
            pixels = np.concatenate((pixels, im.read_image()), axis=2)
            part += 1
        im.close()

        def channel(name, pixels=pixels, names=names):
            return pixels[:, :, next(k for k, n in enumerate(names) if name in n)]

        if i == 0:
            depth = channel(".Depth.")
        masks.append(channel(".Object Index.") > 0.5)
        rgb = np.stack([channel(".Combined." + c) for c in "RGB"], axis=-1)
        frames.append(np.uint8(255 * np.clip(rgb, 0, 1) ** (1 / 2.2)))
    assert np.min(np.sum(masks, axis=(1, 2))) > 100
    if np.mean(np.ptp(frames[0][masks[0]], axis=-1)) < 25:
        raise ValueError("Cycles did not render the colored material")
    np.savez_compressed(root / f"capture-{mu}.npz", rgb=frames, mask=masks, depth=depth)
path.unlink()
