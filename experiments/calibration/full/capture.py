"""Blender 5.2 adapter for interactive-gs 4b8a467 full joint capture."""
import sys,math,ast
from pathlib import Path
import numpy as np
import bpy
from mathutils import Matrix

assets,out=map(Path,sys.argv[-2:])
sys.path.insert(0,str(assets))
import room,props
from scene import camera,HOME
# Reuse the same view sequence without importing Blender 4's compositor setup.
tree=ast.parse((assets/'capture.py').read_text())
views_node=next(f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name=='views')
exec(compile(ast.Module(body=[views_node],type_ignores=[]),'views','exec'))
bpy.ops.wm.read_factory_settings(use_empty=True)
s=bpy.context.scene
s.world=bpy.data.worlds.new('Sky')
s.world.color=(.32,.37,.45)
table=room.build()
props.build()
bpy.ops.mesh.primitive_cube_add(size=1,location=(-.49,-.13,.685))
tool=bpy.context.object
tool.dimensions=(.12,.12,.3)
bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
cut=table.modifiers.new('Through hole','BOOLEAN')
cut.operation='DIFFERENCE'
cut.object=tool
bpy.context.view_layer.objects.active=table
bpy.ops.object.modifier_apply(modifier=cut.name)
bpy.data.objects.remove(tool,do_unlink=True)
bpy.ops.object.camera_add()
cam=s.camera=bpy.context.object
cam.data.sensor_fit='HORIZONTAL'
cam.data.clip_start=.025
s.render.engine='CYCLES'
s.cycles.samples=8
s.cycles.max_bounces=4
s.cycles.use_denoising=True
s.render.use_persistent_data=True
s.render.resolution_percentage=100
s.render.resolution_x,s.render.resolution_y=800,450
s.view_layers[0].use_pass_z=True
s.view_layers[0].use_pass_object_index=True
for i,(eye,target,f) in enumerate(views('joint',160)):
    path=out/f'{i:04d}'
    if path.with_suffix('.npz').exists():continue
    V,K=camera(eye,target,800,450,f)
    cam.matrix_world=Matrix((np.linalg.inv(V)@np.diag([1,-1,-1,1])).tolist())
    cam.data.lens=f*cam.data.sensor_width
    s.render.image_settings.media_type='MULTI_LAYER_IMAGE'
    s.render.image_settings.file_format='OPEN_EXR_MULTILAYER'
    s.render.image_settings.color_depth='32'
    s.render.filepath=str(path)+'.exr'
    bpy.ops.render.render(write_still=True)
    s.render.image_settings.media_type='IMAGE'
    s.render.image_settings.file_format='PNG'
    s.render.image_settings.color_mode='RGB'
    s.render.image_settings.color_depth='8'
    bpy.data.images['Render Result'].save_render(str(path)+'.png',scene=s)
    np.savez(str(path)+'.cam.npz',V=V,K=K)
