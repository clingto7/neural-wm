"""Virtual RGB-D camera. Reference geometry stays inside Blender."""
from pathlib import Path
import sys
import bpy
import numpy as np

assets,out = map(Path,sys.argv[-2:])
sys.path.insert(0,str(assets))
import room,props

out.mkdir(exist_ok=True,parents=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.world = bpy.data.worlds.new('Sky')
s.world.color = (.32,.37,.45)
table = room.build()
items = props.build()
bpy.ops.mesh.primitive_cube_add(size=1,location=(-.49,-.13,.685))
tool = bpy.context.object
tool.dimensions = (.12,.12,.3)
bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
cut = table.modifiers.new('Through hole','BOOLEAN')
cut.operation = 'DIFFERENCE'
cut.object = tool
bpy.context.view_layer.objects.active = table
bpy.ops.object.modifier_apply(modifier=cut.name)
bpy.data.objects.remove(tool,do_unlink=True)
bpy.ops.object.camera_add(location=(0,0,2.4))
s.camera = bpy.context.object
s.camera.data.type = 'ORTHO'
s.camera.data.ortho_scale = 1.90
s.render.engine = 'CYCLES'
s.cycles.samples = 8
s.cycles.max_bounces = 3
s.cycles.use_denoising = True
w,h = 380,220
s.render.resolution_x,s.render.resolution_y,s.render.resolution_percentage = w,h,100
s.render.image_settings.file_format = 'PNG'
s.render.image_settings.color_mode = 'RGB'
s.render.image_settings.color_depth = '8'
for i,remove in enumerate([0,3,4,1]):
    if remove:
        for obj in items:
            if obj.pass_index==remove:
                obj.location.z += 3.
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    # Full-scene optical range. Hidden surfaces and IDs are never exported.
    depth = np.full((h,w),np.nan,np.float32)
    for v in range(h):
        for u in range(w):
            hit,p,*_ = s.ray_cast(deps,((u+.5-w/2)*.005,(h/2-v-.5)*.005,2.4),(0,0,-1),distance=3.)
            if hit:
                depth[v,u] = 2.4-p.z
    np.save(out/f'z{i}.npy',depth)
    print(i,depth[135,92],depth[129,233],depth[69,281],flush=True)
    s.render.filepath = str(out/f'rgb{i}.png')
    bpy.ops.render.render(write_still=True)
