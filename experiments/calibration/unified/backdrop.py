"""Bake static views from the exact cells used to build the simulation."""
import sys,json
from pathlib import Path
import bpy
from mathutils import Vector

assets,out = map(Path,sys.argv[-2:])
sys.path.insert(0,str(assets))
import room,props

bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.world = bpy.data.worlds.new('Sky')
s.world.color = (.32,.37,.45)
table = room.build()
wood = table.data.materials[0]
bpy.data.objects.remove(table,do_unlink=True)
for obj in props.build():
    if obj.pass_index not in (2,5):
        bpy.data.objects.remove(obj,do_unlink=True)
bpy.ops.object.camera_add()
cam = s.camera = bpy.context.object
cam.data.type = 'ORTHO'
s.render.engine = 'CYCLES'
s.cycles.samples = 5
s.cycles.max_bounces = 3
s.cycles.use_denoising = True
s.render.resolution_x,s.render.resolution_y,s.render.resolution_percentage = 960,564,100
s.render.image_settings.file_format = 'PNG'
s.render.image_settings.color_mode = 'RGB'
s.render.image_settings.color_depth = '8'
views = []
for eye,span,target in [((0,-2.5,2.45),2.26,.864),((1.6,-2.15,2.65),2.56,.86),((0,0,2.65),2.04,.72)]:
    cam.location = eye
    cam.rotation_euler = (Vector((0,0,target))-cam.location).to_track_quat('-Z','Y').to_euler()
    bpy.context.view_layer.update()
    views.append(dict(eye=eye,span=span,rotation=list(cam.rotation_euler),axes=[list(r) for r in cam.matrix_world.to_3x3().transposed()]))
(out/'views.json').write_text(json.dumps(views))
for i in [3,0,1,2]:
    meta = json.loads((out/f'map{i}.json').read_text())
    mat = bpy.data.materials.new('observed')
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    tex = nodes.new('ShaderNodeTexImage')
    tex.image = bpy.data.images.load(str(out/f'tex{i}.png'))
    mat.node_tree.links.new(tex.outputs['Color'],nodes.get('Principled BSDF').inputs['Base Color'])
    blocks = []
    for x,y,z,a,b,c in meta['boxes']:
        obj = room._box('observed support',(x,y,z),(2*a,2*b,2*c),wood)
        obj.data.materials.append(mat)
        uv = obj.data.uv_layers.new()
        for poly in obj.data.polygons:
            if poly.normal.z>.9:
                poly.material_index = 1
            for j in poly.loop_indices:
                p = obj.data.vertices[obj.data.loops[j].vertex_index].co
                uv.data[j].uv = (.5+(p.x+x)/1.9,.5+(p.y+y)/1.1)
        blocks.append(obj)
    for k,view in enumerate(views):
        cam.location,cam.rotation_euler,cam.data.ortho_scale = view['eye'],view['rotation'],view['span']
        s.render.filepath = str(out/f'room{i}-{k}.png')
        bpy.ops.render.render(write_still=True)
    for obj in blocks:
        bpy.data.objects.remove(obj,do_unlink=True)
