"""Run in Blender background mode. Generate independent rigid-body RGB clips."""
import json
import math
from pathlib import Path
import subprocess
import sys
import bpy
from mathutils import Vector

OUT = Path(sys.argv[-1]).resolve()
OUT.mkdir(exist_ok=True, parents=True)


def body(obj, fixed, rgb, slope):
    bpy.ops.rigidbody.object_add()
    rb = obj.rigid_body
    rb.type = 'PASSIVE' if fixed else 'ACTIVE'
    rb.collision_shape = 'BOX' if fixed else 'SPHERE'
    rb.use_margin = True
    rb.collision_margin = 0.
    rb.restitution = 1. if fixed else .72
    rb.friction = rb.linear_damping = rb.angular_damping = 0.
    rb.mass = .8
    rb.use_deactivation = False
    # Match the known vertex colour field in lunar_render.py; no lighting fit.
    attr = obj.data.color_attributes.new(name='tint',type='FLOAT_COLOR',domain='POINT')
    for v in obj.data.vertices:
        attr.data[v.index].color = (*(a+b*x for a,b,x in zip(rgb,slope,v.co)),1.)
    mat = bpy.data.materials.new('emissive')
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    color = nodes.new('ShaderNodeVertexColor')
    color.layer_name = 'tint'
    emit = nodes.new('ShaderNodeEmission')
    mat.node_tree.links.new(color.outputs[0],emit.inputs[0])
    mat.node_tree.links.new(emit.outputs[0],nodes.get('Material Output').inputs[0])
    obj.data.materials.append(mat)


def clip(name, angle, z):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.gravity = (0,0,-3.71)
    s.frame_start, s.frame_end = 1,46
    s.render.fps = 30
    s.render.engine = 'CYCLES'
    s.cycles.samples = 4
    s.cycles.use_denoising = False
    s.cycles.device = 'CPU'
    s.view_settings.view_transform = 'Raw'
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = 384,192,100
    s.render.image_settings.file_format = 'PNG'
    s.render.image_settings.color_mode = 'RGB'
    s.render.dither_intensity = 0
    s.world = bpy.data.worlds.new('black')
    s.world.color = (0.,0.,0.)
    bpy.ops.object.camera_add()
    cam = s.camera = bpy.context.object
    cam.data.type = 'ORTHO'
    cam.data.ortho_scale = 4.5
    cam.location = Vector((.75,0,.57/.877))+Vector((0,-.877,.48))*8
    cam.rotation_euler = (math.atan2(.877,.48),0,0)
    bpy.ops.mesh.primitive_cube_add(size=1,location=(.75,0,.15))
    plate = bpy.context.object
    plate.scale = (.4,.3,.1)
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    plate.rotation_euler.y = math.radians(angle)
    body(plate,True,(.24,.60,.82),(.6,.7,2.))
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3,radius=.08,location=(.75,0,z))
    ball = bpy.context.object
    body(ball,False,(.88,.52,.18),(-.8,-1.2,1.8))
    s.rigidbody_world.substeps_per_frame = 8
    s.rigidbody_world.solver_iterations = 20
    s.rigidbody_world.point_cache.frame_end = 46
    s.render.filepath = str(OUT/name/'frame')
    if name == 'train':
        bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'ramp.blend'))
    trace = []
    for frame in range(1,47):
        s.frame_set(frame)
        trace.append(list(ball.matrix_world.translation))
    print(name,trace[::6],flush=True)
    (OUT/(name+'.json')).write_text(json.dumps(trace))
    s.frame_set(1)
    bpy.ops.render.render(animation=True)
    subprocess.run(['ffmpeg','-loglevel','error','-y','-framerate','30','-start_number','1',
                    '-i',str(OUT/name/'frame%04d.png'),'-c:v','libx264rgb','-crf','0',
                    str(OUT/(name+'.mp4'))],check=True)


for case in [('train',15,1.25),('reverse',-15,1.25),('lower',15,.9),('steep',25,1.5)]:
    clip(*case)
