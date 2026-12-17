"""Render independent Blender reference clips without modifying the asset repo."""
import json
from pathlib import Path
import subprocess
import sys
import bpy
import numpy as np
from mathutils import Matrix

assets,out = map(Path,sys.argv[-2:])
sys.path[:0] = [str(Path(__file__).parent),str(assets)]
import props
import room
from scene import camera
from room_cases import CASES, FPS, N, W, H, TARGET


def rigid(obj,kind,shape,e):
    bpy.context.view_layer.objects.active = obj
    bpy.ops.rigidbody.object_add()
    rb = obj.rigid_body
    rb.type, rb.collision_shape = kind, shape
    rb.mass = .18
    rb.use_margin = True
    rb.collision_margin = 0.
    rb.linear_damping = rb.angular_damping = rb.friction = 0.
    rb.restitution = e
    rb.use_deactivation = False


def generate(name,gap,eye):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.world = bpy.data.worlds.new('Sky')
    s.world.color = (.32,.37,.45)
    table = room.build()
    items = props.build()
    if '--revealed' in sys.argv:
        for obj in items:
            if obj.pass_index in (1,4):
                obj.hide_render = True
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
    if '--lift' in sys.argv:
        from room_cases import LIFT
        for o in items:
            if o.pass_index==4:
                start = tuple(o.location)
                for k in range(9):
                    o.location = tuple(a+b*k/8 for a,b in zip(start,LIFT))
                    o.keyframe_insert(data_path='location',frame=k+1)
    ball,ring = [o for o in items if o.pass_index==3]
    ball.location.z += gap
    ring.parent = ball
    ring.location = (0,0,0)
    bpy.ops.object.select_all(action='DESELECT')
    rigid(table,'PASSIVE','BOX',1.)
    rigid(ball,'ACTIVE','SPHERE',.76)
    spin = '--spin' in sys.argv
    if spin:
        from spin_cases import SHOTS
        speed = SHOTS[name][1]
        table.rigid_body.friction = .25
        ball.rigid_body.friction = .08
        for f in (1,2,3):
            ball.location.x = .11+(f-3)*speed/FPS
            ball.keyframe_insert(data_path='location',frame=f)
        for f in (3,4):
            ball.rigid_body.kinematic = f==3
            ball.keyframe_insert(data_path='rigid_body.kinematic',frame=f)
    s.gravity = (0,0,-9.81)
    s.frame_start,s.frame_end = 1,N+2*spin
    s.render.fps = FPS
    s.rigidbody_world.substeps_per_frame = 8
    s.rigidbody_world.solver_iterations = 20
    s.rigidbody_world.point_cache.frame_end = s.frame_end
    bpy.ops.object.camera_add()
    cam = s.camera = bpy.context.object
    V,_ = camera(eye,TARGET,W,H)
    cam.matrix_world = Matrix((np.linalg.inv(V)@np.diag([1,-1,-1,1])).tolist())
    cam.data.sensor_fit = 'HORIZONTAL'
    cam.data.lens = .95*cam.data.sensor_width
    s.render.engine = 'CYCLES'
    s.cycles.device = 'CPU'
    s.cycles.samples = 6
    s.cycles.max_bounces = 4
    s.cycles.use_denoising = True
    s.render.use_persistent_data = True
    s.render.resolution_x,s.render.resolution_y,s.render.resolution_percentage = W,H,100
    s.render.image_settings.file_format = 'PNG'
    s.render.image_settings.color_mode = 'RGB'
    s.render.filepath = str(out/name/'frame')
    if name=='train':
        bpy.ops.wm.save_as_mainfile(filepath=str(out/'room.blend'))
    trace = []
    for frame in range(1,s.frame_end+1):
        s.frame_set(frame)
        if not spin or frame>=3:
            trace.append(list(ball.matrix_world.translation) + (list(ball.matrix_world.to_quaternion()) if spin else []))
    if '--stage-grid' in sys.argv:
        with (out/(name+'.json')).open('x') as file:
            json.dump(trace,file)
        print(name,trace[-1][:3],flush=True)
        return
    if '--trace' in sys.argv:
        print(name,trace[:2],trace[12],trace[-1])
        return
    print(name,trace[::5],flush=True)
    (out/(name+'.json')).write_text(json.dumps(trace))
    s.frame_set(1)
    bpy.ops.render.render(animation=True)
    subprocess.run(['ffmpeg','-loglevel','error','-y','-framerate',str(FPS),'-start_number',str(1+2*spin),
                    '-i',str(out/name/'frame%04d.png'),'-c:v','libx264rgb','-crf','0',
                    str(out/(name+'.mp4'))],check=True)


out.mkdir(parents=True,exist_ok=True)
cases = CASES
if '--spin' in sys.argv:
    from spin_cases import SHOTS
    if '--stage-grid' in sys.argv:
        if '--credit' in sys.argv:
            from credit.actions import ACTIONS
        else:
            from stages.actions import ACTIONS
        # The three original actions are parity checks, excluded from the grid.
        home = SHOTS['train'][2]
        SHOTS.clear()
        SHOTS.update({k:(h,v,home) for k,(h,v) in ACTIONS.items()})
        SHOTS.update(verify_train=(.44,.67,home),verify_slow=(.285,.48,home),
                     verify_roll=(0.,.56,home))
    cases = {k:(h,v) for k,(h,_,v) in SHOTS.items()}
for case,(height,view) in cases.items():
    generate(case,height,view)
