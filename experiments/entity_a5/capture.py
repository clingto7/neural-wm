"""Private scene builder. Blender 5.2.2 and interactive-gs 4b8a467. SI units."""
import sys,json,math,time
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector
sys.dont_write_bytecode=True
assets,out=map(Path,sys.argv[-2:])
sys.path.insert(0,str(assets))
import room,props

if '--static' not in sys.argv and '--only' not in sys.argv:
    raise ValueError('Run each drop in a fresh Blender process via run.zsh')
solid='--solid' in sys.argv
out=out/('solid' if solid else 'open')
out.mkdir(parents=True,exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
s=bpy.context.scene
s.world=bpy.data.worlds.new('Sky')
s.world.color=(.32,.37,.45)
table=room.build()
items=props.build()
body,rim,coffee,handle=[o for o in items if o.pass_index==4]
cx,cy,_=body.location
if not solid:
    mat=body.data.materials[0]
    bpy.data.objects.remove(coffee,do_unlink=True)
    bpy.data.objects.remove(body,do_unlink=True)
    # Revolved closed shell, walls 8 mm and floor 12 mm. Keep lip and handle.
    verts,faces=[],[]
    N=64
    for radius,z in [(.074,.720),(.074,.881),(.066,.881),(.066,.732)]:
        for i in range(N):
            t=2*math.pi*i/N
            verts.append((radius*math.cos(t),radius*math.sin(t),z-.80))
    for j in range(3):
        for i in range(N):
            a=j*N+i
            b=j*N+(i+1)%N
            faces.append((a,b,b+N,a+N))
    faces.extend([tuple(reversed(range(N))),tuple(range(3*N,4*N))])
    mesh=bpy.data.meshes.new('Shell')
    mesh.from_pydata(verts,[],faces)
    mesh.update()
    body=bpy.data.objects.new('Vessel',mesh)
    s.collection.objects.link(body)
    body.location=(cx,cy,.80)
    body.data.materials.append(mat)

def rigid(obj,kind,shape,e):
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active=obj
    bpy.ops.rigidbody.object_add()
    rb=obj.rigid_body
    rb.type,rb.collision_shape=kind,shape
    rb.use_margin=True
    rb.collision_margin=0
    rb.mass=.035
    rb.restitution=e
    rb.linear_damping=rb.angular_damping=rb.friction=0.
    rb.use_deactivation=False

rigid(table,'PASSIVE','BOX',.82)
rigid(body,'PASSIVE','MESH',.85)
rigid(rim,'PASSIVE','MESH',.85)
if solid:
    rigid(coffee,'PASSIVE','MESH',.85)
s.render.fps=40
s.frame_start,s.frame_end=1,25
s.rigidbody_world.substeps_per_frame=48 if '--fine' in sys.argv else 12
s.rigidbody_world.solver_iterations=20
s.rigidbody_world.point_cache.frame_end=25
s.render.engine='CYCLES'
s.cycles.samples=3
s.cycles.max_bounces=3
s.cycles.use_denoising=True
s.render.use_persistent_data=True
s.cycles.seed=15
W,H=144,176
s.render.resolution_x,s.render.resolution_y=W,H
s.render.resolution_percentage=100
s.render.image_settings.file_format='PNG'
s.render.image_settings.color_mode='RGB'
bpy.ops.object.camera_add()
cam=s.camera=bpy.context.object
cam.data.type='ORTHO'
cam.data.ortho_scale=.48
cam.data.sensor_fit='HORIZONTAL'
def aim(angle):
    a=math.radians(angle)
    cam.location=(cx,cy-math.cos(a),.89+math.sin(a))
    cam.rotation_euler=(math.pi/2-a,0,0)
    bpy.context.view_layer.update()
def snap(path):
    s.render.filepath=str(path)
    bpy.ops.render.render(write_still=True)

if '--static' in sys.argv:
    for angle in [72,32]:
        aim(angle)
        snap(out/f'bg{angle}.png')
        deps=bpy.context.evaluated_depsgraph_get()
        M=cam.matrix_world.copy()
        ray=M.to_3x3()@Vector((0,0,-1))
        z=np.full((H,W),np.nan)
        for i in range(H):
            for j in range(W):
                org=M@Vector(((j+.5-W/2)*.48/W,(H/2-i-.5)*.48/W,0))
                hit,p,*_=s.ray_cast(deps,org,ray,distance=4.)
                if hit:
                    z[i,j]=(p-org).length
        np.savez(out/f'cam{angle}.npz',matrix=np.array(M),depth=z,pitch=.48/W)
    print('STATIC DONE')
else:
    # Each clip is separately reset; Blender frames 1..25 = video frames 0..24.
    cases=[(0,0,1.10),(-.035,.010,1.062),(.027,-.022,1.14),
           (-.116,-.024,1.11),(.071,.004,1.082),
           (.014,.019,1.07),(-.029,-.021,1.123),(.037,.014,1.095),
           (-.103,.051,1.055),(-.06,.006,1.115),
           (.0,-.041,1.151),(-.019,.034,1.092),(.042,0,1.045),
           (.013,-.012,1.132),(-.026,.018,1.077),(.006,.042,1.116)]
    if solid:
        cases=cases[:2]+cases[5:7]
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32,ring_count=16,radius=.016)
    ball=bpy.context.object
    bpy.ops.object.shade_smooth()
    ball.data.materials.append(props.paint('probe',(.015,.09,.8)))
    rigid(ball,'ACTIVE','SPHERE',.78)
    for idx,(dx,dy,z) in enumerate(cases):
        if '--only' in sys.argv and idx!=int(sys.argv[sys.argv.index('--only')+1]):
            continue
        s.frame_set(1)
        ball.location=(cx+dx,cy+dy,z)
        ball.keyframe_insert(data_path='location',frame=1)
        bpy.context.view_layer.update()
        trace=[]
        for i in range(1,26):
            s.frame_set(i)
            trace.append(list(ball.matrix_world.translation))
        print('TRACE',idx,np.array(trace)[::4].round(4).tolist(),flush=True)
        if '--trace' in sys.argv:
            continue
        folder=out/str(idx)
        folder.mkdir(exist_ok=True)
        np.save(folder/'oracle.npy',trace)
        np.save(folder/'release.npy',[cx+dx,cy+dy,z])
        for angle in [72,32]:
            aim(angle)
            for i in [0,*range(7,25)]:
                s.frame_set(i+1)
                assert np.max(np.abs(np.array(ball.matrix_world.translation)-trace[i]))<1e-5, (idx,angle,i)
                snap(folder/f'v{angle}-{i}.png')
