"""Planar compliant point contact, SI, 100 Hz measured tool path."""
import torch
from m33 import rotation


def rollout(boxes, origin, tcp, values):
    t = lambda v: torch.as_tensor(v,dtype=torch.float64)
    mass, inertia, bounce, table, grip = [t(values[k]) for k in
        ('mass','Izz','tool_restitution','table_friction','tool_friction')]
    com = torch.stack([t(values[k]) for k in ('com_x','com_y')])
    center = (boxes[:,:2]+boxes[:,3:5])/2
    half = (boxes[:,3:5]-boxes[:,:2])/2
    xy, yaw = origin[:2], t(0.)
    velocity, spin = xy*0., yaw
    poses = [(xy,yaw)]
    dt, stiffness = .01, 4000.
    perp = lambda v: torch.stack((-v[1],v[0]))
    # Smooth drag with Coulomb force scale and support radius of gyration.
    radius = (inertia/mass).sqrt()
    for p, delta in zip(tcp[:-1],tcp.diff(dim=0)):
        rot = rotation(yaw)
        offset = (p[:2]-xy)@rot-center
        outside = offset.abs()-half
        distance = outside.clamp_min(0).norm(dim=1)+outside.amax(1).clamp_max(0)
        z = p[2]-origin[2]
        gap = torch.maximum(boxes[:,2]-z,z-boxes[:,5])-.024
        idx = torch.maximum(distance-.012,gap).argmin()
        penetration = .012-distance[idx]
        gate = torch.sigmoid(penetration/.0008)*torch.sigmoid(-gap[idx]/.001)
        normal = -offset[idx].sign()*torch.softmax(outside[idx]/.001,dim=0)
        normal = rot @ (normal/normal.norm().clamp_min(1e-8))
        tangent = perp(normal)
        r = p[:2]+.012*normal-xy-rot@com
        lever = perp(r)
        rel = delta[:2]/dt-velocity-spin*lever
        approach = rel@normal
        # The assumed finite tool stiffness breaks rigid mass-scale invariance.
        # A nonzero mass derivative is not evidence that mass is observable.
        inv = 1/mass+(lever@normal).square()/inertia+1/(stiffness*dt**2)
        jn = gate*((1+bounce)*approach+.45*penetration/dt).clamp_min(0)/inv
        jt = grip*jn*torch.tanh((rel@tangent)/.05)
        impulse = normal*jn+tangent*jt
        velocity = velocity+impulse/mass
        spin = spin+lever@impulse/inertia
        speed = (velocity.square().sum()+(spin*radius).square()+.005**2).sqrt()
        retention = speed/(speed+table*9.81*dt)
        velocity, spin = velocity*retention, spin*retention
        new_yaw = yaw+dt*spin
        xy = xy+rot@com+dt*velocity-rotation(new_yaw)@com
        yaw = new_yaw
        poses.append((xy,yaw))
    return poses
