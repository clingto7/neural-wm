"""Genesis rigid parameter connectivity test with a velocity positive control."""
import genesis as gs
import torch

gs.init(backend=gs.cpu, logging_level="warning")
scene = gs.Scene(sim_options=gs.options.SimOptions(dt=1/240, requires_grad=True),
                 show_viewer=False)
scene.add_entity(gs.morphs.Plane(), material=gs.materials.Rigid(friction=.01))
box = scene.add_entity(gs.morphs.Box(size=(.4, .3, .1), pos=(0., 0., .05)),
                       material=gs.materials.Rigid(friction=.25))
scene.build()
print("built")


def probe(m, ratio, grad):
    scene.reset()
    mass, friction, speed = [torch.tensor([x], dtype=gs.tc_float, device=gs.device,
                                        requires_grad=grad) for x in (m, ratio, 3.)]
    for name, setter, param in (("mass", box.set_mass, mass),
                                ("friction ratio", box.set_friction_ratio, friction)):
        try:
            setter(param)
        except gs.GenesisException as exc:
            if "Gradients with respect to model parameters" not in str(exc):
                raise
            print(name, "rejected:", exc)
            # Keep the forward value to test the remaining inputs independently.
            setter(param.detach())
    box.set_dofs_velocity(speed, dofs_idx_local=[0])
    box.control_dofs_force([3.], dofs_idx_local=[0])
    for _ in range(8):
        scene.step()
    x = box.get_pos()[0]
    print("position", x)
    if grad:
        scene.backward(x)
        print("mass, ratio, speed:", mass.grad, friction.grad, speed.grad)
    return x.item()


with torch.no_grad():
    for dx, dy in ((.1, 0.), (0., .1)):
        print("central", dx, dy, (probe(2.+dx, 1.+dy, False)-probe(2.-dx, 1.-dy, False))/.2)
probe(2., 1., True)
