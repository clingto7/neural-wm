"""Combine timed control and sensor capture without exposing servo telemetry."""


class Station:
    def __init__(self, sensors, trajectory):
        self.sensors = sensors
        self.execute = trajectory

    def extensions(self):
        # Only the sensor interface and budgeted trajectory are public.
        return dict(self.sensors.extensions(), trajectory=self.trajectory)

    def trajectory(self, request, rig, record, *, samples=None, after_tick=None):
        # The lifecycle keeps this buffer even if an incident interrupts execution.
        if samples is None:
            samples = {}
        samples.update(encoder=[], top=[], wrist=[])

        def sample():
            for key, packet in self.sensors.snapshot().items():
                channel = samples[key]
                if not channel or packet["time_s"] > channel[-1]["time_s"]:
                    channel.append(packet)

        def capture(t, velocity, encoders):
            record(t, velocity, encoders)
            # Absolute clock keeps sampling independent of command segmentation.
            if round(t * 1000) % 10 == 0:
                sample()
            if after_tick is not None:
                after_tick()

        sample()
        reply = self.execute(request, rig, capture)
        if reply.get("ok"):
            reply = dict(reply, samples=samples)
        return reply


def main():
    import sys
    from pathlib import Path
    from m21_panda import PandaRig
    from m21_server import serve
    from m22_server import PandaDevice, arguments
    from m22_sensors import Sensors
    from m23_trajectory import PandaPlant, Trajectories

    parser = arguments()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--budget-s", type=float, required=True)
    args = parser.parse_args()
    rig = PandaRig(args.panda)
    device = PandaDevice(rig)
    try:
        sensors = Sensors(device, args.profile, args.seed, ready_at_reset=True)
        control = Trajectories(PandaPlant(rig), args.budget_s)
        endpoint = Station(sensors, control.settled)
        with args.audit.open("x") as audit:
            serve(rig, sys.stdin, sys.stdout, audit, extensions=endpoint.extensions())
    finally:
        device.renderer.close()


if __name__ == "__main__":
    main()
