"""Combine timed control and sensor capture without exposing servo telemetry."""


class Station:
    def __init__(self, sensors, trajectory):
        self.sensors = sensors
        self.execute = trajectory

    def extensions(self):
        # Only the sensor interface and budgeted trajectory are public.
        return dict(self.sensors.extensions(), trajectory=self.trajectory)

    def trajectory(self, request, rig, record):
        samples = {key: [] for key in ("encoder", "top", "wrist")}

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

        sample()
        reply = self.execute(request, rig, capture)
        if reply.get("ok"):
            reply = dict(reply, samples=samples)
        return reply
