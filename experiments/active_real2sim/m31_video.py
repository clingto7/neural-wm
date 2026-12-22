"""Render a deterministic slide of the exported estimated world (MuJoCo + ffmpeg)."""
import argparse
from pathlib import Path
import subprocess

import mujoco as mj


def render(directory):
    model = mj.MjModel.from_xml_path(str(directory/'world.xml'))
    data = mj.MjData(model)
    cam = mj.MjvCamera()
    cam.lookat[:] = data.qpos[:3]
    cam.distance, cam.elevation, cam.azimuth = .6, -55, 85
    data.qvel[0] = .45
    mj.mj_forward(model, data)
    output = directory/'slide.mp4'
    command = ['ffmpeg', '-loglevel', 'error', '-n', '-f', 'rawvideo', '-pix_fmt',
               'rgb24', '-video_size', '320x240', '-framerate', '25', '-i', '-',
               '-pix_fmt', 'yuv420p', str(output)]
    with mj.Renderer(model, height=240, width=320) as renderer:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for frame in range(26):
                while data.time + 1e-9 < frame / 25:
                    mj.mj_step(model, data)
                mj.mj_forward(model, data)
                renderer.update_scene(data, camera=cam)
                encoder.stdin.write(renderer.render().tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError('ffmpeg failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    render(parser.parse_args().directory)
