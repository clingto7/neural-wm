"""Render public operator JSONL only. One tick per 100 ms, plus labelled update holds."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont, ImageOps

if __package__:
    from .target_client import decode_camera
else:
    from target_client import decode_camera


BG, PANEL, WHITE, MUTED = '#101922', '#1b2936', '#f4f7fa', '#b6c8d7'
LIVE, MODEL = '#65e6ca', '#ffc779'
FIELDS = {'mass':'Mass (kg)', 'Izz':'Izz (kg m2)', 'tool_restitution':'Restitution', 'table_friction': 'Table friction', 'tool_friction': 'Tool friction',
          'com_x': 'COM X (m)', 'com_y': 'COM Y (m)'}


@lru_cache(None)
def font(size, bold):
    for name in (('Arial Bold.ttf', 'DejaVuSans-Bold.ttf') if bold else
                 ('Arial.ttf', 'DejaVuSans.ttf')):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def ticks(reply):
    """Match jittered samples to nearest nominal tick, without filling camera gaps."""
    samples = reply.get('samples')
    if samples is None:
        if 'encoder' not in reply:
            return
        samples = {key: [reply[key]] for key in ('encoder', 'top', 'wrist')}
    cameras = {key: {round(p['time_s'] * 10): p for p in samples[key]}
               for key in ('top', 'wrist')}
    indices = set(cameras['top']) | set(cameras['wrist'])
    if indices:
        for i in range(min(indices), max(indices) + 1):
            enc = min(samples['encoder'], key=lambda p: abs(p['time_s'] - i / 10),
                      default=None)
            if enc and abs(enc['time_s'] - i / 10) > .05:
                enc = None
            yield i, enc, [cameras[key].get(i) for key in ('top', 'wrist')]


def compose(phase, motion, tick, enc, packets, preview, update, number):
    image = Image.new('RGB', (1280, 720), BG)
    draw = ImageDraw.Draw(image)

    def label(x, y, value, size=20, color=WHITE, bold=False):
        draw.text((x, y), value, font=font(size, bold), fill=color, anchor='lt')

    label(28, 24, 'PANDA    /    SIMULATED TABLETOP', 17, MUTED, True)
    label(26, 56, phase, 34, WHITE, True)
    label(480, 65, f'Trajectory {motion}' if motion else 'Initial view', 24)
    label(952, 61, f'Phase time   {tick / 10:6.1f} s', 25, LIVE, True)
    for x, name, packet in zip((28, 490), ('TOP', 'WRIST'), packets):
        label(x, 118, name + '    /    OBSERVED RGB', 17, LIVE, True)
        draw.rectangle((x, 150, x + 447, 597), fill=PANEL)
        if packet:
            label(x + 318, 117, f"{packet['time_s']:.4f} s", 18, MUTED)
            rgb, _ = decode_camera(packet)
            frame = ImageOps.contain(Image.fromarray(rgb), (448, 448))
            image.paste(frame, (x + (448-frame.width)//2, 150 + (448-frame.height)//2))
        else:
            label(x + 130, 365, 'No frame at this tick', 20, MUTED)
    label(28, 631, 'ENCODER    /    TOOL CENTER IN WORLD COORDINATES', 17, LIVE, True)
    if enc:
        xyz = [row[3] * 1000 for row in enc['world_T_tcp'][:3]]
        label(28, 665, '      '.join(f'{axis}  {v:+.1f} mm' for axis, v in zip('XYZ', xyz)), 23)
        label(760, 666, f"{enc['time_s']:.4f} s", 20, MUTED)
    else:
        label(28, 665, 'No encoder sample near this tick', 21, MUTED)

    draw.rectangle((952, 110, 1252, 690), fill=PANEL)
    if preview:
        label(968, 132, 'PREDICTED DIVERGENCE', 17, MODEL, True)
        label(968, 165, f"Peak mask XOR   {preview['peak_mask_xor_cells']}", 20)
        label(968, 196, f"cells on a {1000 * preview['grid_m']:g} mm grid", 18, MUTED)
    else:
        label(968, 132, 'CAMERA REPLAY', 18, LIVE, True)
        label(968, 166, '10 Hz   /   phase-local clock', 19)
    if update:
        label(968, 238, f'FIT {number}    /    PAUSED', 18, MODEL, True)
        label(968, 266, 'Parameter', 16, MUTED)
        label(1070, 266, 'Estimate', 16, MUTED)
        label(1162, 266, 'Change', 16, MUTED)
        for j, branch in enumerate(update['branches']):
            y = 304 + j * 126
            label(968, y, f"H{j+1}    {branch['status']}", 17, MODEL, True)
            for k, field in enumerate(branch['sensitivity']):
                a, b = branch['before'][field], branch['after'][field]
                label(968, y + 21 + k * (14 if len(branch['sensitivity'])>4 else 23), FIELDS[field], 13, MUTED)
                label(1070, y + 21 + k * (14 if len(branch['sensitivity'])>4 else 23), f'{b:.5g}', 13)
                label(1162, y + 21 + k * (14 if len(branch['sensitivity'])>4 else 23), f'{b-a:+.3g}', 15, MODEL if a != b else MUTED)
    else:
        label(968, 256, 'REPLAY NOTES', 17, MUTED, True)
        for j, line in enumerate(('Camera times are shown', 'above each image.', '',
                                  'Clock resets separate', 'experiment phases.', '',
                                  'Model estimates are', 'shown at update pauses.')):
            label(968, 292 + 30*j, line, 19)
    return image


def replay(trace, stream):
    phase, attempt = 'Exploration', 0
    motion = number = 0
    preview = last = sample = None
    cards = []

    def snapshot(image):
        return image.resize((768, 432), Image.Resampling.LANCZOS)

    with trace.open() as rows:
        for row in rows:
            entry = json.loads(row)
            event, data = entry['event'], entry['data']
            if event == 'request':
                op = data['op']
                if op in ('end_exploration', 'deploy', 'end_attempt'):
                    if last is not None and motion:
                        cards.append(snapshot(last))
                    if op == 'deploy':
                        attempt += 1
                        phase = f'Deployment   /   {attempt}'
                    else:
                        phase = 'Development' if op == 'end_exploration' else 'Rework'
                    preview = last = sample = None
                    motion = 0
                elif op == 'trajectory':
                    motion += 1
            elif event == 'preview':
                preview = data
            elif event == 'reply':
                low = None
                for packet in ticks(data):
                    i, enc, cameras = packet
                    if sample and i <= sample[0]:
                        continue
                    first = sample is None
                    sample = packet
                    last = compose(phase, motion, *sample, preview, None, number)
                    stream.write(last.tobytes())
                    if first:
                        cards.append(snapshot(last))
                    if motion and enc and all(cameras):
                        z = enc['world_T_tcp'][2][3]
                        if low is None or z < low[0]:
                            low = z, last
                if low:
                    cards.append(snapshot(low[1]))
            elif event == 'update' and sample:
                number += 1
                update = data['result']['diagnostics']
                hold = compose(phase, motion, *sample, update.get('public_predicted_divergence'),
                               update, number)
                cards.append(snapshot(hold))
                pixels = hold.tobytes()
                for _ in range(40):
                    stream.write(pixels)
                preview = None
    if last is not None and motion:
        cards.append(snapshot(last))
    if not cards:
        raise ValueError('No camera observations in trace')
    sheet = Image.new('RGB', (1552, 448 * ((len(cards)+1)//2)), PANEL)
    for j, card in enumerate(cards):
        sheet.paste(card, (8 + 776*(j % 2), 8 + 448*(j // 2)))
    return sheet


def render(trace, directory):
    directory.mkdir(parents=True, exist_ok=True)
    video = directory / 'acceptance.mp4'
    command = ['ffmpeg', '-loglevel', 'error', '-n', '-filter_threads', '1',
               '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-video_size', '1280x720',
               '-framerate', '10', '-i', '-', '-c:v', 'libx264', '-threads', '2',
               '-pix_fmt', 'yuv420p', '-crf', '17', '-movflags', '+faststart', str(video)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        with encoder.stdin:
            sheet = replay(trace, encoder.stdin)
        if encoder.wait():
            raise RuntimeError('ffmpeg failed')
    sheet.save(directory / 'keyframes.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    render(args.trace, args.directory)
