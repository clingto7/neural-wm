"""Render three synchronized trajectories to an ordinary, frame-steppable MP4."""
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

WIDTH, HEIGHT = 460, 420
PALETTE = ("#296f97", "#bc6039", "#50836c", "#8662a3", "#ac8730", "#4b8f94")


def font(size):
    for name in ("DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


class Replay:
    def __init__(self, path, graphs, pair, fps, scene, impact_frame):
        import shutil
        if not shutil.which("ffmpeg"):
            raise RuntimeError("Writing a replay requires ffmpeg on PATH")
        self.pair = pair
        self.scene = scene
        self.impact_frame = impact_frame
        self.title_font = font(18)
        self.label_font = font(14)
        # One orthographic camera for all three panels and the full clip.
        delta = np.diff([graphs.xyz[graphs.owner == i].mean(0) for i in pair], axis=0)[0]
        horizontal = np.array([delta[0], delta[1], 0.])
        if np.linalg.norm(horizontal) < 1e-8:
            horizontal = np.array([1., 0., 0.])
        horizontal /= np.linalg.norm(horizontal)
        self.axes = np.array([horizontal, [-.23 * horizontal[1], .23 * horizontal[0], -.973]])
        projected = graphs.xyz[np.isin(graphs.owner, pair)] @ self.axes.T
        self.center = (projected.max(0) + projected.min(0)) / 2
        self.scale = min((WIDTH - 60) / max(np.ptp(projected[:, 0]), 1.),
                         (HEIGHT - 115) / max(np.ptp(projected[:, 1]), 1.)) * .82
        self.process = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
             "-pixel_format", "rgb24", "-video_size", f"{WIDTH*3}x{HEIGHT}", "-framerate",
             str(fps), "-i", "-", "-an", "-c:v", "libx264", "-crf", "18",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)

    def project(self, xyz):
        return ((np.einsum("ni,ji->nj", xyz, self.axes) - self.center) * self.scale
                + [WIDTH / 2, (HEIGHT - 72) / 2])

    def geometry(self, g, state):
        im = Image.new("RGB", (WIDTH, HEIGHT - 72), "#f6f7f5")
        d = ImageDraw.Draw(im)
        pts = self.project(g.xyz)
        pair_nodes = np.isin(g.owner, self.pair)
        for color, body in zip(PALETTE, self.pair):
            cloud = pts[g.owner == body]
            if len(cloud) >= 3 and np.linalg.matrix_rank(cloud-cloud[0]) == 2:
                outline = [tuple(v) for v in cloud[ConvexHull(cloud).vertices]]
                d.line(outline + outline[:1], fill=color, width=1)
            for x, y in cloud:
                d.ellipse((x-2, y-2, x+2, y+2), fill=color)
            # Project a body-fixed +x axis to make orientation visible even for a sphere.
            origin = state.position[body]
            tip = origin + Rotation.from_quat(state.quaternion[body]).apply([.32, 0., 0.])
            segment = [tuple(v) for v in self.project(np.stack((origin, tip)))]
            d.line(segment, fill=color, width=4)
            x, y = segment[0]
            d.ellipse((x-3, y-3, x+3, y+3), fill="#263741")
        mask = pair_nodes[g.i] & pair_nodes[g.j]
        for i, j in zip(g.i[mask], g.j[mask]):
            d.line([tuple(pts[i]), tuple(pts[j])], fill="#e1393e", width=3)
            for x, y in (pts[i], pts[j]):
                d.ellipse((x-4, y-4, x+4, y+4), outline="#d31526", width=2)
        return im, int(mask.sum())

    def draw(self, frame, panels):
        im = Image.new("RGB", (WIDTH*3, HEIGHT), "#ffffff")
        d = ImageDraw.Draw(im)
        for n, (method, g, state, pos, angle) in enumerate(panels):
            offset = WIDTH*n
            picture, edges = self.geometry(g, state)
            im.paste(picture, (offset, 36))
            in_event = frame in (self.impact_frame, self.impact_frame+1)
            cue = f"Trajectory-inferred impact {self.impact_frame} to {self.impact_frame+1}   |   Red: candidate edges"
            d.text((offset+12, 39), cue, font=self.label_font, fill="#932330" if in_event else "#454d53")
            d.text((offset+12, 7), method, font=self.title_font, fill="#19242c")
            d.text((offset+152, 10), f"{self.scene}   frame {frame}", font=self.label_font, fill="#3c484e")
            label = f"{edges} pair edges    |    pos {pos:.4f} m    rot {angle:.3f} rad"
            d.text((offset+12, HEIGHT-27), label, font=self.label_font, fill="#19242c")
            if n:
                d.line([(offset,0), (offset,HEIGHT)], fill="#aaaeb3")
        self.process.stdin.write(im.tobytes())

    def close(self):
        self.process.stdin.close()
        if self.process.wait():
            raise RuntimeError("ffmpeg failed to encode replay")
