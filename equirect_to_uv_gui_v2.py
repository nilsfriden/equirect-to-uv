#!/usr/bin/env python3
"""
Equirect to UV
GUI for remapping equirectangular 360 video to a UV layout.
Includes Room View for previewing orientation on the actual geometry.

Requirements: pip install opencv-python-headless numpy Pillow
              ffmpeg + ffprobe must be in PATH
"""

import tkinter as tk
from tkinter import filedialog, ttk
import queue
import subprocess
import tempfile
import json
import numpy as np
import cv2
from PIL import Image, ImageTk
import threading
import os
import sys
import time
import math
import re
from concurrent.futures import ThreadPoolExecutor

import theme

NAME = "Equirect to UV"
VERSION = "5.6"

# ─── FFmpeg path resolution (supports PyInstaller bundle) ─────

def _get_bundled_path():
    """Get PyInstaller bundle temp directory, or script directory."""
    if getattr(sys, 'frozen', False):
        return sys._MEIPASS
    return os.path.dirname(os.path.abspath(__file__))

def _find_bin(name):
    """Find ffmpeg/ffprobe: bundled first, then PATH."""
    bundled = os.path.join(_get_bundled_path(), name)
    if os.path.isfile(bundled):
        return bundled
    # Try with .exe on Windows
    bundled_exe = bundled + '.exe'
    if os.path.isfile(bundled_exe):
        return bundled_exe
    if sys.platform == 'darwin':
        # An app started from Finder does not get the shell's PATH.
        for folder in ('/opt/homebrew/bin', '/usr/local/bin'):
            if os.path.isfile(os.path.join(folder, name)):
                return os.path.join(folder, name)
    return name  # fall back to PATH

FFMPEG = _find_bin('ffmpeg')
FFPROBE = _find_bin('ffprobe')

# Suppress console windows on Windows for ffmpeg subprocesses
_SP_KWARGS = {}
if sys.platform == 'win32':
    _SP_KWARGS['creationflags'] = subprocess.CREATE_NO_WINDOW

def _config_dir():
    """Per-user folder. Not beside the app: on macOS that is inside the app bundle,
    which is often read-only, and writing there breaks its signature."""
    home = os.path.expanduser('~')
    if sys.platform == 'darwin':
        return os.path.join(home, 'Library', 'Application Support', 'EquirectToUV')
    if sys.platform == 'win32':
        return os.path.join(os.environ.get('APPDATA') or home, 'EquirectToUV')
    return os.path.join(os.environ.get('XDG_CONFIG_HOME') or os.path.join(home, '.config'), 'EquirectToUV')

CONFIG_FILE = os.path.join(_config_dir(), 'settings.json')
OLD_CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), '.equirect_uv_config.json')

def load_config():
    for path in (CONFIG_FILE, OLD_CONFIG_FILE):   # up to v5.4 it was beside the app
        try:
            with open(path, encoding='utf-8') as f:
                return json.load(f)
        except (OSError, ValueError):
            pass
    return {}

def save_config(cfg):
    try:
        os.makedirs(os.path.dirname(CONFIG_FILE), exist_ok=True)
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            json.dump(cfg, f, indent=2)
    except OSError:
        pass

# ─── Core functions ────────────────────────────────────────────

def parse_obj(path):
    verts, uvs, faces = [], [], []
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            parts = line.strip().split()
            if not parts: continue
            if parts[0] == 'v':
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == 'vt':
                uvs.append([float(parts[1]), float(parts[2])])
            elif parts[0] == 'f':
                fv, ft = [], []
                for p in parts[1:]:
                    idx = p.split('/')
                    fv.append(int(idx[0]) - 1)
                    if len(idx) > 1 and idx[1]: ft.append(int(idx[1]) - 1)
                for i in range(1, len(fv) - 1):
                    faces.append(([fv[0], fv[i], fv[i+1]],
                                  [ft[0], ft[i], ft[i+1]] if len(ft) == len(fv) else [0,0,0]))
    return np.array(verts, dtype=np.float64), np.array(uvs, dtype=np.float64), faces

def find_seam_edges(faces):
    """Find UV seam edges — boundaries between UV islands.
    Returns list of (vertex_idx_a, vertex_idx_b) tuples."""
    # Map geometric edge → list of UV edge pairs
    edge_uvs = {}
    for fv, ft in faces:
        for a, b in [(0,1), (1,2), (2,0)]:
            geo_edge = (min(fv[a], fv[b]), max(fv[a], fv[b]))
            uv_pair = (min(ft[a], ft[b]), max(ft[a], ft[b]))
            if geo_edge not in edge_uvs:
                edge_uvs[geo_edge] = set()
            edge_uvs[geo_edge].add(uv_pair)

    # Seam = boundary (1 face) or UV discontinuity (multiple different UV pairs)
    seams = []
    for geo_edge, uv_set in edge_uvs.items():
        if len(uv_set) > 1 or len(uv_set) == 0:
            seams.append(geo_edge)
        elif len(uv_set) == 1:
            # Check if it's a mesh boundary (only one face uses it)
            pass  # single UV pair from potentially 2 faces — not a seam
    # Also find mesh boundary edges (appear in only one face)
    edge_count = {}
    for fv, ft in faces:
        for a, b in [(0,1), (1,2), (2,0)]:
            e = (min(fv[a], fv[b]), max(fv[a], fv[b]))
            edge_count[e] = edge_count.get(e, 0) + 1
    for e, c in edge_count.items():
        if c == 1 and e not in seams:
            seams.append(e)

    return seams

def compute_wall_labels(verts):
    """Compute label positions for room walls based on geometry."""
    xs = verts[:, 0]
    ys = verts[:, 1]
    zs = verts[:, 2]
    y_mid = (ys.min() + ys.max()) / 2
    z_mid = (zs.min() + zs.max()) / 2
    labels = [
        ("BACK",     np.array([0, y_mid, zs.min() + 0.5])),
        ("LEFT",     np.array([xs.min() + 0.3, y_mid, z_mid])),
        ("RIGHT",    np.array([xs.max() - 0.3, y_mid, z_mid])),
        ("ENTRANCE", np.array([0, y_mid, zs.max() - 0.3])),
        ("CEIL",     np.array([0, ys.max() - 0.2, z_mid])),
    ]
    return labels

def rotation_matrix(pan_deg, tilt_deg, roll_deg):
    p, t, r = np.radians(pan_deg), np.radians(tilt_deg), np.radians(roll_deg)
    cz, sz = np.cos(r), np.sin(r)
    Rz = np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
    cx, sx = np.cos(t), np.sin(t)
    Rx = np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    cy, sy = np.cos(p), np.sin(p)
    Ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
    return Ry @ Rx @ Rz

def cylinder_scale(verts, faces, center, eq_w, eq_h, hfov):
    """Height in the room that a panorama covers, from the median distance to the walls."""
    offsets = verts[[fv[0] for fv, ft in faces]] - center
    avg_dist = max(np.median(np.hypot(offsets[:,0], offsets[:,2])), 0.5)
    return float(avg_dist * (eq_h / eq_w) * np.radians(hfov))

# ─── Remapping ─────────────────────────────────────────────────

POOL = ThreadPoolExecutor(min(os.cpu_count() or 4, 16))   # numpy and OpenCV let other threads run while they work
EDGE = 2            # pixels the picture goes on past the edge of a UV island, so nothing dark is blended in there
OUTSIDE = -16.0     # source x of a pixel the panorama does not reach: far enough out to come back black
QUALITY = {         # name: (bicubic and not bilinear, samples along each side of a pixel)
    "Fast": (False, 1),
    "Sharp": (True, 1),
    "Best": (True, 2),
}

def in_strips(rows, width, work):
    """Call work(first row, end row) for all the rows, on every core.
    A strip is small enough to stay in the processor's cache."""
    step = max(1, 65536 // max(width, 1))
    list(POOL.map(lambda row: work(row, min(row + step, rows)), range(0, rows, step)))

def source_xy(dx, dy, dz, src_w, src_h, mode='equirect', hfov=360.0, vscale=1.0):
    """The place in the source, in pixels, that is seen in the direction (dx, dy, dz) from the
    projection center. For a panorama the three are positions on the walls instead, and vscale
    is the height it covers. Pixel centres are at whole numbers, as cv2.remap counts them.
    The arrays are float32 and are used up."""
    if mode == 'cylindrical':
        y = dy * (-src_h / vscale) + (src_h / 2 - 0.5)
        x = np.arctan2(dx, np.negative(dz, out=dz), out=dx)
        x *= src_w / math.radians(hfov)
        x += src_w / 2 - 0.5
        off = (x < -0.5) | (x > src_w - 0.5) | (y < -0.5) | (y > src_h - 0.5)
        np.clip(x, 0, src_w - 1, out=x)
        np.clip(y, 0, src_h - 1, out=y)
        x[off] = OUTSIDE
        return x, y
    level = np.hypot(dx, dz)
    x = np.arctan2(dx, np.negative(dz, out=dz), out=dx)
    x *= src_w / (2 * math.pi)      # from -0.5 to width - 0.5: the remap wraps around
    x += src_w / 2 - 0.5
    y = np.arctan2(dy, level, out=dy)
    y *= -src_h / math.pi
    y += src_h / 2 - 0.5
    return x, np.clip(y, 0, src_h - 1, out=y)

class Layout:
    """A room drawn in its UV layout at one output size: the 3D position of every pixel.
    It depends only on the room and the size, so it is made once and serves every orientation."""

    def __init__(self, verts, uvs, faces, w, h, rotate=False):
        corners = np.array([fv for fv, ft in faces])
        uv = uvs[np.array([ft for fv, ft in faces])]
        if rotate:      # the layout turned 90° left
            flat = np.stack([(1 - uv[:,:,1]) * w, (1 - uv[:,:,0]) * h], axis=-1)
        else:
            flat = np.stack([uv[:,:,0] * w, (1 - uv[:,:,1]) * h], axis=-1)
        # A triangle as three rows of [x, y, 1]. Its inverse gives everything that is linear across it.
        tri = np.concatenate([flat, np.ones((len(flat), 3, 1))], axis=-1)
        real = np.abs(np.linalg.det(tri)) > 1e-6
        tri, flat, corners = tri[real], flat[real], corners[real]
        inv = np.linalg.inv(tri)
        self.plane = inv @ verts[corners]       # per triangle: position per pixel right, per pixel down, at 0, 0
        if not len(flat):
            self.plane = np.zeros((1, 3, 3))
        # Distance in pixels from each of the three sides, positive inside.
        sides = (inv / np.hypot(inv[:,0:1], inv[:,1:2])).astype(np.float32)

        # Every pixel goes to the triangle its centre is deepest inside. That leaves no gaps along shared sides.
        deep = np.full((h, w), -0.001, np.float32)
        face = np.full((h, w), -1, np.int32)
        low = np.clip(np.floor(flat.min(axis=1) - 1), 0, (w, h)).astype(int)
        high = np.clip(np.ceil(flat.max(axis=1) + 1), 0, (w, h)).astype(int)
        for i, ((x0, y0), (x1, y1), (kx, ky, k1)) in enumerate(zip(low.tolist(), high.tolist(), sides)):
            if x1 <= x0 or y1 <= y0:
                continue
            x = np.arange(x0, x1, dtype=np.float32) + 0.5
            y = np.arange(y0, y1, dtype=np.float32)[:, None] + 0.5
            a, b, c = (x * kx[n] + (y * ky[n] + k1[n]) for n in range(3))
            d = np.minimum(np.minimum(a, b, out=a), c, out=a)
            part = deep[y0:y1, x0:x1]
            nearer = d > part
            part[nearer] = d[nearer]
            face[y0:y1, x0:x1][nearer] = i
        if EDGE and (face >= 0).any():
            # A pixel just outside an island carries on the triangle of the nearest pixel inside it.
            far, nearest = cv2.distanceTransformWithLabels((face < 0).astype(np.uint8), cv2.DIST_L2, 5,
                                                           labelType=cv2.DIST_LABEL_PIXEL)
            owner = np.zeros(nearest.max() + 1, np.int32)
            owner[nearest[face >= 0]] = face[face >= 0]
            rim = (face < 0) & (far <= EDGE)
            face[rim] = owner[nearest[rim]]

        self.face = face                        # the triangle each pixel shows
        self.inside = face >= 0                 # the pixels with a picture: the islands and EDGE around them
        self.mask = np.repeat(self.inside.view(np.uint8)[:, :, None] * 255, 3, axis=2)
        self.pos = np.empty((3, h, w), np.float32)
        plane = self.plane
        def place(r0, r1):
            f = face[r0:r1]
            x = np.arange(w) + 0.5
            y = np.arange(r0, r1)[:, None] + 0.5
            for n in range(3):
                self.pos[n, r0:r1] = plane[f, 0, n] * x + plane[f, 1, n] * y + plane[f, 2, n]
        in_strips(h, w, place)

    def maps(self, src_w, src_h, center, rot, mirror=False, mode='equirect', hfov=360.0, vscale=1.0,
             samples=1, out=None):
        """Where each output pixel is taken from in a source of src_w × src_h: x and y, for warp().
        With samples 2 the maps are twice the output's size: four places per pixel, which warp() averages.
        out: maps from an earlier call, to fill again."""
        h, w = self.inside.shape
        if out is None:
            out = tuple(np.empty((h * samples, w * samples), np.float32) for _ in range(2))
        turn = np.array(rot, dtype=np.float64) * [[-1.0 if mirror else 1.0], [1.0], [1.0]]
        move = (-turn @ center).tolist()
        cells = [(i, j) for j in range(samples) for i in range(samples)]
        # How far each sample is from the middle of its pixel, in the turned room, for every triangle.
        shifts = [np.ascontiguousarray((((i + 0.5) / samples - 0.5) * self.plane[:,0]
                                        + ((j + 0.5) / samples - 0.5) * self.plane[:,1]) @ turn.T, np.float32).T.copy()
                  for i, j in cells]
        turn = turn.tolist()

        def strip(r0, r1):
            p, d = self.pos[:, r0:r1], []
            for m, t in zip(turn, move):
                v = p[0] * m[0]
                v += p[1] * m[1]
                v += p[2] * m[2]
                v += t
                d.append(v)
            for (i, j), shift in zip(cells, shifts):
                at = d if samples == 1 else [d[n] + shift[n][self.face[r0:r1]] for n in range(3)]
                x, y = source_xy(*at, src_w, src_h, mode, hfov, vscale)
                out[0][r0 * samples + j:r1 * samples:samples, i::samples] = x
                out[1][r0 * samples + j:r1 * samples:samples, i::samples] = y
        in_strips(h, w, strip)
        return out

def warp(frame, maps, mask, out, big=None, cubic=True, wrap=True):
    """Resample a source frame into out, with maps from Layout.maps. Where the maps are finer than out
    the frame goes to big first, and several samples are averaged into each pixel.
    wrap: the source goes all the way round, so its left and right edges meet."""
    how = cv2.INTER_CUBIC if cubic else cv2.INTER_LINEAR
    border = cv2.BORDER_WRAP if wrap else cv2.BORDER_CONSTANT
    if maps[0].shape == out.shape[:2]:
        out = cv2.remap(frame, maps[0], maps[1], how, dst=out, borderMode=border)
    else:
        big = cv2.remap(frame, maps[0], maps[1], how, dst=big, borderMode=border)
        out = cv2.resize(big, (out.shape[1], out.shape[0]), dst=out, interpolation=cv2.INTER_AREA)
    return cv2.bitwise_and(out, mask, dst=out)

# ─── Keyframe interpolation ──────────────────────────────────

def smoothstep(t):
    """Smooth ease-in/ease-out: 0→1 with zero derivatives at endpoints."""
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)

def interpolate_keyframes(keyframes, frame_num):
    """Interpolate orientation at given frame. Returns (pan, tilt, roll, cx, cy, cz).
    Uses smoothstep between consecutive keyframes, holds values beyond range."""
    if not keyframes:
        return None
    if len(keyframes) == 1:
        return keyframes[0][1:]

    # Sort by frame
    kf = sorted(keyframes, key=lambda k: k[0])

    # Before first or after last: hold
    if frame_num <= kf[0][0]:
        return kf[0][1:]
    if frame_num >= kf[-1][0]:
        return kf[-1][1:]

    # Find surrounding keyframes
    for i in range(len(kf) - 1):
        if kf[i][0] <= frame_num <= kf[i+1][0]:
            f0, f1 = kf[i][0], kf[i+1][0]
            t = (frame_num - f0) / max(f1 - f0, 1)
            t = smoothstep(t)
            v0 = np.array(kf[i][1:])
            v1 = np.array(kf[i+1][1:])
            result = v0 + (v1 - v0) * t
            return tuple(result)

    return kf[-1][1:]

# Pixel formats with more than 8 bits a channel, by ffmpeg's names: yuv420p10le, rgb48be, gray16le, p010le…
DEEP = re.compile(r'p(9|10|12|14|16)(le|be)?$|^(gray|ya|xyz|x2rgb|x2bgr)\d\d|(48|64)(le|be)?$'
                  r'|^p[0-4]1[026]|^y21[026]|^v210|f(16|32)(le|be)?$')

def probe_video(path):
    cmd = [FFPROBE,'-v','quiet','-print_format','json','-show_streams','-show_format', str(path)]
    r = subprocess.run(cmd, capture_output=True, encoding='utf-8', errors='replace',
                       stdin=subprocess.DEVNULL, **_SP_KWARGS)
    if r.returncode != 0: return None
    info = json.loads(r.stdout)
    vs = next((s for s in info.get('streams',[]) if s.get('codec_type')=='video'), None)
    if not vs: return None
    num, den = vs.get('r_frame_rate','25/1').split('/')
    fps = float(num)/float(den)
    nb = vs.get('nb_frames')
    fc = int(nb) if nb and nb != 'N/A' else int(float(info.get('format',{}).get('duration',0)) * fps)
    pix = vs.get('pix_fmt') or ''
    # HD video that does not say how its colours are stored is BT.709. ffmpeg would take it for BT.601.
    bt709 = (vs.get('color_space') in (None, 'unknown') and int(vs['height']) > 576 and pix.startswith('yuv')
             and not pix.startswith('yuvj') and vs.get('color_range') != 'pc')
    return {'width': int(vs['width']), 'height': int(vs['height']),
            'fps': fps, 'fps_str': vs.get('r_frame_rate','25/1'), 'frame_count': fc,
            'codec': vs.get('codec_name','?'), 'bt709': bt709, 'deep': bool(DEEP.search(pix))}

def decode_filter(info, w, h):
    """The ffmpeg filter that makes a frame w × h for the remap.
    Without full_chroma_int the colour of 4:2:0 video comes out in blocks of 2 × 2 pixels."""
    return (f'scale={w}:{h}:flags=bicubic+accurate_rnd+full_chroma_int'
            + (':in_color_matrix=bt709' if info.get('bt709') else ''))

def frame_pipe():
    """(read end, write end) of a pipe for raw frames. Windows makes a pipe 4 KB unless asked, and a frame
    is tens of megabytes: passing one then takes longer than decoding and remapping it."""
    if sys.platform == 'win32':
        import _winapi, msvcrt
        r, w = _winapi.CreatePipe(None, 1 << 20)
        return msvcrt.open_osfhandle(r, os.O_RDONLY), msvcrt.open_osfhandle(w, 0)
    return os.pipe()

def start_decoder(args, info, w, h, deep=False):
    """Start ffmpeg turning its input into raw BGR frames of w × h, 16 bits a channel if deep, else 8.
    Returns (process, pipe to read them from)."""
    r, w_end = frame_pipe()
    try:
        proc = subprocess.Popen(
            [FFMPEG,'-y','-hide_banner','-loglevel','error', *args, '-vf', decode_filter(info, w, h),
             '-f','rawvideo','-pix_fmt','bgr48le' if deep else 'bgr24','pipe:1'],
            stdin=subprocess.DEVNULL, stdout=w_end, stderr=subprocess.DEVNULL, **_SP_KWARGS)
    except BaseException:
        os.close(r)
        raise
    finally:
        os.close(w_end)
    return proc, os.fdopen(r, 'rb', buffering=0)

def read_frame(pipe, frame):
    """Fill frame from the pipe. False if the pipe ends first."""
    view = memoryview(frame).cast('B')
    got = 0
    while got < len(view):
        n = pipe.readinto(view[got:])
        if not n: return False
        got += n
    return True

def extract_frame(path, frame_num, info, w, h):
    proc, pipe = start_decoder(['-ss', f'{frame_num / info["fps"]:.4f}', '-i', str(path), '-frames:v', '1'], info, w, h)
    frame = np.empty((h, w, 3), np.uint8)
    with pipe:
        whole = read_frame(pipe, frame)
    proc.wait()
    return frame if whole else None


# ─── Room view renderer ───────────────────────────────────────

SEAM = tuple(int(theme.ACCENT[i:i+2], 16) for i in (5, 3, 1))  # amber, as BGR

def wall_depth(verts, faces, center, axes, xs, ys):
    """1 / depth of the nearest wall for each pixel of a view from center, 0 where there is none.
    axes: the camera's right, up and forward. xs, ys: the pixels' places at depth 1."""
    near = np.zeros((len(ys), len(xs)), np.float32)
    tris = (verts[np.array([fv for fv, ft in faces])] - center) @ axes.T
    x, y, z = tris[:,:,0], tris[:,:,1], tris[:,:,2]
    xm, ym = xs[-1], ys[0]
    seen = ((z > 0).any(1) & (x <= xm*z).any(1) & (x >= -xm*z).any(1) & (y <= ym*z).any(1) & (y >= -ym*z).any(1)
            & (np.abs(np.linalg.det(tris)) > 1e-9))
    for tri in tris[seen]:
        # A pixel's ray is a sum of the three corners. It hits if no share is negative.
        x0, x1, y0, y1 = 0, len(xs), 0, len(ys)
        if tri[:,2].min() > 0.01:
            px, py = tri[:,0] / tri[:,2], tri[:,1] / tri[:,2]
            x0, x1 = np.searchsorted(xs, (px.min(), px.max())) + (-1, 1)
            y0, y1 = np.searchsorted(-ys, (-py.max(), -py.min())) + (-1, 1)
            x0, y0 = max(x0, 0), max(y0, 0)
        kx, ky, k1 = np.linalg.inv(tri)
        a, b, c = (xs[x0:x1] * kx[i] + ys[y0:y1, None] * ky[i] + k1[i] for i in range(3))
        total = a + b + c
        part = near[y0:y1, x0:x1]
        np.copyto(part, total, where=(np.minimum(np.minimum(a, b), c) >= -1e-6) & (total > part), casting="same_kind")
    return near

def mesh_edges(faces):
    """Every edge of the room once, as rows of two vertex numbers."""
    edges = np.sort(np.array([fv for fv, ft in faces])[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    return np.unique(edges, axis=0)

def render_room_view(verts, faces, eq_frame, center, rot_mat,
                     cam_yaw, cam_pitch, fov, out_w, out_h, mirror=False,
                     seam_edges=None, wall_labels=None, grid_edges=None,
                     mode='equirect', hfov=360.0):
    """Render perspective view of equirect content with room seam wireframe overlay.
    Per-pixel equirect sampling for sharp preview, plus UV seam edges and wall labels.
    """
    # Camera basis vectors
    yaw = np.radians(cam_yaw)
    pitch = np.radians(cam_pitch)
    forward = np.array([np.sin(yaw)*np.cos(pitch), np.sin(pitch), -np.cos(yaw)*np.cos(pitch)])
    world_up = np.array([0, 1, 0])
    right = np.cross(forward, world_up)
    rn = np.linalg.norm(right)
    if rn < 1e-6:
        right = np.array([1, 0, 0])
    else:
        right = right / rn
    up = np.cross(right, forward)
    up = up / np.linalg.norm(up)

    # Where each pixel looks, at depth 1
    aspect = out_w / out_h
    half_fov = np.tan(np.radians(fov) / 2)
    ys = np.linspace(half_fov, -half_fov, out_h)
    xs = np.linspace(-half_fov * aspect, half_fov * aspect, out_w)
    eh, ew = eq_frame.shape[:2]

    depth, vscale = None, 1.0
    if mode == 'cylindrical':
        # The height in the panorama depends on how far away the wall is.
        # 1 / depth is linear across a flat wall, so every other pixel is enough.
        near = wall_depth(verts, faces, center, np.array([right, up, forward]),
                          np.linspace(xs[0], xs[-1], out_w // 2), np.linspace(ys[0], ys[-1], out_h // 2))
        grid = [np.linspace(0, n - 1, m, dtype=np.float32) for n, m in ((near.shape[1], out_w), (near.shape[0], out_h))]
        wall = cv2.remap((near > 0).astype(np.float32), *np.meshgrid(*grid), cv2.INTER_LINEAR) > 0.99
        near = cv2.remap(near, *np.meshgrid(*grid), cv2.INTER_LINEAR)
        depth = np.where(wall, 1 / np.maximum(near, 1e-6), 0).astype(np.float32)
        vscale = cylinder_scale(verts, faces, center, ew, eh, hfov)

    # The camera's axes as the source sees them, then the source pixel for every pixel of the view
    turn = np.array(rot_mat, dtype=np.float64) * [[-1.0 if mirror else 1.0], [1.0], [1.0]]
    axes = [(turn @ right).tolist(), (turn @ up).tolist(), (turn @ forward).tolist()]
    xs32, ys32 = xs.astype(np.float32), ys.astype(np.float32)[:, None]
    map_x = np.empty((out_h, out_w), np.float32)
    map_y = np.empty((out_h, out_w), np.float32)
    def strip(r0, r1):
        d = [xs32 * axes[0][n] + (ys32[r0:r1] * axes[1][n] + axes[2][n]) for n in range(3)]
        if depth is not None:
            d = [v * depth[r0:r1] for v in d]       # from directions to places on the walls
        map_x[r0:r1], map_y[r0:r1] = source_xy(*d, ew, eh, mode, hfov, vscale)
        if depth is not None:
            map_x[r0:r1][depth[r0:r1] <= 0] = OUTSIDE
    in_strips(out_h, out_w, strip)
    img = cv2.remap(eq_frame, map_x, map_y, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT if mode == 'cylindrical' else cv2.BORDER_WRAP)

    # Project all vertices to screen
    f_scale = 1.0 / half_fov
    rel = verts - center
    cam_z = rel @ forward
    cam_x = rel @ right
    cam_y = rel @ up
    valid_z = cam_z > 0.05    # in front of the camera
    z = np.where(valid_z, cam_z, 1)
    sx = out_w/2 + cam_x / z * f_scale / aspect * out_w/2
    sy = out_h/2 - cam_y / z * f_scale * out_h/2
    on_screen = valid_z & (np.abs(sx) <= out_w*3) & (np.abs(sy) <= out_h*3)
    points = np.rint(np.stack([np.where(on_screen, sx, 0), np.where(on_screen, sy, 0)], axis=1)).astype(np.int32)
    thick = out_h / 550     # lines and labels keep their weight at any size

    def lines(image, edges, color, width):
        edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
        edges = edges[on_screen[edges].all(axis=1)]
        if len(edges):
            cv2.polylines(image, list(points[edges]), False, color, max(1, round(width * thick)), cv2.LINE_AA)

    # Draw light grid (all edges, semi-transparent)
    overlay = img.copy()
    lines(overlay, mesh_edges(faces) if grid_edges is None else grid_edges, (200, 200, 200), 1)
    cv2.addWeighted(overlay, 0.15, img, 0.85, 0, img)

    # Draw seam edges (UV island boundaries) — bold
    if seam_edges:
        lines(img, seam_edges, SEAM, 2)

    # Draw wall labels
    if wall_labels:
        for label, pos3d in wall_labels:
            r = pos3d - center
            cz = r @ forward
            if cz < 0.1: continue
            cx = r @ right
            cy = r @ up
            lx = int(out_w/2 + cx / cz * f_scale / aspect * out_w/2)
            ly = int(out_h/2 - cy / cz * f_scale * out_h/2)
            if 0 <= lx < out_w and 0 <= ly < out_h:
                # Shadow + text
                cv2.putText(img, label, (lx-1, ly+1), cv2.FONT_HERSHEY_SIMPLEX,
                           0.7 * thick, (0,0,0), max(1, round(3 * thick)), cv2.LINE_AA)
                cv2.putText(img, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX,
                           0.7 * thick, SEAM, max(1, round(2 * thick)), cv2.LINE_AA)

    return img


# ─── Video/file helpers ───────────────────────────────────────

PRORES_PROFILES = {
    "Proxy": 0, "LT": 1, "Standard": 2, "HQ": 3, "4444": 4, "4444 XQ": 5
}

def start_encoder(path, w, h, fps, profile, errors, deep=False):
    """Start ffmpeg making a ProRes file from raw BGR frames of w × h, 16 bits a channel if deep, else 8.
    Returns (process, pipe to write them to)."""
    r, w_end = frame_pipe()
    try:
        proc = subprocess.Popen(
            [FFMPEG,'-y','-hide_banner','-loglevel','error',
             '-f','rawvideo','-pix_fmt','bgr48le' if deep else 'bgr24','-s',f'{w}x{h}','-r', fps, '-i','pipe:0',
             # Players read HD ProRes as BT.709. Unasked, ffmpeg stores BT.601 and does not say so.
             '-vf', 'scale=out_color_matrix=bt709:out_range=tv:flags=bicubic+accurate_rnd,'
                    'setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709',
             '-c:v','prores_ks','-profile:v',str(profile),
             '-pix_fmt','yuv422p10le' if profile < 4 else 'yuva444p10le','-vendor','apl0', path],
            stdin=r, stdout=subprocess.DEVNULL, stderr=errors, **_SP_KWARGS)
    except BaseException:
        os.close(w_end)
        raise
    finally:
        os.close(r)
    return proc, os.fdopen(w_end, 'wb')

class Reader:
    """Reads raw frames from a pipe on its own thread, so the next ones are decoded while one is remapped."""

    def __init__(self, pipe, shape, dtype):
        self.pipe, self.spare, self.ready = pipe, queue.Queue(), queue.Queue()
        for _ in range(3):
            self.spare.put(np.empty(shape, dtype))
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while (frame := self.spare.get()) is not None and read_frame(self.pipe, frame):
                self.ready.put(frame)
        except (OSError, ValueError):
            pass
        self.ready.put(None)

    def next(self):
        """The next frame, or None after the last. Hand each one back with done()."""
        return self.ready.get()

    def done(self, frame):
        self.spare.put(frame)

    def stop(self):
        """Call when the decoder has ended or been stopped: a read from a live one could wait forever."""
        self.spare.put(None)
        self.thread.join()

class Writer:
    """Writes raw frames to a pipe on its own thread, so the next one is remapped while one is encoded."""

    def __init__(self, pipe, shape, dtype):
        self.pipe, self.spare, self.full, self.failed = pipe, queue.Queue(), queue.Queue(), False
        for _ in range(3):
            self.spare.put(np.empty(shape, dtype))
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while (frame := self.full.get()) is not None:
            try:
                if not self.failed:
                    self.pipe.write(memoryview(frame).cast('B'))
            except (OSError, ValueError):
                self.failed = True      # the encoder stopped
            self.spare.put(frame)

    def blank(self):
        """A frame to fill. Waits while the encoder is behind."""
        return self.spare.get()

    def write(self, frame):
        self.full.put(frame)

    def close(self):
        """Write what is left and end the thread."""
        self.full.put(None)
        self.thread.join()


# ─── GUI ───────────────────────────────────────────────────────

class Stop(Exception):
    """A render that cannot go on. The message is shown to the user."""


class App:
    PREV_W = 880          # shape of the preview: the room view is drawn at this times what fits the panel
    PREV_H = 550
    PREV_UV = 2           # the UV layout is drawn at this many times PREV_W × PREV_H
    PREV_EQ_W = 3840      # widest the clip is decoded for the preview
    CENTER = (0, 0, -1.86)
    HINT = "Load a room (OBJ) and a clip to see the preview."

    def __init__(self, root):
        self.root = root
        root.title(f"{NAME} v{VERSION}")
        self.px = theme.scaler(root)
        theme.apply(root, self.px)

        self.verts = self.uvs = self.faces = None
        self.seam_edges = None
        self.grid_edges = None
        self.wall_labels = None
        self.video_path = None
        self.video_info = None
        self.current_frame = None
        self.layout = None       # (Layout for the UV preview, whether it is rotated)
        self.maps = None         # (map x, map y, whether the source wraps) for the UV preview
        self.full_map_x = self.full_map_y = None
        self.table_source = None  # the Decode size a loaded remap table was made for, if it says
        self.output_path = None
        self.rendering = False
        self.cancel_render = False
        self.rebuild_id = None
        self.frame_id = None
        self.resize_id = None
        self.keyframes = []  # [(frame, pan, tilt, roll, cx, cy, cz), ...]
        self.guide_img = None
        self.picture = None  # the last preview, before it is fitted to the window
        self.photo = None
        self.cam_yaw = self.cam_pitch = 0.0
        self._drag_start = None
        self.q = queue.Queue()  # what the render thread reports; only poll() touches the window

        self._build_ui()
        self._build_menu()
        self._place_window()
        theme.dark_titlebar(root)
        root.protocol("WM_DELETE_WINDOW", self.quit)
        self._load_last()
        root.after(100, self._poll)

    # ── Layout ──

    def _place_window(self):
        """Open as large as is useful, inside the screen without the task bar, or menu bar and Dock."""
        px, root = self.px, self.root
        wide = min(px(1320), root.winfo_screenwidth() - px(24))
        high = min(px(940), root.winfo_screenheight() - px(150 if theme.MAC else 100))
        root.minsize(min(px(960), wide), min(px(560), high))
        x = (root.winfo_screenwidth() - wide) // 2
        root.geometry(f"{wide}x{high}+{x}+{px(40 if theme.MAC else 16)}")

    def _build_menu(self):
        """macOS always shows a menu bar, and without one of our own it holds Tk's demo items."""
        if not theme.MAC:
            return
        root = self.root
        bar = tk.Menu(root)
        app = tk.Menu(bar, name="apple", tearoff=False)
        app.add_command(label=f"About {NAME}", command=self._about)
        app.add_separator()
        bar.add_cascade(menu=app)
        files = tk.Menu(bar, tearoff=False)
        files.add_command(label="Open Room…", command=self.load_obj)
        files.add_command(label="Open Clip…", accelerator="Command-O", command=self.load_video)
        files.add_command(label="Save As…", command=self.pick_output)
        files.add_separator()
        files.add_command(label="Render", accelerator="Command-R", command=self.render)
        bar.add_cascade(label="File", menu=files)
        bar.add_cascade(label="Window", menu=tk.Menu(bar, name="window", tearoff=False))
        root.configure(menu=bar)
        root.bind("<Command-o>", lambda e: self.load_video())
        root.bind("<Command-r>", lambda e: self.render())
        root.createcommand("tk::mac::Quit", self.quit)

    def _about(self):
        theme.dialog(self.root, self.px, f"About {NAME}",
                     f"{NAME} v{VERSION}\nRemaps 360° video and panoramas to the UV layout of a room.")

    def _section(self, parent, title, action=None, command=None):
        """A section label with a rule, and a quiet button at the right if it has an action."""
        px = self.px
        head = ttk.Frame(parent)
        head.pack(fill="x", pady=(px(14) if parent.pack_slaves() else 0, px(6)))
        ttk.Label(head, text=title.upper(), style="Section.TLabel").pack(side="left")
        if action:
            ttk.Button(head, text=action, style="Quiet.TButton", command=command).pack(side="right")
        ttk.Frame(head, style="Sep.TFrame", height=1).pack(side="left", fill="x", expand=True, padx=(px(8), 0))
        body = ttk.Frame(parent)
        body.pack(fill="x")
        return body

    def _build_ui(self):
        px, root = self.px, self.root
        edge = px(16)

        top = ttk.Frame(root, padding=(edge, px(10)))
        top.pack(fill="x")
        theme.wordmark(top, px, NAME).pack(side="left")
        ttk.Label(top, text=f"v{VERSION}", style="Version.TLabel").pack(side="left", padx=(px(10), 0))
        self.token = ttk.Label(top, text="READY", style="Token.TLabel")
        self.token.pack(side="right")
        ttk.Frame(root, style="Sep.TFrame", height=1).pack(fill="x")

        main = ttk.Frame(root, padding=(edge, px(12), edge, edge))
        main.pack(fill="both", expand=True)
        main.rowconfigure(0, weight=1)
        main.columnconfigure(1, weight=1)
        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, px(16)))
        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="nsew")

        # The foot is packed first, so Render stays visible however low the window is.
        self._build_foot(left)
        column = theme.ScrollColumn(left, px, px(350))
        column.pack(side="top", fill="both", expand=True)
        self._build_settings(column.inside)
        self._build_preview(right)

    def _build_foot(self, left):
        px = self.px
        foot = ttk.Frame(left)
        foot.pack(side="bottom", fill="x", pady=(px(12), 0))
        ttk.Frame(foot, style="Sep.TFrame", height=1).pack(fill="x", pady=(0, px(12)))
        row = ttk.Frame(foot)
        row.pack(fill="x")
        self.render_btn = ttk.Button(row, text="Render", style="Accent.TButton", command=self.render)
        self.render_btn.pack(side="left")
        self.cancel_btn = ttk.Button(row, text="Cancel", command=self.cancel, state="disabled")
        self.cancel_btn.pack(side="left", padx=(px(8), 0))
        self.bar = theme.Progress(foot, px)
        self.bar.pack(fill="x", pady=(px(12), px(4)))
        row = ttk.Frame(foot)
        row.pack(fill="x")
        self.percent = ttk.Label(row, style="Status.TLabel", anchor="ne")
        self.percent.pack(side="right", anchor="n")
        # Three lines are always reserved, so a longer message moves nothing.
        self.status = tk.Label(row, text="Ready", fg=theme.DIM, bg=theme.BG, font=theme.FONT_SMALL, height=3,
                               anchor="nw", justify="left", wraplength=px(310), bd=0, padx=0, pady=0)
        self.status.pack(side="left", fill="x", expand=True)

    def _build_settings(self, col):
        px = self.px
        pad = px(8)

        # files
        f = self._section(col, "Files")
        f.columnconfigure(1, weight=1)
        self.file_labels = {}
        for row, (key, text, command) in enumerate((("obj", "Room…", self.load_obj),
                                                    ("in", "Clip…", self.load_video),
                                                    ("out", "Save as…", self.pick_output))):
            above = (px(6) if row else 0, 0)
            ttk.Button(f, text=text, width=9, command=command).grid(row=row, column=0, sticky="w", pady=above)
            label = ttk.Label(f, text="None", style="Dim.TLabel")
            label.grid(row=row, column=1, sticky="w", padx=(pad, 0), pady=above)
            self.file_labels[key] = label

        # input
        f = self._section(col, "Input")
        self.mode_var = tk.StringVar(value="Equirectangular")
        row = ttk.Frame(f)
        row.pack(fill="x")
        for name in ("Equirectangular", "Panoramic"):
            ttk.Radiobutton(row, text=name, variable=self.mode_var, value=name,
                            command=self._on_mode_change).pack(side="left", padx=(0, px(16)))
        self.hfov_frame = ttk.Frame(f)
        self.hfov = theme.Slider(self.hfov_frame, px, 0, "HFOV", 30, 360, 160, 1, self._on_orient)
        f = ttk.Frame(f)
        f.pack(side="bottom", fill="x", pady=(px(6), 0))
        self.frame = theme.Slider(f, px, 0, "Frame", 0, 100, 0, 1, self._on_frame)

        # orientation and center
        f = self._section(col, "Orientation", "Reset", self._reset_orient)
        self.orient = [theme.Slider(f, px, row, name, -limit, limit, 0, 0.1, self._on_orient)
                       for row, (name, limit) in enumerate((("Pan", 180), ("Tilt", 90), ("Roll", 180)))]
        f = self._section(col, "Projection center", "Reset", self._reset_center)
        self.center = [theme.Slider(f, px, row, name, low, high, start, 0.01, self._on_orient)
                       for row, (name, low, high, start) in enumerate(
                           (("X", -6, 6, self.CENTER[0]), ("Y", -4, 4, self.CENTER[1]),
                            ("Z", -12, 9, self.CENTER[2])))]
        for slider in self.orient + self.center + [self.hfov, self.frame]:
            slider.label.configure(width=5)   # one left edge for every rail

        # keyframes
        f = self._section(col, "Keyframes", "Clear", self._clear_keyframes)
        row = ttk.Frame(f)
        row.pack(fill="x")
        ttk.Button(row, text="Set at this frame", command=self._set_keyframe).pack(side="left")
        ttk.Button(row, text="Delete", command=self._del_keyframe).pack(side="left", padx=(pad, 0))
        box = theme.well(f)
        box.pack(fill="x", pady=(pad, 0))
        self.kf_list = tk.Text(box, height=3, width=20, bg=theme.PANEL, fg=theme.DIM, font=theme.FONT_SMALL,
                               wrap="none", relief="flat", bd=0, highlightthickness=0, padx=pad, pady=px(6),
                               selectbackground=theme.TRACK, selectforeground=theme.TEXT,
                               cursor="arrow", state="disabled")
        kbar = ttk.Scrollbar(box, command=self.kf_list.yview)
        kbar.pack(side="right", fill="y")
        self.kf_list.configure(yscrollcommand=kbar.set)
        self.kf_list.pack(side="left", fill="x", expand=True)
        self._update_kf_display()

        # output
        f = self._section(col, "Output")
        grid = ttk.Frame(f)
        grid.pack(fill="x")
        self.sizes = {}
        for row, (name, w, h) in enumerate((("Size", 3520, 2200), ("Decode", 5760, 2880))):
            above = (px(6) if row else 0, 0)
            ttk.Label(grid, text=name, style="Dim.TLabel", width=7).grid(row=row, column=0, sticky="w", pady=above)
            self.sizes[name] = (tk.StringVar(value=w), tk.StringVar(value=h))
            for c, var in enumerate(self.sizes[name]):
                ttk.Entry(grid, textvariable=var, width=6, justify="right", font=theme.FONT).grid(
                    row=row, column=1 + 2 * c, pady=above)
            ttk.Label(grid, text="×", style="Dim.TLabel").grid(row=row, column=2, padx=px(6), pady=above)
        for var in self.sizes["Decode"]:
            var.trace_add("write", self._on_decode)
        ttk.Label(grid, text="ProRes", style="Dim.TLabel").grid(row=2, column=0, sticky="w", pady=(px(6), 0))
        self.prores_var = tk.StringVar(value="HQ")
        choice = ttk.Menubutton(grid, textvariable=self.prores_var, width=9)
        menu = tk.Menu(choice, tearoff=False)
        for name in PRORES_PROFILES:
            menu.add_radiobutton(label=name, variable=self.prores_var, value=name)
        choice.configure(menu=menu)
        choice.grid(row=2, column=1, columnspan=3, sticky="ew", pady=(px(6), 0))
        ttk.Label(grid, text="Quality", style="Dim.TLabel").grid(row=3, column=0, sticky="w", pady=(px(6), 0))
        saved = load_config().get('quality')
        self.quality_var = tk.StringVar(value=saved if saved in QUALITY else "Best")
        choice = ttk.Menubutton(grid, textvariable=self.quality_var, width=9)
        menu = tk.Menu(choice, tearoff=False)
        for name in QUALITY:
            menu.add_radiobutton(label=name, variable=self.quality_var, value=name,
                                 command=lambda: save_config(dict(load_config(), quality=self.quality_var.get())))
        choice.configure(menu=menu)
        choice.grid(row=3, column=1, columnspan=3, sticky="ew", pady=(px(6), 0))
        self.rotate_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Rotate UV 90° left", variable=self.rotate_var,
                        command=self._on_orient).pack(anchor="w", pady=(px(8), 0))
        self.mirror_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="Mirror left and right", variable=self.mirror_var,
                        command=self._on_orient).pack(anchor="w")

        # remap table
        f = self._section(col, "Remap table")
        ttk.Button(f, text="Save…", command=self.save_remap).pack(side="left")
        ttk.Button(f, text="Load…", command=self.load_remap).pack(side="left", padx=(pad, 0))
        self.remap_lbl = ttk.Label(f, text="None", style="Status.TLabel")
        self.remap_lbl.pack(side="left", padx=(pad, 0))

    def _build_preview(self, right):
        px = self.px
        row = ttk.Frame(right)
        row.pack(fill="x", pady=(0, px(8)))
        self.view_var = tk.StringVar(value="room")
        for text, value in (("Room", "room"), ("UV layout", "uv")):
            ttk.Radiobutton(row, text=text, variable=self.view_var, value=value, style="Segment.Toolbutton",
                            command=self._on_view_toggle).pack(side="left")
        self.guide_var = tk.BooleanVar(value=False)
        ttk.Button(row, text="Load guide…", command=self._load_guide).pack(side="right")
        self.guide_check = ttk.Checkbutton(row, text="UV guide", variable=self.guide_var,
                                           command=self._update_canvas, state="disabled")
        self.guide_check.pack(side="right", padx=(0, px(12)))
        self.cam_info = ttk.Label(row, style="Status.TLabel")
        self.cam_info.pack(side="left", padx=(px(12), 0))

        box = theme.well(right)
        box.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(box, bg=theme.PANEL, highlightthickness=0, width=px(400), height=px(250))
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self._on_resize)
        self.canvas.bind("<ButtonPress-1>", self._on_drag_start)
        self.canvas.bind("<B1-Motion>", self._on_drag_move)
        self.canvas.bind("<ButtonRelease-1>", self._on_drag_end)
        self._show_camera()

    # ── Words ──

    def _set_status(self, text, error=False):
        self.status.config(text=text, fg=theme.ERROR if error else theme.DIM)

    def _set_token(self, text="READY"):
        self.token.configure(text=text, style="Token.TLabel" if text == "READY" else "Busy.Token.TLabel")

    def _set_file(self, key, path):
        """The file's name, with the middle left out if it is long."""
        name = os.path.basename(path)
        if len(name) > 27:
            name = name[:13] + "…" + name[-13:]
        self.file_labels[key].configure(text=name, style="TLabel")

    # ── Settings ──

    def _on_mode_change(self):
        if self.mode_var.get() == "Panoramic":
            self.hfov_frame.pack(fill="x", pady=(self.px(6), 0))
        else:
            self.hfov_frame.pack_forget()
        self._schedule_rebuild()

    def _get_projection(self):
        """Return (mode, hfov) tuple for current input mode."""
        if self.mode_var.get() == "Panoramic":
            return 'cylindrical', self.hfov.get()
        return 'equirect', 360.0

    def _pose(self):
        """(center, rotation matrix) from the sliders."""
        return (np.array([s.get() for s in self.center], dtype=np.float64),
                rotation_matrix(*(s.get() for s in self.orient)))

    def _size(self, name):
        """(width, height) typed for Size or Decode."""
        try:
            w, h = (int(v.get()) for v in self.sizes[name])
        except ValueError:
            w = h = 0
        if not (16 <= w <= 32768 and 16 <= h <= 32768):
            raise Stop(f"{name} needs two whole numbers, such as 3520 × 2200.")
        if name == "Size" and (w % 2 or h % 2):
            raise Stop("Size needs even numbers: ProRes cannot store odd ones.")
        return w, h

    def _preview_decode(self):
        """Decode size for the preview, in the shape of the render's: a panorama's height depends on it."""
        try:
            w, h = self._size("Decode")
        except Stop:
            w, h = 2 * self.PREV_EQ_W, self.PREV_EQ_W     # still being typed
        wide = min(w, self.PREV_EQ_W)
        return wide, max(16, min(round(wide * h / w), 2 * wide))

    def _on_decode(self, *_):
        if self.current_frame is not None and self.current_frame.shape[1::-1] != self._preview_decode():
            self._on_frame()

    # ── Files ──

    def load_obj(self):
        path = filedialog.askopenfilename(parent=self.root, title="Choose the room",
                                          filetypes=[("OBJ", "*.obj"), ("All files", "*")])
        if path and self._load_obj_from_path(path):
            save_config(dict(load_config(), last_obj=path))

    def _load_obj_from_path(self, path):
        self._set_status("Reading the room…")
        self.root.update_idletasks()
        try:
            verts, uvs, faces = parse_obj(path)
            if not len(faces) or not len(uvs):
                raise ValueError
        except (OSError, ValueError, IndexError):
            self._set_status("This OBJ could not be read. It needs faces with UV coordinates.", error=True)
            return False
        self.verts, self.uvs, self.faces = verts, uvs, faces
        self.layout = self.maps = None
        self.seam_edges = find_seam_edges(self.faces)
        self.grid_edges = mesh_edges(self.faces)
        self.wall_labels = compute_wall_labels(self.verts)
        self._set_file("obj", path)
        self._set_status(f"Room: {len(verts):,} vertices · {len(faces):,} triangles")
        self._schedule_rebuild()
        return True

    def _load_last(self):
        cfg = load_config()
        if os.path.isfile(cfg.get('last_obj') or ''):
            self._load_obj_from_path(cfg['last_obj'])
        if os.path.isfile(cfg.get('last_guide') or ''):
            self._load_guide_from_path(cfg['last_guide'])

    def _load_guide(self):
        path = filedialog.askopenfilename(
            parent=self.root, title="Choose the UV guide",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.tif *.tiff *.bmp"), ("All files", "*")])
        if path and self._load_guide_from_path(path):
            save_config(dict(load_config(), last_guide=path))

    def _load_guide_from_path(self, path):
        try:    # not cv2.imread: it cannot open paths with å, ä or ö on Windows
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        except (OSError, cv2.error):
            img = None
        if img is None:
            self._set_status("This guide image could not be read. Try a PNG or JPEG.", error=True)
            return False
        self.guide_img = img
        self.guide_check.configure(state="normal")
        self.guide_var.set(True)
        self._update_canvas()
        return True

    def load_video(self):
        if self.rendering:
            return
        path = filedialog.askopenfilename(
            parent=self.root, title="Choose a clip",
            filetypes=[("Video", "*.mov *.mp4 *.m4v *.mkv *.avi *.mxf"),
                       ("Images", "*.jpg *.jpeg *.png *.tif *.tiff"), ("All files", "*")])
        if path:
            self._load_video_from_path(path)

    def _load_video_from_path(self, path):
        self._set_status("Reading the clip…")
        self.root.update_idletasks()
        try:
            info = probe_video(path)
        except OSError:
            self._set_status("ffmpeg was not found. Install it, or use the released app, which includes it.", error=True)
            return
        except (ValueError, ZeroDivisionError, KeyError):
            info = None
        if not info:
            self._set_status("This clip could not be read. Try another file.", error=True)
            return
        self.video_path = path
        self.video_info = info
        self._set_file("in", path)
        self.frame.limits(0, max(0, info['frame_count'] - 1))
        self.frame.set(0)
        if self.full_map_x is None:
            # Decode at the clip's own size: every resize costs sharpness, and a panorama keeps its shape.
            # A loaded remap table is left alone, because it was made for one size.
            w, h = info['width'], info['height']
            if w > 8192:
                w, h = 8192, max(2, round(h * 8192 / w / 2) * 2)
            for var, value in zip(self.sizes["Decode"], (w, h)):
                var.set(value)
        self.output_path = os.path.splitext(path)[0] + "_warped.mov"
        self._set_file("out", self.output_path)
        self._extract_frame()

    def pick_output(self):
        if self.rendering:
            return
        path = filedialog.asksaveasfilename(parent=self.root, title="Save the render as", defaultextension=".mov",
                                            filetypes=[("QuickTime", "*.mov")])
        if path:
            self.output_path = path
            self._set_file("out", path)

    # ── Remap table ──

    def save_remap(self):
        if self.verts is None:
            self._set_status("Load a room first.", error=True)
            return
        try:
            (out_w, out_h), (eq_w, eq_h) = self._size("Size"), self._size("Decode")
        except Stop as e:
            self._set_status(str(e), error=True)
            return
        path = filedialog.asksaveasfilename(parent=self.root, title="Save the remap table",
                                            defaultextension=".npz", filetypes=[("Remap table", "*.npz")])
        if not path:
            return
        self._set_status("Building the remap table…")
        self.root.update_idletasks()
        rw, rh = (out_h, out_w) if self.rotate_var.get() else (out_w, out_h)  # portrait internal
        center, rot = self._pose()
        mode, hfov = self._get_projection()
        layout = Layout(self.verts, self.uvs, self.faces, rw, rh)
        mx, my = layout.maps(eq_w, eq_h, center, rot, self.mirror_var.get(), mode, hfov,
                             cylinder_scale(self.verts, self.faces, center, eq_w, eq_h, hfov))
        off = ~layout.inside | (mx < -1)    # no room there, or beside the panorama
        np.clip(mx, 0, eq_w - 1, out=mx)    # in the file, below zero means no picture
        mx[off] = my[off] = -1
        try:
            np.savez_compressed(path, map_x=mx, map_y=my, rotate=np.array([1 if self.rotate_var.get() else 0]),
                                source=np.array([eq_w, eq_h]))
        except OSError as e:
            self._set_status(f"The remap table could not be saved: {e.strerror}", error=True)
            return
        self.remap_lbl.config(text=f"Saved · {os.path.getsize(path) / (1024*1024):.1f} MB")
        self._set_status("Remap table saved")

    def load_remap(self):
        path = filedialog.askopenfilename(parent=self.root, title="Choose a remap table",
                                          filetypes=[("Remap table", "*.npz"), ("All files", "*")])
        if not path:
            return
        try:
            with np.load(path) as data:
                mx, my = data['map_x'].astype(np.float32), data['map_y'].astype(np.float32)
                source = tuple(int(v) for v in data['source']) if 'source' in data else None
            if mx.ndim != 2 or mx.shape != my.shape:
                raise ValueError
        except Exception:
            self._set_status("This is not a remap table saved by this app.", error=True)
            return
        self.full_map_x, self.full_map_y, self.table_source = mx, my, source
        self.remap_lbl.config(text="Loaded")
        self._set_status(f"Remap table: {os.path.basename(path)}")

    # ── Preview ──

    def _on_frame(self):
        if self.frame_id is not None:
            self.root.after_cancel(self.frame_id)
        self.frame_id = self.root.after(60, self._extract_frame)   # not for every step of a drag

    def _on_orient(self):
        self._schedule_rebuild()

    def _on_view_toggle(self):
        self._show_camera()
        self._update_canvas()

    def _show_camera(self):
        room = self.view_var.get() == "room"
        moved = self.cam_yaw or self.cam_pitch
        where = f"Yaw {self.cam_yaw:.0f}° · pitch {self.cam_pitch:.0f}°" if moved else "Drag to look around"
        self.cam_info.config(text=where if room else "")
        self.canvas.configure(cursor="fleur" if room else "")

    def _on_drag_start(self, event):
        if self.view_var.get() == "room" and self.current_frame is not None:
            self._drag_start = (event.x, event.y)

    def _on_drag_move(self, event):
        if self._drag_start is None:
            return
        dx = (event.x - self._drag_start[0]) / self.px(100) * 100
        dy = (event.y - self._drag_start[1]) / self.px(100) * 100
        self._drag_start = (event.x, event.y)
        # The picture follows the pointer.
        self.cam_yaw = (self.cam_yaw - dx * 0.3 + 180) % 360 - 180
        self.cam_pitch = max(-85, min(85, self.cam_pitch + dy * 0.3))
        self._show_camera()
        self._update_canvas()

    def _on_drag_end(self, event):
        self._drag_start = None

    def _schedule_rebuild(self):
        if self.rebuild_id is not None:
            self.root.after_cancel(self.rebuild_id)
        self.rebuild_id = self.root.after(200, self._rebuild_preview)

    def _rebuild_preview(self):
        self.rebuild_id = None
        if self.verts is None:
            return
        center, rot = self._pose()
        rotate = self.rotate_var.get()
        if self.layout is None or self.layout[1] != rotate:     # drawn once: the sliders do not change it
            self.layout = Layout(self.verts, self.uvs, self.faces, self.PREV_W * self.PREV_UV,
                                 self.PREV_H * self.PREV_UV, rotate), rotate
        mode, hfov = self._get_projection()
        if self.current_frame is not None:
            eq_h, eq_w = self.current_frame.shape[:2]
        else:
            eq_w, eq_h = self._preview_decode()
        self.maps = (*self.layout[0].maps(eq_w, eq_h, center, rot, self.mirror_var.get(), mode, hfov,
                                          cylinder_scale(self.verts, self.faces, center, eq_w, eq_h, hfov)),
                     mode == 'equirect')
        self._update_canvas()

    def _extract_frame(self):
        if self.frame_id is not None:
            self.root.after_cancel(self.frame_id)
        self.frame_id = None
        if not self.video_path or not self.video_info:
            return
        size = self._preview_decode()
        f = extract_frame(self.video_path, self.frame.get(), self.video_info, *size)
        if f is None:
            self._set_status("This frame could not be read.", error=True)
            return
        resized = self.current_frame is None or self.current_frame.shape != f.shape
        self.current_frame = f
        if not self.rendering:
            info = self.video_info
            size = f"{info['width']} × {info['height']}"
            self._set_status(f"Clip: {size} · {info['fps']:g} fps · {info['frame_count']:,} frames"
                             if info['frame_count'] > 1 else f"Still image: {size}")
        if resized and self.verts is not None:
            self._rebuild_preview()
        else:
            self._update_canvas()

    def _update_canvas(self):
        if self.current_frame is None:
            self._draw_picture()
            return
        room = self.view_var.get() == "room"
        if room and self.verts is not None:
            # Room view: free orbit camera inside room
            center, rot = self._pose()
            mode, hfov = self._get_projection()
            # Drawn at the size it is shown, so it is as sharp as the screen.
            fit = min(self.canvas.winfo_width() / self.PREV_W, self.canvas.winfo_height() / self.PREV_H)
            fit = min(max(fit, 0.5), 3)
            result = render_room_view(
                self.verts, self.faces, self.current_frame, center, rot,
                cam_yaw=self.cam_yaw, cam_pitch=self.cam_pitch, fov=110,
                out_w=round(self.PREV_W * fit), out_h=round(self.PREV_H * fit), mirror=self.mirror_var.get(),
                seam_edges=self.seam_edges, wall_labels=self.wall_labels, grid_edges=self.grid_edges,
                mode=mode, hfov=hfov)
        elif self.maps is not None:
            # UV layout view
            layout = self.layout[0]
            result = warp(self.current_frame, self.maps[:2], layout.mask,
                          np.empty((*layout.inside.shape, 3), np.uint8), wrap=self.maps[2])
        else:
            result = cv2.resize(self.current_frame, (self.PREV_W, self.PREV_H))

        # Overlay UV guide if enabled and in UV Layout mode
        if not room and self.guide_var.get() and self.guide_img is not None:
            h, w = result.shape[:2]
            cv2.addWeighted(cv2.resize(self.guide_img, (w, h)), 0.25, result, 0.75, 0, result)
        self.picture = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
        self._draw_picture()

    def _on_resize(self, event):
        self._draw_picture()
        if self.picture is not None and self.view_var.get() == "room":
            # Draw the room again at its new size, once the window has settled.
            if self.resize_id is not None:
                self.root.after_cancel(self.resize_id)
            self.resize_id = self.root.after(150, self._update_canvas)

    def _draw_picture(self):
        """Fit the preview to its panel, or say what is missing."""
        c = self.canvas
        w, h = c.winfo_width(), c.winfo_height()
        c.delete("all")
        if self.picture is None:
            c.create_text(w // 2, h // 2, text=self.HINT, fill=theme.DIM, font=theme.FONT_BODY,
                          width=max(w - self.px(32), 1), justify="center")
            return
        ph, pw = self.picture.shape[:2]
        fit = min(w / pw, h / ph)
        size = max(int(pw * fit), 1), max(int(ph * fit), 1)
        image = cv2.resize(self.picture, size, interpolation=cv2.INTER_AREA if fit < 1 else cv2.INTER_LINEAR)
        self.photo = ImageTk.PhotoImage(Image.fromarray(image), master=self.root)
        c.create_image(w // 2, h // 2, image=self.photo)

    # ── Keyframes ──

    def _set_keyframe(self):
        f = self.frame.get()
        self.keyframes = [k for k in self.keyframes if k[0] != f]
        self.keyframes.append((f, *(s.get() for s in self.orient + self.center)))
        self.keyframes.sort(key=lambda k: k[0])
        self._update_kf_display()
        self._set_status(f"Keyframe set at frame {f}")

    def _del_keyframe(self):
        f = self.frame.get()
        left = [k for k in self.keyframes if k[0] != f]
        found = len(left) < len(self.keyframes)
        self.keyframes = left
        self._update_kf_display()
        self._set_status(f"Keyframe at frame {f} deleted" if found else f"There is no keyframe at frame {f}")

    def _clear_keyframes(self):
        self.keyframes = []
        self._update_kf_display()
        self._set_status("All keyframes cleared")

    def _update_kf_display(self):
        lines = [f"{k[0]} · pan {k[1]:.1f} · tilt {k[2]:.1f} · roll {k[3]:.1f}" for k in self.keyframes]
        self.kf_list.configure(state="normal", fg=theme.TEXT if lines else theme.DIM)
        self.kf_list.delete('1.0', 'end')
        self.kf_list.insert('1.0', '\n'.join(lines) or "None. The orientation stays fixed.")
        self.kf_list.configure(state="disabled")

    # ── Render ──

    def render(self):
        if self.rendering:
            return
        animated = len(self.keyframes) >= 2
        try:
            if not self.video_path:
                raise Stop("Load a clip first.")
            if self.verts is None and (self.full_map_x is None or animated):
                raise Stop("Load a room first.")
            if os.path.normcase(os.path.abspath(self.output_path)) == os.path.normcase(os.path.abspath(self.video_path)):
                raise Stop("The render would replace the clip itself. Choose another name with Save as…")
            size, decode = self._size("Size"), self._size("Decode")
        except Stop as e:
            self._set_status(str(e), error=True)
            return
        # Everything the render needs is read here: the thread must not touch the window.
        center, rot = self._pose()
        mode, hfov = self._get_projection()
        job = dict(video=self.video_path, info=self.video_info, out=self.output_path, size=size, decode=decode,
                   profile=PRORES_PROFILES[self.prores_var.get()], rotate=self.rotate_var.get(),
                   mirror=self.mirror_var.get(), mode=mode, hfov=hfov, center=center, rot=rot,
                   keyframes=list(self.keyframes) if animated else [],
                   room=(self.verts, self.uvs, self.faces), table=(self.full_map_x, self.full_map_y),
                   table_source=self.table_source, quality=self.quality_var.get())
        self.cancel_render = False
        self.rendering = True
        self.render_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self._set_token("RENDERING")
        self.bar.set(0, 1)
        threading.Thread(target=self._render_thread, args=(job,), daemon=True).start()

    def cancel(self):
        self.cancel_render = True
        self.cancel_btn.configure(state="disabled")
        self._set_token("CANCELING")

    def _poll(self):
        """Show what the render thread has reported."""
        try:
            while True:
                kind, value = self.q.get_nowait()
                if kind == "status":
                    self._set_status(value)
                elif kind == "progress":
                    n, total, left = value
                    self.bar.set(n, total)
                    if total:
                        self._set_status(f"{n:,} of {total:,} frames · {'%d:%02d' % divmod(round(left), 60)} left")
                        self.percent.config(text=f"{min(100 * n // total, 100)}%")
                    else:
                        self._set_status(f"{n:,} frames")
                elif kind == "done":
                    text, error = value
                    self.rendering = False
                    self.render_btn.configure(state="normal")
                    self.cancel_btn.configure(state="disabled")
                    self._set_token()
                    self.bar.set(0, 1)
                    self.percent.config(text="")
                    self._set_status(text, error)
        except queue.Empty:
            pass
        self.root.after(80, self._poll)

    def _render_thread(self, job):
        try:
            result = self._render(job), False
        except Stop as e:
            result = str(e), True
        except MemoryError:
            result = "There is not enough memory for this size. Choose a lower Quality, or a smaller Decode.", True
        except Exception as e:
            result = f"The render stopped: {e}", True
        self.q.put(("done", result))

    def _render(self, job):
        """Render the clip. Returns the closing message."""
        (out_w, out_h), (eq_w, eq_h) = job["size"], job["decode"]
        do_rotate, mirror, profile = job["rotate"], job["mirror"], job["profile"]
        mode, hfov, keyframes = job["mode"], job["hfov"], job["keyframes"]
        verts, uvs, faces = job["room"]
        cubic, samples = QUALITY[job["quality"]]
        table = job["table"]
        say = lambda text: self.q.put(("status", text))

        layout = maps = None
        wrap = True
        if not keyframes and table[0] is not None and table[0].shape == ((out_w, out_h) if do_rotate else (out_h, out_w)):
            if job["table_source"] not in (None, (eq_w, eq_h)):
                raise Stop("The remap table was made for Decode {} × {}. Set Decode to match it.".format(*job["table_source"]))
            # The file holds the layout as it is in the OBJ, with -1 where there is no picture.
            maps = [cv2.rotate(m, cv2.ROTATE_90_COUNTERCLOCKWISE) if do_rotate else m for m in table]
            mask = np.repeat((maps[0] >= 0).view(np.uint8)[:, :, None] * 255, 3, axis=2)
            samples = 1
        elif verts is None:
            h, w = table[0].shape
            raise Stop(f"The remap table is {w} × {h}. Set Size to match it, or load a room.")
        else:
            say("Drawing the room's layout…")
            layout = Layout(verts, uvs, faces, out_w, out_h, do_rotate)
            mask = layout.mask
            wrap = mode == 'equirect'

        def pose(center, rot):
            """The maps for one orientation, in the arrays of the one before."""
            vscale = cylinder_scale(verts, faces, center, eq_w, eq_h, hfov) if mode == 'cylindrical' else 1.0
            return layout.maps(eq_w, eq_h, center, rot, mirror, mode, hfov, vscale, samples, maps)

        if layout and not keyframes:
            maps = pose(job["center"], job["rot"])

        info = job["info"]
        # A clip with more than 8 bits goes through as 16, so the 10 bits of ProRes are all used.
        # '<u2' is what ffmpeg calls bgr48le.
        deep = info.get('deep', False)
        depth = np.dtype('<u2') if deep else np.dtype(np.uint8)
        if deep:
            mask = mask.astype(depth) * 257
        big = np.empty((out_h * samples, out_w * samples, 3), depth) if samples > 1 else None
        total = info['frame_count']
        t0 = time.time()
        n = 0
        last_vals = None
        with tempfile.TemporaryFile() as errors:
            dec, dec_out = start_decoder(['-i', job["video"]], info, eq_w, eq_h, deep)
            try:
                enc, enc_in = start_encoder(job["out"], out_w, out_h, info['fps_str'], profile, errors, deep)
            except BaseException:
                dec.kill(); dec_out.close(); dec.wait()
                raise
            reader = Reader(dec_out, (eq_h, eq_w, 3), depth)
            writer = Writer(enc_in, (out_h, out_w, 3), depth)
            try:
                while not self.cancel_render and not writer.failed:
                    frame = reader.next()
                    if frame is None: break

                    if keyframes:
                        vals = tuple(interpolate_keyframes(keyframes, n))
                        if vals != last_vals:
                            maps = pose(np.array(vals[3:6]), rotation_matrix(*vals[:3]))
                            last_vals = vals

                    writer.write(warp(frame, maps, mask, writer.blank(), big, cubic, wrap))
                    reader.done(frame)
                    n += 1
                    if n % 5 == 0 or n == 1:
                        self.q.put(("progress", (n, total, (time.time() - t0) / n * max(total - n, 0))))
            finally:
                dec.kill()      # if it is still going, nobody wants the rest
                reader.stop(); dec_out.close(); dec.wait()
                writer.close()  # an encoder that stopped has left its own message, read below
                try:
                    enc_in.close()
                except OSError:
                    pass
                enc.wait()
            errors.seek(0)
            detail = errors.read().decode(errors="replace").strip().splitlines()
        if enc.returncode:
            raise Stop("The file could not be written. " + (detail[-1][-120:] if detail else "Check the folder."))
        if self.cancel_render:
            return f"Canceled after {n:,} frames"
        if not n:
            raise Stop("No frames could be read from the clip.")
        return f"Done · {n:,} frame{'s' * (n != 1)} in {'%d:%02d' % divmod(round(time.time() - t0), 60)}"

    # ── Other ──

    def _reset_orient(self):
        for slider in self.orient:
            slider.set(slider.start)
        self._schedule_rebuild()

    def _reset_center(self):
        for slider in self.center:
            slider.set(slider.start)
        self._schedule_rebuild()

    def quit(self):
        if self.rendering:
            answer = theme.dialog(self.root, self.px, "Render running",
                                  "A render is still running. If you quit now, the file will be incomplete.",
                                  ("Keep rendering", "Quit"))
            if answer != "Quit":
                return
            self.cancel_render = True
        self.root.destroy()


def main():
    if sys.platform == 'win32':
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    root = tk.Tk()
    App(root)
    root.mainloop()

if __name__ == '__main__':
    main()
