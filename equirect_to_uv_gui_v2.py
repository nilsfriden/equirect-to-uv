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

import theme

NAME = "Equirect to UV"
VERSION = "5.5"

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

def dirs_to_uv(dirs, eq_w, eq_h, mirror=False):
    """Convert normalized direction vectors to equirect UV coordinates.
    Cylindrical mode needs wall positions, not directions: see build_remap,
    apply_orientation and render_room_view."""
    dx = -dirs[:,0] if mirror else dirs[:,0]
    dz = dirs[:,2]
    dy = dirs[:,1]

    u = np.arctan2(dx, -dz) / (2*np.pi) + 0.5
    v = np.arcsin(np.clip(dy, -1, 1)) / np.pi + 0.5
    valid = np.ones(len(u), dtype=bool)

    px = (u * (eq_w-1)).astype(np.float32)
    py = ((1.0-v) * (eq_h-1)).astype(np.float32)
    return px, py, valid

def cylinder_scale(verts, faces, center, eq_w, eq_h, hfov):
    """Height in the room that a panorama covers, from the median distance to the walls."""
    offsets = verts[[fv[0] for fv, ft in faces]] - center
    avg_dist = max(np.median(np.hypot(offsets[:,0], offsets[:,2])), 0.5)
    return avg_dist * (eq_h / eq_w) * np.radians(hfov)

def build_remap(verts, uvs, faces, out_w, out_h, eq_w, eq_h, center, rot_mat,
                mirror=False, mode='equirect', hfov=360.0):
    map_x = np.full((out_h, out_w), np.nan, dtype=np.float32)
    map_y = np.full((out_h, out_w), np.nan, dtype=np.float32)
    hfov_rad = np.radians(hfov)

    if mode == 'cylindrical':
        cyl_vscale = cylinder_scale(verts, faces, center, eq_w, eq_h, hfov)

    for fv, ft in faces:
        uv0 = uvs[ft[0]] * [out_w, out_h]
        uv1 = uvs[ft[1]] * [out_w, out_h]
        uv2 = uvs[ft[2]] * [out_w, out_h]
        p0, p1, p2 = verts[fv[0]], verts[fv[1]], verts[fv[2]]
        bmin_x = max(0, int(np.floor(min(uv0[0], uv1[0], uv2[0]))))
        bmax_x = min(out_w-1, int(np.ceil(max(uv0[0], uv1[0], uv2[0]))))
        bmin_y = max(0, int(np.floor(min(uv0[1], uv1[1], uv2[1]))))
        bmax_y = min(out_h-1, int(np.ceil(max(uv0[1], uv1[1], uv2[1]))))
        if bmax_x < bmin_x or bmax_y < bmin_y: continue
        px_r = np.arange(bmin_x, bmax_x+1) + 0.5
        py_r = np.arange(bmin_y, bmax_y+1) + 0.5
        gx, gy = np.meshgrid(px_r, py_r)
        pts = np.stack([gx.ravel(), gy.ravel()], axis=-1)
        v0, v1 = uv1-uv0, uv2-uv0
        d00, d01, d11 = np.dot(v0,v0), np.dot(v0,v1), np.dot(v1,v1)
        denom = d00*d11 - d01*d01
        if abs(denom) < 1e-10: continue
        v2 = pts - uv0
        b1 = (d11*(v2@v0) - d01*(v2@v1)) / denom
        b2 = (d00*(v2@v1) - d01*(v2@v0)) / denom
        b0 = 1.0 - b1 - b2
        mask = (b0 >= -0.001) & (b1 >= -0.001) & (b2 >= -0.001)
        if not mask.any(): continue
        pos3d = b0[mask,None]*p0 + b1[mask,None]*p1 + b2[mask,None]*p2

        if mode == 'cylindrical':
            # Raw world offset, rotated
            offs = (rot_mat @ (pos3d - center).T).T
            dx = -offs[:,0] if mirror else offs[:,0]
            dz = offs[:,2]
            dy = offs[:,1]
            u = np.arctan2(dx, -dz) / hfov_rad + 0.5
            v = 0.5 + dy / cyl_vscale
            valid = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
            src_x = (u * (eq_w-1)).astype(np.float32)
            src_y = ((1.0-v) * (eq_h-1)).astype(np.float32)
        else:
            dirs = pos3d - center
            dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-6)
            dirs = (rot_mat @ dirs.T).T
            src_x, src_y, valid = dirs_to_uv(dirs, eq_w, eq_h, mirror)

        pts_m = pts[mask]
        ix = np.clip(pts_m[:,0].astype(int), 0, out_w-1)
        iy = np.clip((out_h-1 - pts_m[:,1]).astype(int), 0, out_h-1)
        map_x[iy[valid], ix[valid]] = src_x[valid]
        map_y[iy[valid], ix[valid]] = src_y[valid]
    map_x = np.nan_to_num(map_x, nan=-1.0)
    map_y = np.nan_to_num(map_y, nan=-1.0)
    return map_x, map_y

def build_uv_to_3d_map(verts, uvs, faces, out_w, out_h):
    """Rasterize UV triangles to get 3D world position per output pixel.
    Slow (~3s), but only depends on geometry — compute once."""
    pos = np.full((out_h, out_w, 3), np.nan, dtype=np.float32)
    for fv, ft in faces:
        uv0 = uvs[ft[0]] * [out_w, out_h]
        uv1 = uvs[ft[1]] * [out_w, out_h]
        uv2 = uvs[ft[2]] * [out_w, out_h]
        p0, p1, p2 = verts[fv[0]], verts[fv[1]], verts[fv[2]]
        bmin_x = max(0, int(np.floor(min(uv0[0], uv1[0], uv2[0]))))
        bmax_x = min(out_w-1, int(np.ceil(max(uv0[0], uv1[0], uv2[0]))))
        bmin_y = max(0, int(np.floor(min(uv0[1], uv1[1], uv2[1]))))
        bmax_y = min(out_h-1, int(np.ceil(max(uv0[1], uv1[1], uv2[1]))))
        if bmax_x < bmin_x or bmax_y < bmin_y: continue
        px_r = np.arange(bmin_x, bmax_x+1) + 0.5
        py_r = np.arange(bmin_y, bmax_y+1) + 0.5
        gx, gy = np.meshgrid(px_r, py_r)
        pts = np.stack([gx.ravel(), gy.ravel()], axis=-1)
        v0, v1 = uv1-uv0, uv2-uv0
        d00, d01, d11 = np.dot(v0,v0), np.dot(v0,v1), np.dot(v1,v1)
        denom = d00*d11 - d01*d01
        if abs(denom) < 1e-10: continue
        v2 = pts - uv0
        b1 = (d11*(v2@v0) - d01*(v2@v1)) / denom
        b2 = (d00*(v2@v1) - d01*(v2@v0)) / denom
        b0 = 1.0 - b1 - b2
        mask = (b0 >= -0.001) & (b1 >= -0.001) & (b2 >= -0.001)
        if not mask.any(): continue
        pos3d = (b0[mask,None]*p0 + b1[mask,None]*p1 + b2[mask,None]*p2).astype(np.float32)
        pts_m = pts[mask]
        ix = np.clip(pts_m[:,0].astype(int), 0, out_w-1)
        iy = np.clip((out_h-1 - pts_m[:,1]).astype(int), 0, out_h-1)
        pos[iy, ix] = pos3d
    return pos

def apply_orientation(pos3d_map, eq_w, eq_h, center, rot_mat,
                     mirror=False, mode='equirect', hfov=360.0):
    """From precomputed 3D positions, compute remap tables. Fast per call."""
    h, w = pos3d_map.shape[:2]
    valid_geo = ~np.isnan(pos3d_map[:,:,0])
    pts = pos3d_map[valid_geo]
    hfov_rad = np.radians(hfov)

    if mode == 'cylindrical':
        offs = (rot_mat @ (pts - center).T).T
        dx = -offs[:,0] if mirror else offs[:,0]
        dz = offs[:,2]
        dy = offs[:,1]
        horiz_dists = np.sqrt(dx**2 + dz**2)
        avg_dist = max(np.median(horiz_dists), 0.5)
        cyl_vscale = avg_dist * (eq_h / eq_w) * hfov_rad
        u = np.arctan2(dx, -dz) / hfov_rad + 0.5
        v = 0.5 + dy / cyl_vscale
        valid_proj = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
        src_x = (u * (eq_w-1)).astype(np.float32)
        src_y = ((1.0-v) * (eq_h-1)).astype(np.float32)
    else:
        dirs = pts - center
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-6)
        dirs = (rot_mat @ dirs.T).T
        src_x, src_y, valid_proj = dirs_to_uv(dirs, eq_w, eq_h, mirror)

    map_x = np.full((h, w), -1.0, dtype=np.float32)
    map_y = np.full((h, w), -1.0, dtype=np.float32)
    geo_indices = np.where(valid_geo)
    map_x[geo_indices[0][valid_proj], geo_indices[1][valid_proj]] = src_x[valid_proj]
    map_y[geo_indices[0][valid_proj], geo_indices[1][valid_proj]] = src_y[valid_proj]
    return map_x, map_y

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

def remap_frame(frame, map_x, map_y):
    valid = (map_x >= 0) & (map_y >= 0)
    result = cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    result[~valid] = 0
    return result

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
    return {'width': int(vs['width']), 'height': int(vs['height']),
            'fps': fps, 'fps_str': vs.get('r_frame_rate','25/1'), 'frame_count': fc,
            'codec': vs.get('codec_name','?')}

def extract_frame(path, frame_num, fps, w, h):
    ts = frame_num / fps
    cmd = [FFMPEG,'-hide_banner','-loglevel','error',
           '-ss', f'{ts:.4f}', '-i', str(path), '-frames:v','1',
           '-vf', f'scale={w}:{h}', '-f','rawvideo','-pix_fmt','bgr24','pipe:1']
    r = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL, **_SP_KWARGS)
    if r.returncode != 0 or len(r.stdout) < w*h*3: return None
    return np.frombuffer(r.stdout[:w*h*3], dtype=np.uint8).reshape(h, w, 3)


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

def render_room_view(verts, faces, eq_frame, center, rot_mat,
                     cam_yaw, cam_pitch, fov, out_w, out_h, mirror=False,
                     seam_edges=None, wall_labels=None,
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

    # Generate ray directions for each pixel
    aspect = out_w / out_h
    half_fov = np.tan(np.radians(fov) / 2)

    ys = np.linspace(half_fov, -half_fov, out_h)
    xs = np.linspace(-half_fov * aspect, half_fov * aspect, out_w)
    gx, gy = np.meshgrid(xs, ys)

    # Ray directions in world space
    dirs = (gx[:,:,None] * right[None,None,:] +
            gy[:,:,None] * up[None,None,:] +
            forward[None,None,:])
    flat_dirs = dirs.reshape(-1, 3)

    # Apply rotation and sample source image
    d = (rot_mat @ flat_dirs.T).T
    eh, ew = eq_frame.shape[:2]
    if mode == 'cylindrical':
        # The height in the panorama depends on how far away the wall is.
        # 1 / depth is linear across a flat wall, so every other pixel is enough.
        near = wall_depth(verts, faces, center, np.array([right, up, forward]),
                          np.linspace(xs[0], xs[-1], out_w // 2), np.linspace(ys[0], ys[-1], out_h // 2))
        grid = [np.linspace(0, n - 1, m, dtype=np.float32) for n, m in ((near.shape[1], out_w), (near.shape[0], out_h))]
        wall = cv2.remap((near > 0).astype(np.float32), *np.meshgrid(*grid), cv2.INTER_LINEAR).ravel() > 0.99
        near = cv2.remap(near, *np.meshgrid(*grid), cv2.INTER_LINEAR).ravel()
        depth = np.where(wall, 1 / np.maximum(near, 1e-6), 0)
        dx = -d[:,0] if mirror else d[:,0]
        u = np.arctan2(dx, -d[:,2]) / np.radians(hfov) + 0.5
        v = 0.5 + d[:,1] * depth / cylinder_scale(verts, faces, center, ew, eh, hfov)
        valid = (depth > 0) & (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
        src_x, src_y = u * (ew-1), (1.0-v) * (eh-1)
    else:
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        src_x, src_y, valid = dirs_to_uv(d, ew, eh, mirror)
    px = np.clip(src_x.astype(int), 0, ew-1)
    py = np.clip(src_y.astype(int), 0, eh-1)
    colors = eq_frame[py, px]
    colors[~valid] = 0  # black outside coverage
    img = colors.reshape(out_h, out_w, 3).copy()

    # Project all vertices to screen
    f_scale = 1.0 / half_fov
    rel = verts - center
    cam_z = rel @ forward
    cam_x = rel @ right
    cam_y = rel @ up
    valid_z = cam_z > 0.05    # in front of the camera
    depth = np.where(valid_z, cam_z, 1)
    sx = out_w/2 + cam_x / depth * f_scale / aspect * out_w/2
    sy = out_h/2 - cam_y / depth * f_scale * out_h/2

    # Draw light grid (all edges, semi-transparent)
    overlay = img.copy()
    drawn = set()
    for fv, ft in faces:
        for a, b in [(fv[0],fv[1]), (fv[1],fv[2]), (fv[2],fv[0])]:
            edge = (min(a,b), max(a,b))
            if edge in drawn: continue
            drawn.add(edge)
            if not valid_z[a] or not valid_z[b]: continue
            x0, y0 = int(sx[a]), int(sy[a])
            x1, y1 = int(sx[b]), int(sy[b])
            if (abs(x0) > out_w*3 or abs(y0) > out_h*3 or
                abs(x1) > out_w*3 or abs(y1) > out_h*3):
                continue
            cv2.line(overlay, (x0,y0), (x1,y1), (200, 200, 200), 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.15, img, 0.85, 0, img)

    # Draw seam edges (UV island boundaries) — bold
    edges = seam_edges if seam_edges else []
    for a, b in edges:
        if not valid_z[a] or not valid_z[b]: continue
        x0, y0 = int(sx[a]), int(sy[a])
        x1, y1 = int(sx[b]), int(sy[b])
        if (abs(x0) > out_w*3 or abs(y0) > out_h*3 or
            abs(x1) > out_w*3 or abs(y1) > out_h*3):
            continue
        cv2.line(img, (x0,y0), (x1,y1), SEAM, 2, cv2.LINE_AA)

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
                           0.7, (0,0,0), 3, cv2.LINE_AA)
                cv2.putText(img, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX,
                           0.7, SEAM, 2, cv2.LINE_AA)

    return img


# ─── Video/file helpers ───────────────────────────────────────

PRORES_PROFILES = {
    "Proxy": 0, "LT": 1, "Standard": 2, "HQ": 3, "4444": 4, "4444 XQ": 5
}


# ─── GUI ───────────────────────────────────────────────────────

class Stop(Exception):
    """A render that cannot go on. The message is shown to the user."""


class App:
    PREV_W = 880          # size the preview is computed at
    PREV_H = 550
    PREV_EQ_W = 960
    CENTER = (0, 0, -1.86)
    HINT = "Load a room (OBJ) and a clip to see the preview."

    def __init__(self, root):
        self.root = root
        root.title(f"{NAME} v{VERSION}")
        self.px = theme.scaler(root)
        theme.apply(root, self.px)

        self.verts = self.uvs = self.faces = None
        self.seam_edges = None
        self.wall_labels = None
        self.video_path = None
        self.video_info = None
        self.current_frame = None
        self.map_x = self.map_y = None
        self.full_map_x = self.full_map_y = None
        self.output_path = None
        self.rendering = False
        self.cancel_render = False
        self.rebuild_id = None
        self.frame_id = None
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
            w, h = 2, 1     # still being typed
        return self.PREV_EQ_W, max(16, min(round(self.PREV_EQ_W * h / w), 2 * self.PREV_EQ_W))

    def _on_decode(self, *_):
        if self.current_frame is not None and self.current_frame.shape[0] != self._preview_decode()[1]:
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
        self.seam_edges = find_seam_edges(self.faces)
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
        mx, my = build_remap(self.verts, self.uvs, self.faces, rw, rh, eq_w, eq_h, center, rot,
                             mirror=self.mirror_var.get(), mode=mode, hfov=hfov)
        try:
            np.savez_compressed(path, map_x=mx, map_y=my, rotate=np.array([1 if self.rotate_var.get() else 0]))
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
                self.full_map_x, self.full_map_y = data['map_x'], data['map_y']
        except Exception:
            self._set_status("This is not a remap table saved by this app.", error=True)
            return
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
        # When rotate is on, build remap in portrait (swapped dims), rotate after
        rw, rh = (self.PREV_H, self.PREV_W) if self.rotate_var.get() else (self.PREV_W, self.PREV_H)
        mode, hfov = self._get_projection()
        self.map_x, self.map_y = build_remap(
            self.verts, self.uvs, self.faces, rw, rh, *self._preview_decode(), center, rot,
            mirror=self.mirror_var.get(), mode=mode, hfov=hfov)
        self._update_canvas()

    def _extract_frame(self):
        self.frame_id = None
        if not self.video_path or not self.video_info:
            return
        size = self._preview_decode()
        f = extract_frame(self.video_path, self.frame.get(), self.video_info['fps'], *size)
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
            result = render_room_view(
                self.verts, self.faces, self.current_frame, center, rot,
                cam_yaw=self.cam_yaw, cam_pitch=self.cam_pitch, fov=110,
                out_w=self.PREV_W, out_h=self.PREV_H, mirror=self.mirror_var.get(),
                seam_edges=self.seam_edges, wall_labels=self.wall_labels, mode=mode, hfov=hfov)
        elif self.map_x is not None:
            # UV layout view
            result = remap_frame(self.current_frame, self.map_x, self.map_y)
            if self.map_x.shape[0] > self.map_x.shape[1]:
                result = cv2.rotate(result, cv2.ROTATE_90_COUNTERCLOCKWISE)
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
                   room=(self.verts, self.uvs, self.faces), table=(self.full_map_x, self.full_map_y))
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
        except Exception as e:
            result = f"The render stopped: {e}", True
        self.q.put(("done", result))

    def _render(self, job):
        """Render the clip. Returns the closing message."""
        (out_w, out_h), (eq_w, eq_h) = job["size"], job["decode"]
        do_rotate, mirror, profile = job["rotate"], job["mirror"], job["profile"]
        mode, hfov, keyframes = job["mode"], job["hfov"], job["keyframes"]
        verts, uvs, faces = job["room"]
        remap_w, remap_h = (out_h, out_w) if do_rotate else (out_w, out_h)
        say = lambda text: self.q.put(("status", text))

        if keyframes:
            say("Building the geometry map…")
            pos3d_map = build_uv_to_3d_map(verts, uvs, faces, remap_w, remap_h)
        elif job["table"][0] is not None and job["table"][0].shape == (remap_h, remap_w):
            mx, my = job["table"]
        elif verts is None:
            h, w = job["table"][0].shape
            raise Stop(f"The remap table is {w} × {h}. Set Size to match it, or load a room.")
        else:
            say("Building the remap table…")
            mx, my = build_remap(verts, uvs, faces, remap_w, remap_h, eq_w, eq_h, job["center"], job["rot"],
                                 mirror=mirror, mode=mode, hfov=hfov)

        info = job["info"]
        total = info['frame_count']
        pix = 'yuv422p10le' if profile < 4 else 'yuva444p10le'
        fsz = eq_w * eq_h * 3
        t0 = time.time()
        n = 0
        last_vals = None
        with tempfile.TemporaryFile() as errors:
            dec = subprocess.Popen(
                [FFMPEG,'-y','-hide_banner','-loglevel','error',
                 '-i', job["video"], '-vf', f'scale={eq_w}:{eq_h}',
                 '-f','rawvideo','-pix_fmt','bgr24','pipe:1'],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                bufsize=fsz, **_SP_KWARGS)
            enc = subprocess.Popen(
                [FFMPEG,'-y','-hide_banner','-loglevel','error',
                 '-f','rawvideo','-pix_fmt','bgr24','-s',f'{out_w}x{out_h}',
                 '-r', info['fps_str'], '-i','pipe:0',
                 '-c:v','prores_ks','-profile:v',str(profile),
                 '-pix_fmt',pix,'-vendor','apl0', job["out"]],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors,
                bufsize=out_w*out_h*3, **_SP_KWARGS)
            try:
                while not self.cancel_render:
                    raw = dec.stdout.read(fsz)
                    if len(raw) < fsz: break
                    frame = np.frombuffer(raw, dtype=np.uint8).reshape(eq_h, eq_w, 3)

                    if keyframes:
                        vals = tuple(interpolate_keyframes(keyframes, n))
                        if vals != last_vals:
                            mx, my = apply_orientation(pos3d_map, eq_w, eq_h, np.array(vals[3:6]),
                                                       rotation_matrix(*vals[:3]), mirror, mode=mode, hfov=hfov)
                            last_vals = vals

                    warped = remap_frame(frame, mx, my)
                    if do_rotate:
                        warped = cv2.rotate(warped, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    enc.stdin.write(warped.tobytes())
                    n += 1
                    if n % 5 == 0 or n == 1:
                        self.q.put(("progress", (n, total, (time.time() - t0) / n * max(total - n, 0))))
            except OSError:
                pass    # the encoder stopped; its own message is read below
            finally:
                dec.stdout.close(); dec.wait()
                try:
                    enc.stdin.close()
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
