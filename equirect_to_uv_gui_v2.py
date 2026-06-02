#!/usr/bin/env python3
"""
equirect_to_uv GUI v2.1
Complete GUI for remapping equirectangular 360 video to a UV layout.
Includes Room View for previewing orientation on the actual geometry.

Requirements: pip install opencv-python-headless numpy Pillow
              ffmpeg + ffprobe must be in PATH
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import subprocess
import json
import numpy as np
import cv2
from PIL import Image, ImageTk
import threading
import os
import sys
import time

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
    return name  # fall back to PATH

FFMPEG = _find_bin('ffmpeg')
FFPROBE = _find_bin('ffprobe')

# Suppress console windows on Windows for ffmpeg subprocesses
_SP_KWARGS = {}
if sys.platform == 'win32':
    _SP_KWARGS['creationflags'] = subprocess.CREATE_NO_WINDOW

CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), '.equirect_uv_config.json')

def load_config():
    try:
        with open(CONFIG_FILE) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}

def save_config(cfg):
    try:
        with open(CONFIG_FILE, 'w') as f:
            json.dump(cfg, f, indent=2)
    except OSError:
        pass

# ─── Core functions ────────────────────────────────────────────

def parse_obj(path):
    verts, uvs, faces = [], [], []
    with open(path) as f:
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

def dirs_to_uv(dirs, eq_w, eq_h, mirror=False, mode='equirect', hfov=360.0):
    """Convert normalized direction vectors to equirect UV coordinates.
    Cylindrical mode is handled directly in build_remap/apply_orientation."""
    dx = -dirs[:,0] if mirror else dirs[:,0]
    dz = dirs[:,2]
    dy = dirs[:,1]

    if mode == 'cylindrical':
        # Fallback for room view preview (approximate)
        hfov_rad = np.radians(hfov)
        u = np.arctan2(dx, -dz) / hfov_rad + 0.5
        vscale = (eq_h / eq_w) * hfov_rad
        v = 0.5 + dy / vscale
        valid = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
    else:
        u = np.arctan2(dx, -dz) / (2*np.pi) + 0.5
        v = np.arcsin(np.clip(dy, -1, 1)) / np.pi + 0.5
        valid = np.ones(len(u), dtype=bool)

    px = (u * (eq_w-1)).astype(np.float32)
    py = ((1.0-v) * (eq_h-1)).astype(np.float32)
    return px, py, valid

def build_remap(verts, uvs, faces, out_w, out_h, eq_w, eq_h, center, rot_mat,
                mirror=False, mode='equirect', hfov=360.0):
    map_x = np.full((out_h, out_w), np.nan, dtype=np.float32)
    map_y = np.full((out_h, out_w), np.nan, dtype=np.float32)
    hfov_rad = np.radians(hfov)

    # For cylindrical: precompute average wall distance for vertical scale
    if mode == 'cylindrical':
        all_pts = []
        for fv, ft in faces:
            all_pts.append(verts[fv[0]])
        all_pts = np.array(all_pts)
        offsets = all_pts - center
        horiz_dists = np.sqrt(offsets[:,0]**2 + offsets[:,2]**2)
        avg_dist = max(np.median(horiz_dists), 0.5)
        cyl_vscale = avg_dist * (eq_h / eq_w) * hfov_rad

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
            src_x, src_y, valid = dirs_to_uv(dirs, eq_w, eq_h, mirror, mode, hfov)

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
        src_x, src_y, valid_proj = dirs_to_uv(dirs, eq_w, eq_h, mirror, mode, hfov)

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
    r = subprocess.run(cmd, capture_output=True, text=True, **_SP_KWARGS)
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
    r = subprocess.run(cmd, capture_output=True, **_SP_KWARGS)
    if r.returncode != 0 or len(r.stdout) < w*h*3: return None
    return np.frombuffer(r.stdout[:w*h*3], dtype=np.uint8).reshape(h, w, 3)


# ─── Room view renderer ───────────────────────────────────────

def sample_equirect(dirs, eq_frame, rot_mat):
    """Sample equirectangular image at given 3D directions (N,3). Returns (N,3) BGR colors."""
    d = (rot_mat @ dirs.T).T
    u = np.arctan2(d[:,0], -d[:,2]) / (2*np.pi) + 0.5
    v = np.arcsin(np.clip(d[:,1], -1, 1)) / np.pi + 0.5
    eh, ew = eq_frame.shape[:2]
    px = np.clip((u * (ew-1)).astype(int), 0, ew-1)
    py = np.clip(((1.0-v) * (eh-1)).astype(int), 0, eh-1)
    return eq_frame[py, px]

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
    # Reversed X to mirror horizontally (inside-the-room perspective)
    xs = np.linspace(half_fov * aspect, -half_fov * aspect, out_w)
    gx, gy = np.meshgrid(xs, ys)

    # Ray directions in world space
    dirs = (gx[:,:,None] * right[None,None,:] +
            gy[:,:,None] * up[None,None,:] +
            forward[None,None,:])
    dirs = dirs / np.linalg.norm(dirs, axis=2, keepdims=True)
    flat_dirs = dirs.reshape(-1, 3)

    # Apply rotation and sample source image
    d = (rot_mat @ flat_dirs.T).T
    eh, ew = eq_frame.shape[:2]
    src_x, src_y, valid = dirs_to_uv(d, ew, eh, mirror, mode, hfov)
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
    valid_z = cam_z < -0.05
    sx = np.where(valid_z, (cam_x / (cam_z - 1e-9)) * f_scale / aspect * out_w/2 + out_w/2, -1)
    sy = np.where(valid_z, (cam_y / (cam_z - 1e-9)) * f_scale * out_h/2 + out_h/2, -1)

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
        cv2.line(img, (x0,y0), (x1,y1), (0, 255, 255), 2, cv2.LINE_AA)

    # Draw wall labels
    if wall_labels:
        for label, pos3d in wall_labels:
            r = pos3d - center
            cz = r @ forward
            if cz > -0.1: continue
            cx = r @ right
            cy = r @ up
            lx = int((cx / (cz - 1e-9)) * f_scale / aspect * out_w/2 + out_w/2)
            ly = int((cy / (cz - 1e-9)) * f_scale * out_h/2 + out_h/2)
            if 0 <= lx < out_w and 0 <= ly < out_h:
                # Shadow + text
                cv2.putText(img, label, (lx-1, ly+1), cv2.FONT_HERSHEY_SIMPLEX,
                           0.7, (0,0,0), 3, cv2.LINE_AA)
                cv2.putText(img, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX,
                           0.7, (0,255,255), 2, cv2.LINE_AA)

    return img


# ─── Video/file helpers ───────────────────────────────────────

PRORES_PROFILES = {
    "Proxy (0)": 0, "LT (1)": 1, "Standard (2)": 2,
    "HQ (3)": 3, "4444 (4)": 4, "4444 XQ (5)": 5
}
VIDEO_EXTS = {'.mov','.mp4','.mkv','.avi','.mxf','.m4v','.webm','.ts'}


# ─── GUI ───────────────────────────────────────────────────────

class App:
    PREV_W = 880
    PREV_H = 550
    PREV_EQ_W = 960
    PREV_EQ_H = 480

    def __init__(self, root):
        self.root = root
        root.title("Equirect → UV Remap v5.4")
        root.configure(bg='#1a1a1a')
        root.geometry("1300x900")
        root.minsize(1000, 700)

        self.verts = self.uvs = self.faces = None
        self.seam_edges = None
        self.wall_labels = None
        self.video_path = None
        self.video_info = None
        self.current_frame = None
        self.map_x = self.map_y = None
        self.obj_path = None
        self.output_path = None
        self.rendering = False
        self.rebuild_id = None
        self.show_room = True
        self.keyframes = []  # [(frame, pan, tilt, roll, cx, cy, cz), ...]

        self._build_ui()
        self._load_last_obj()

    def _build_ui(self):
        S = {'bg': '#1a1a1a', 'fg': '#ccc', 'font': ('Consolas', 9)}
        B = {'bg': '#333', 'fg': '#ccc', 'font': ('Consolas', 9),
             'relief': 'flat', 'padx': 6, 'pady': 3,
             'activebackground': '#555', 'activeforeground': '#fff'}

        left = tk.Frame(self.root, bg='#1a1a1a', width=340)
        left.pack(side='left', fill='y', padx=8, pady=8)
        left.pack_propagate(False)

        # ── Files ──
        self._section(left, "FILES")

        f = tk.Frame(left, bg='#1a1a1a')
        f.pack(fill='x', pady=2)
        tk.Button(f, text="OBJ...", width=8, command=self.load_obj, **B).pack(side='left')
        self.obj_lbl = tk.Label(f, text="none", anchor='w', **S)
        self.obj_lbl.pack(side='left', padx=6)

        f = tk.Frame(left, bg='#1a1a1a')
        f.pack(fill='x', pady=2)
        tk.Button(f, text="Input...", width=8, command=self.load_video, **B).pack(side='left')
        self.in_lbl = tk.Label(f, text="none", anchor='w', **S)
        self.in_lbl.pack(side='left', padx=6)

        f = tk.Frame(left, bg='#1a1a1a')
        f.pack(fill='x', pady=2)
        tk.Button(f, text="Output...", width=8, command=self.pick_output, **B).pack(side='left')
        self.out_lbl = tk.Label(f, text="none", anchor='w', **S)
        self.out_lbl.pack(side='left', padx=6)

        # ── Input mode ──
        self._section(left, "INPUT MODE")
        self.mode_frame = tk.Frame(left, bg='#1a1a1a')
        self.mode_frame.pack(fill='x', pady=2)
        self.mode_var = tk.StringVar(value="Equirectangular")
        for mode_label in ["Equirectangular", "Panoramic"]:
            tk.Radiobutton(self.mode_frame, text=mode_label, variable=self.mode_var, value=mode_label,
                           command=self._on_mode_change, bg='#1a1a1a', fg='#ccc',
                           selectcolor='#333', activebackground='#1a1a1a',
                           font=('Consolas', 9), indicatoron=0, padx=8, pady=2,
                           relief='flat').pack(side='left', padx=2)

        self.hfov_frame = tk.Frame(left, bg='#1a1a1a')
        self.hfov_frame.pack(fill='x')
        self.hfov_var = self._slider_in(self.hfov_frame, "HFOV", 30, 360, 160, res=1)
        self.hfov_frame.pack_forget()  # hidden by default (equirect mode)

        # ── Frame ──
        self._section(left, "FRAME")
        self.frame_var = tk.IntVar(value=0)
        ff = tk.Frame(left, bg='#1a1a1a')
        ff.pack(fill='x')
        self.frame_sl = tk.Scale(ff, from_=0, to=100, orient='horizontal',
                                  variable=self.frame_var, command=lambda _: self._on_frame(),
                                  bg='#1a1a1a', fg='#4af', troughcolor='#333',
                                  highlightthickness=0, font=('Consolas', 8),
                                  showvalue=0)
        self.frame_sl.pack(side='left', fill='x', expand=True)
        self.frame_entry = tk.Entry(ff, textvariable=self.frame_var, width=7,
                                     bg='#222', fg='#4af', font=('Consolas', 9),
                                     relief='flat', insertbackground='#4af', justify='right')
        self.frame_entry.pack(side='left', padx=(2,0))
        self.frame_entry.bind('<Return>', lambda _: self._on_frame())

        # ── Orientation ──
        self._section(left, "ORIENTATION")
        self.pan_var = self._slider(left, "Pan", -180, 180, 0)
        self.tilt_var = self._slider(left, "Tilt", -90, 90, 0)
        self.roll_var = self._slider(left, "Roll", -180, 180, 0)
        tk.Button(left, text="Reset orientation", command=self._reset_orient, **B).pack(fill='x', pady=2)

        # ── Projection center ──
        self._section(left, "PROJECTION CENTER")
        self.cx_var = self._slider(left, "X", -6, 6, 0, res=0.05)
        self.cy_var = self._slider(left, "Y", -4, 4, 0, res=0.05)
        self.cz_var = self._slider(left, "Z", -12, 9, -1.86, res=0.05)
        tk.Button(left, text="Reset center", command=self._reset_center, **B).pack(fill='x', pady=2)

        # ── Keyframes ──
        self._section(left, "KEYFRAMES")
        kf_btns = tk.Frame(left, bg='#1a1a1a')
        kf_btns.pack(fill='x', pady=2)
        tk.Button(kf_btns, text="Set Key", command=self._set_keyframe, **B).pack(side='left', fill='x', expand=True, padx=(0,2))
        tk.Button(kf_btns, text="Del Key", command=self._del_keyframe, **B).pack(side='left', fill='x', expand=True, padx=2)
        tk.Button(kf_btns, text="Clear", command=self._clear_keyframes, **B).pack(side='left', fill='x', expand=True, padx=(2,0))
        self.kf_list = tk.Text(left, height=3, bg='#222', fg='#4a5', font=('Consolas', 8),
                               wrap='word', relief='flat', padx=4, pady=4)
        self.kf_list.pack(fill='x', pady=2)
        self._update_kf_display()

        # ── Output settings ──
        self._section(left, "OUTPUT")
        grid = tk.Frame(left, bg='#1a1a1a')
        grid.pack(fill='x', pady=2)
        E = {'bg': '#222', 'fg': '#4af', 'font': ('Consolas',9),
             'relief': 'flat', 'insertbackground': '#4af'}

        tk.Label(grid, text="Size", width=8, anchor='w', **S).grid(row=0, column=0)
        self.out_w_var = tk.IntVar(value=3520)
        self.out_h_var = tk.IntVar(value=2200)
        tk.Entry(grid, textvariable=self.out_w_var, width=6, **E).grid(row=0, column=1, padx=2)
        tk.Label(grid, text="x", **S).grid(row=0, column=2)
        tk.Entry(grid, textvariable=self.out_h_var, width=6, **E).grid(row=0, column=3, padx=2)

        tk.Label(grid, text="Decode", width=8, anchor='w', **S).grid(row=1, column=0)
        self.eq_w_var = tk.IntVar(value=5760)
        self.eq_h_var = tk.IntVar(value=2880)
        tk.Entry(grid, textvariable=self.eq_w_var, width=6, **E).grid(row=1, column=1, padx=2)
        tk.Label(grid, text="x", **S).grid(row=1, column=2)
        tk.Entry(grid, textvariable=self.eq_h_var, width=6, **E).grid(row=1, column=3, padx=2)

        f = tk.Frame(left, bg='#1a1a1a')
        f.pack(fill='x', pady=2)
        tk.Label(f, text="ProRes", width=8, anchor='w', **S).pack(side='left')
        self.prores_var = tk.StringVar(value="HQ (3)")
        menu = tk.OptionMenu(f, self.prores_var, *PRORES_PROFILES.keys())
        menu.config(bg='#333', fg='#ccc', font=('Consolas',9), relief='flat',
                    highlightthickness=0, activebackground='#555')
        menu['menu'].config(bg='#333', fg='#ccc', font=('Consolas',9))
        menu.pack(side='left', fill='x', expand=True)

        self.rotate_var = tk.BooleanVar(value=True)
        tk.Checkbutton(left, text="Rotate UV 90° CCW (portrait → landscape)",
                       variable=self.rotate_var, command=self._on_orient,
                       bg='#1a1a1a', fg='#ccc', selectcolor='#333',
                       activebackground='#1a1a1a', font=('Consolas', 8)
                       ).pack(fill='x', pady=2)

        self.mirror_var = tk.BooleanVar(value=False)
        tk.Checkbutton(left, text="Mirror horizontally (flip left/right)",
                       variable=self.mirror_var, command=self._on_orient,
                       bg='#1a1a1a', fg='#ccc', selectcolor='#333',
                       activebackground='#1a1a1a', font=('Consolas', 8)
                       ).pack(fill='x', pady=2)

        # ── Remap save/load ──
        self._section(left, "REMAP TABLE")
        f = tk.Frame(left, bg='#1a1a1a')
        f.pack(fill='x', pady=2)
        tk.Button(f, text="Save...", command=self.save_remap, **B).pack(side='left', fill='x', expand=True, padx=(0,2))
        tk.Button(f, text="Load...", command=self.load_remap, **B).pack(side='left', fill='x', expand=True, padx=(2,0))
        self.remap_lbl = tk.Label(left, text="not saved", fg='#666', bg='#1a1a1a', font=('Consolas',8))
        self.remap_lbl.pack(anchor='w')

        # ── Render ──
        tk.Frame(left, bg='#333', height=1).pack(fill='x', pady=8)
        self.render_btn = tk.Button(left, text="RENDER", command=self.render,
                                     bg='#2a5a2a', fg='#fff', font=('Consolas', 11, 'bold'),
                                     relief='flat', padx=10, pady=6,
                                     activebackground='#3a7a3a', activeforeground='#fff')
        self.render_btn.pack(fill='x', pady=2)
        self.progress_var = tk.DoubleVar(value=0)
        self.progress = ttk.Progressbar(left, variable=self.progress_var, maximum=100)
        self.progress.pack(fill='x', pady=2)
        self.status = tk.Label(left, text="Ready", fg='#666', bg='#1a1a1a',
                               font=('Consolas', 8), anchor='w', wraplength=320)
        self.status.pack(fill='x', pady=(2,0))

        # ── Right panel: preview ──
        right = tk.Frame(self.root, bg='#111')
        right.pack(side='right', fill='both', expand=True, padx=(0,8), pady=8)

        # View toggle + room view selector
        top_bar = tk.Frame(right, bg='#111')
        top_bar.pack(fill='x', pady=(0,4))

        self.view_var = tk.StringVar(value="room")
        tk.Radiobutton(top_bar, text="Room View", variable=self.view_var, value="room",
                       command=self._on_view_toggle, bg='#111', fg='#ccc',
                       selectcolor='#333', activebackground='#222',
                       font=('Consolas', 9), indicatoron=0, padx=10, pady=3,
                       relief='flat').pack(side='left', padx=2)
        tk.Radiobutton(top_bar, text="UV Layout", variable=self.view_var, value="uv",
                       command=self._on_view_toggle, bg='#111', fg='#ccc',
                       selectcolor='#333', activebackground='#222',
                       font=('Consolas', 9), indicatoron=0, padx=10, pady=3,
                       relief='flat').pack(side='left', padx=2)

        self.cam_info = tk.Label(top_bar, text="  Drag to orbit", bg='#111', fg='#555',
                                 font=('Consolas', 8))
        self.cam_info.pack(side='left', padx=(20,0))

        # UV guide overlay
        self.guide_var = tk.BooleanVar(value=False)
        self.guide_img = None
        tk.Checkbutton(top_bar, text="UV Guide", variable=self.guide_var,
                       command=self._update_canvas, bg='#111', fg='#ccc',
                       selectcolor='#333', activebackground='#222',
                       font=('Consolas', 9)).pack(side='right', padx=4)
        tk.Button(top_bar, text="Load Guide", command=self._load_guide,
                  bg='#333', fg='#ccc', font=('Consolas', 8), relief='flat',
                  padx=4, pady=1).pack(side='right', padx=2)

        self.canvas = tk.Label(right, bg='#111')
        self.canvas.pack(fill='both', expand=True)
        self.photo = None

        # Free orbit camera state
        self.cam_yaw = 0.0
        self.cam_pitch = 0.0
        self._drag_start = None

        self.canvas.bind('<ButtonPress-1>', self._on_drag_start)
        self.canvas.bind('<B1-Motion>', self._on_drag_move)
        self.canvas.bind('<ButtonRelease-1>', self._on_drag_end)

    def _section(self, parent, text):
        tk.Label(parent, text=f"-- {text} --", fg='#555', bg='#1a1a1a',
                 font=('Consolas', 8)).pack(anchor='w', pady=(10,3))

    def _slider(self, parent, name, lo, hi, default, res=0.1):
        f = tk.Frame(parent, bg='#1a1a1a')
        f.pack(fill='x', pady=0)
        tk.Label(f, text=name, width=5, anchor='w',
                 bg='#1a1a1a', fg='#ccc', font=('Consolas',9)).pack(side='left')
        var = tk.DoubleVar(value=default)
        tk.Scale(f, from_=lo, to=hi, orient='horizontal', resolution=res,
                 variable=var, command=lambda _: self._on_orient(),
                 bg='#1a1a1a', fg='#4af', troughcolor='#333',
                 highlightthickness=0, font=('Consolas', 8), length=160,
                 showvalue=0).pack(side='left', fill='x', expand=True)
        entry = tk.Entry(f, textvariable=var, width=8, bg='#222', fg='#4af',
                         font=('Consolas', 9), relief='flat', insertbackground='#4af',
                         justify='right')
        entry.pack(side='left', padx=(2,0))
        entry.bind('<Return>', lambda _: self._on_orient())
        entry.bind('<FocusOut>', lambda _: self._on_orient())
        return var

    def _slider_in(self, parent, name, lo, hi, default, res=1):
        f = tk.Frame(parent, bg='#1a1a1a')
        f.pack(fill='x', pady=0)
        tk.Label(f, text=name, width=5, anchor='w',
                 bg='#1a1a1a', fg='#ccc', font=('Consolas',9)).pack(side='left')
        var = tk.DoubleVar(value=default)
        tk.Scale(f, from_=lo, to=hi, orient='horizontal', resolution=res,
                 variable=var, command=lambda _: self._on_orient(),
                 bg='#1a1a1a', fg='#4af', troughcolor='#333',
                 highlightthickness=0, font=('Consolas', 8), length=160,
                 showvalue=0).pack(side='left', fill='x', expand=True)
        entry = tk.Entry(f, textvariable=var, width=8, bg='#222', fg='#4af',
                         font=('Consolas', 9), relief='flat', insertbackground='#4af',
                         justify='right')
        entry.pack(side='left', padx=(2,0))
        entry.bind('<Return>', lambda _: self._on_orient())
        entry.bind('<FocusOut>', lambda _: self._on_orient())
        return var

    def _on_mode_change(self):
        if self.mode_var.get() == "Panoramic":
            self.hfov_frame.pack(fill='x', after=self.mode_frame)
        else:
            self.hfov_frame.pack_forget()
        self._schedule_rebuild()

    def _get_projection(self):
        """Return (mode, hfov) tuple for current input mode."""
        if self.mode_var.get() == "Panoramic":
            return 'cylindrical', self.hfov_var.get()
        return 'equirect', 360.0

    # ── File loading ──

    def load_obj(self):
        path = filedialog.askopenfilename(filetypes=[("OBJ","*.obj")])
        if not path: return
        self._load_obj_from_path(path)
        cfg = load_config()
        cfg['last_obj'] = path
        save_config(cfg)

    def _load_obj_from_path(self, path):
        if not os.path.isfile(path): return
        self._set_status("Parsing OBJ...")
        self.root.update()
        self.verts, self.uvs, self.faces = parse_obj(path)
        self.seam_edges = find_seam_edges(self.faces)
        self.wall_labels = compute_wall_labels(self.verts)
        self.obj_path = path
        self.obj_lbl.config(text=os.path.basename(path))
        self._set_status(f"OBJ: {len(self.verts)} verts, {len(self.faces)} tris, {len(self.seam_edges)} seam edges")
        self._schedule_rebuild()

    def _load_last_obj(self):
        cfg = load_config()
        path = cfg.get('last_obj')
        if path and os.path.isfile(path):
            self._load_obj_from_path(path)
        guide = cfg.get('last_guide')
        if guide and os.path.isfile(guide):
            self._load_guide_from_path(guide)

    def _load_guide(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images","*.jpg *.jpeg *.png *.tif *.tiff *.bmp")])
        if not path: return
        self._load_guide_from_path(path)
        cfg = load_config()
        cfg['last_guide'] = path
        save_config(cfg)

    def _load_guide_from_path(self, path):
        img = cv2.imread(path)
        if img is None: return
        self.guide_img = img
        self.guide_var.set(True)
        self._update_canvas()

    def load_video(self):
        path = filedialog.askopenfilename(
            filetypes=[("Video","*.mov *.mp4 *.mkv *.avi *.mxf")])
        if not path: return
        self._set_status("Probing...")
        info = probe_video(path)
        if not info:
            messagebox.showerror("Error", "Could not read video.")
            return
        self.video_path = path
        self.video_info = info
        self.in_lbl.config(text=os.path.basename(path))
        self.frame_sl.config(to=max(0, info['frame_count']-1))
        self.frame_var.set(0)
        self._set_status(f"{info['width']}x{info['height']} @ {info['fps']:.2f}fps, {info['frame_count']}f")
        base, _ = os.path.splitext(path)
        self.output_path = base + "_warped.mov"
        self.out_lbl.config(text=os.path.basename(self.output_path))
        self._extract_frame()

    def pick_output(self):
        path = filedialog.asksaveasfilename(defaultextension=".mov",
            filetypes=[("QuickTime","*.mov"),("MP4","*.mp4")])
        if not path: return
        self.output_path = path
        self.out_lbl.config(text=os.path.basename(path))

    # ── Remap save/load ──

    def save_remap(self):
        if self.verts is None:
            messagebox.showinfo("Info", "Load an OBJ first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".npz",
                                             filetypes=[("NumPy","*.npz")])
        if not path: return
        self._set_status("Building full-res remap...")
        self.root.update()
        out_w, out_h = self.out_w_var.get(), self.out_h_var.get()
        if self.rotate_var.get():
            rw, rh = out_h, out_w  # portrait internal
        else:
            rw, rh = out_w, out_h
        center = np.array([self.cx_var.get(), self.cy_var.get(), self.cz_var.get()])
        rot = rotation_matrix(self.pan_var.get(), self.tilt_var.get(), self.roll_var.get())
        mode, hfov = self._get_projection()
        mx, my = build_remap(self.verts, self.uvs, self.faces,
                             rw, rh, self.eq_w_var.get(), self.eq_h_var.get(), center, rot,
                             mirror=self.mirror_var.get(), mode=mode, hfov=hfov)
        np.savez_compressed(path, map_x=mx, map_y=my,
                            rotate=np.array([1 if self.rotate_var.get() else 0]))
        sz = os.path.getsize(path) / (1024*1024)
        self.remap_lbl.config(text=f"Saved ({sz:.1f}MB)")
        self._set_status("Remap saved.")

    def load_remap(self):
        path = filedialog.askopenfilename(filetypes=[("NumPy","*.npz")])
        if not path: return
        data = np.load(path)
        self.full_map_x = data['map_x']
        self.full_map_y = data['map_y']
        self.remap_lbl.config(text=f"Loaded: {os.path.basename(path)}")
        self._set_status("Remap loaded.")

    # ── Preview ──

    def _on_frame(self):
        self._extract_frame()

    def _on_orient(self):
        self._schedule_rebuild()

    def _on_view_toggle(self):
        self.show_room = self.view_var.get() == "room"
        self._update_canvas()

    def _on_drag_start(self, event):
        if self.show_room:
            self._drag_start = (event.x, event.y)

    def _on_drag_move(self, event):
        if not self.show_room or self._drag_start is None: return
        dx = event.x - self._drag_start[0]
        dy = event.y - self._drag_start[1]
        self._drag_start = (event.x, event.y)
        self.cam_yaw -= dx * 0.3
        self.cam_pitch = max(-85, min(85, self.cam_pitch - dy * 0.3))
        self.cam_info.config(text=f"  yaw:{self.cam_yaw:.0f}° pitch:{self.cam_pitch:.0f}°")
        self._update_canvas()

    def _on_drag_end(self, event):
        self._drag_start = None

    def _schedule_rebuild(self):
        if self.rebuild_id is not None:
            self.root.after_cancel(self.rebuild_id)
        self.rebuild_id = self.root.after(200, self._rebuild_preview)

    def _rebuild_preview(self):
        self.rebuild_id = None
        if self.verts is None: return
        self._set_status("Building preview remap...")
        self.root.update()
        center = np.array([self.cx_var.get(), self.cy_var.get(), self.cz_var.get()])
        rot = rotation_matrix(self.pan_var.get(), self.tilt_var.get(), self.roll_var.get())
        t0 = time.time()
        # When rotate is on, build remap in portrait (swapped dims), rotate after
        if self.rotate_var.get():
            rw, rh = self.PREV_H, self.PREV_W  # portrait internal
        else:
            rw, rh = self.PREV_W, self.PREV_H
        mode, hfov = self._get_projection()
        self.map_x, self.map_y = build_remap(
            self.verts, self.uvs, self.faces,
            rw, rh,
            self.PREV_EQ_W, self.PREV_EQ_H, center, rot,
            mirror=self.mirror_var.get(), mode=mode, hfov=hfov)
        self._set_status(f"Remap: {time.time()-t0:.2f}s")
        self._update_canvas()

    def _extract_frame(self):
        if not self.video_path or not self.video_info: return
        self._set_status("Extracting frame...")
        self.root.update()
        f = extract_frame(self.video_path, self.frame_var.get(),
                          self.video_info['fps'], self.PREV_EQ_W, self.PREV_EQ_H)
        if f is not None:
            self.current_frame = f
            self._set_status(f"Frame {self.frame_var.get()}")
            if self.map_x is None and self.verts is not None:
                self._rebuild_preview()
            else:
                self._update_canvas()
        else:
            self._set_status("Frame extraction failed")

    def _update_canvas(self):
        if self.current_frame is None: return

        if self.show_room and self.verts is not None:
            # Room view: free orbit camera inside room
            center = np.array([self.cx_var.get(), self.cy_var.get(), self.cz_var.get()])
            rot = rotation_matrix(self.pan_var.get(), self.tilt_var.get(), self.roll_var.get())
            mode, hfov_val = self._get_projection()
            result = render_room_view(
                self.verts, self.faces, self.current_frame, center, rot,
                cam_yaw=self.cam_yaw, cam_pitch=self.cam_pitch, fov=110,
                out_w=self.PREV_W, out_h=self.PREV_H,
                mirror=self.mirror_var.get(),
                seam_edges=getattr(self, 'seam_edges', None),
                wall_labels=getattr(self, 'wall_labels', None),
                mode=mode, hfov=hfov_val)
        elif self.map_x is not None:
            # UV layout view
            valid = (self.map_x >= 0) & (self.map_y >= 0)
            result = cv2.remap(self.current_frame, self.map_x, self.map_y,
                               cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
            result[~valid] = 0
            if self.rotate_var.get():
                result = cv2.rotate(result, cv2.ROTATE_90_COUNTERCLOCKWISE)
        else:
            result = cv2.resize(self.current_frame, (self.PREV_W, self.PREV_H))

        # Overlay UV guide if enabled and in UV Layout mode
        if not self.show_room and self.guide_var.get() and self.guide_img is not None:
            h, w = result.shape[:2]
            guide_resized = cv2.resize(self.guide_img, (w, h))
            cv2.addWeighted(guide_resized, 0.25, result, 0.75, 0, result)

        rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.config(image=self.photo)

    # ── Keyframes ──

    def _set_keyframe(self):
        f = self.frame_var.get()
        vals = (f, self.pan_var.get(), self.tilt_var.get(), self.roll_var.get(),
                self.cx_var.get(), self.cy_var.get(), self.cz_var.get())
        self.keyframes = [k for k in self.keyframes if k[0] != f]
        self.keyframes.append(vals)
        self.keyframes.sort(key=lambda k: k[0])
        self._update_kf_display()
        self._set_status(f"Keyframe set at frame {f}")

    def _del_keyframe(self):
        f = self.frame_var.get()
        before = len(self.keyframes)
        self.keyframes = [k for k in self.keyframes if k[0] != f]
        if len(self.keyframes) < before:
            self._update_kf_display()
            self._set_status(f"Keyframe at frame {f} deleted")
        else:
            self._set_status(f"No keyframe at frame {f}")

    def _clear_keyframes(self):
        self.keyframes = []
        self._update_kf_display()
        self._set_status("All keyframes cleared")

    def _update_kf_display(self):
        self.kf_list.delete('1.0', 'end')
        if not self.keyframes:
            self.kf_list.insert('1.0', "(no keyframes -- static orientation)")
        else:
            lines = []
            for k in self.keyframes:
                lines.append(f"f{k[0]}: P{k[1]:.1f} T{k[2]:.1f} R{k[3]:.1f}")
            self.kf_list.insert('1.0', '\n'.join(lines))

    # ── Render ──

    def render(self):
        if self.rendering:
            self.cancel_render = True
            return
        if not self.video_path:
            messagebox.showinfo("Info", "Load a video first.")
            return
        if self.verts is None and not hasattr(self, 'full_map_x'):
            messagebox.showinfo("Info", "Load an OBJ or remap table first.")
            return
        if not self.output_path:
            self.pick_output()
            if not self.output_path: return
        self.cancel_render = False
        self.rendering = True
        self.render_btn.config(text="CANCEL", bg='#5a2a2a')
        threading.Thread(target=self._render_thread, daemon=True).start()

    def _render_thread(self):
        try:
            out_w, out_h = self.out_w_var.get(), self.out_h_var.get()
            eq_w, eq_h = self.eq_w_var.get(), self.eq_h_var.get()
            profile = PRORES_PROFILES[self.prores_var.get()]
            do_rotate = self.rotate_var.get()
            mirror = self.mirror_var.get()
            animated = len(self.keyframes) >= 2
            mode, hfov_val = self._get_projection()

            remap_w = out_h if do_rotate else out_w
            remap_h = out_w if do_rotate else out_h

            if animated:
                self._status_safe("Building geometry map (once)...")
                pos3d_map = build_uv_to_3d_map(self.verts, self.uvs, self.faces, remap_w, remap_h)
                vals = interpolate_keyframes(self.keyframes, 0)
                center = np.array(vals[3:6])
                rot = rotation_matrix(vals[0], vals[1], vals[2])
                mx, my = apply_orientation(pos3d_map, eq_w, eq_h, center, rot, mirror,
                                           mode=mode, hfov=hfov_val)
                self._status_safe("Rendering with animation...")
            else:
                if hasattr(self, 'full_map_x') and self.full_map_x.shape == (remap_h, remap_w):
                    mx, my = self.full_map_x, self.full_map_y
                    self._status_safe("Using loaded remap...")
                else:
                    self._status_safe("Building full-res remap...")
                    center = np.array([self.cx_var.get(), self.cy_var.get(), self.cz_var.get()])
                    rot = rotation_matrix(self.pan_var.get(), self.tilt_var.get(), self.roll_var.get())
                    mx, my = build_remap(self.verts, self.uvs, self.faces,
                                         remap_w, remap_h, eq_w, eq_h, center, rot,
                                         mirror=mirror, mode=mode, hfov=hfov_val)

            info = self.video_info
            fc = info['frame_count']

            dec = subprocess.Popen(
                [FFMPEG,'-y','-hide_banner','-loglevel','error',
                 '-i', self.video_path, '-vf', f'scale={eq_w}:{eq_h}',
                 '-f','rawvideo','-pix_fmt','bgr24','pipe:1'],
                stdout=subprocess.PIPE, bufsize=eq_w*eq_h*3, **_SP_KWARGS)

            pix = 'yuv422p10le' if profile < 4 else 'yuva444p10le'
            enc = subprocess.Popen(
                [FFMPEG,'-y','-hide_banner','-loglevel','error',
                 '-f','rawvideo','-pix_fmt','bgr24','-s',f'{out_w}x{out_h}',
                 '-r', info['fps_str'], '-i','pipe:0',
                 '-c:v','prores_ks','-profile:v',str(profile),
                 '-pix_fmt',pix,'-vendor','apl0', self.output_path],
                stdin=subprocess.PIPE, bufsize=out_w*out_h*3, **_SP_KWARGS)

            fsz = eq_w * eq_h * 3
            t0 = time.time()
            n = 0
            last_vals = None
            try:
                while not self.cancel_render:
                    raw = dec.stdout.read(fsz)
                    if len(raw) < fsz: break
                    frame = np.frombuffer(raw, dtype=np.uint8).reshape(eq_h, eq_w, 3)

                    if animated:
                        vals = interpolate_keyframes(self.keyframes, n)
                        if vals != last_vals:
                            center = np.array(vals[3:6])
                            rot = rotation_matrix(vals[0], vals[1], vals[2])
                            mx, my = apply_orientation(pos3d_map, eq_w, eq_h, center, rot, mirror,
                                                       mode=mode, hfov=hfov_val)
                            last_vals = vals

                    warped = remap_frame(frame, mx, my)
                    if do_rotate:
                        warped = cv2.rotate(warped, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    enc.stdin.write(warped.tobytes())
                    n += 1
                    if n % 5 == 0 or n == 1:
                        el = time.time() - t0
                        fps_r = n/el if el > 0 else 0
                        eta = (fc-n)/fps_r if fps_r > 0 else 0
                        tag = " [anim]" if animated else ""
                        self._status_safe(f"Frame {n}/{fc} | {fps_r:.1f} fps | ETA {eta:.0f}s{tag}")
                        self.progress_var.set(n/fc*100 if fc else 0)
            finally:
                dec.stdout.close(); dec.wait()
                enc.stdin.close(); enc.wait()

            el = time.time() - t0
            msg = "Cancelled." if self.cancel_render else f"Done: {n}f in {el:.1f}s ({n/el:.1f} fps)"
            self._status_safe(msg)
            if not self.cancel_render: self.progress_var.set(100)
        except Exception as e:
            self._status_safe(f"Error: {e}")
        finally:
            self.rendering = False
            self.root.after(0, lambda: self.render_btn.config(text="RENDER", bg='#2a5a2a'))

    def _status_safe(self, text):
        self.root.after(0, lambda: self.status.config(text=text))

    def _reset_orient(self):
        self.pan_var.set(0); self.tilt_var.set(0); self.roll_var.set(0)
        self._schedule_rebuild()

    def _reset_center(self):
        self.cx_var.set(0); self.cy_var.set(0); self.cz_var.set(-1.86)
        self._schedule_rebuild()

    def _set_status(self, text):
        self.status.config(text=text)

def main():
    root = tk.Tk()
    App(root)
    root.mainloop()

if __name__ == '__main__':
    main()
