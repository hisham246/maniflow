"""Fused point clouds from the TIAGo Pro wrist (D405) and scene (D435) cameras.

Uses the calibration written by scripts/calibrate_cameras.py (calib/cameras.yaml):
  T_ee_wrist      wrist colour optical frame in arm_right_7_link
  T_torso_scene   scene colour optical frame in torso_lift_link
  intrinsics      wrist: the fitted/factory values (the bag's wrist camera_info is wrong)
  depth_scale     per-camera depth correction

Pipeline per frame, everything in torso_lift_link (the frame of state and action):
  aligned depth -> metres (x depth_scale) -> clip to the camera's working range
  -> back-project with the colour intrinsics -> transform (wrist: T_torso_ee(t) @ T_ee_wrist)
  -> merge -> crop box -> remove the table plane -> voxel downsample -> farthest point sampling

Table removal (table_mode):
  fused       (default) one plane, fitted on the merged cloud of the episode's first frame,
              removes the table from both cameras.
  per-camera  each camera's table is removed with its own plane: the scene camera's plane is
              fitted once per episode, the wrist camera's plane is refitted every frame. The wrist
              D405 sees the table 5-20 mm higher than the D435, with a tilt that changes with the
              arm pose, so with one plane its table points survive the margin. A wrist fit that is
              more than 3 cm or 8 deg away from the scene plane (e.g. it locked onto an object top)
              falls back to the scene plane.
Output: (num_points, 6) float32, xyz in metres + rgb in [0, 1].
"""

import cv2
import numpy as np
import yaml

DEPTH_RANGE_M = {'wrist': (0.07, 0.5), 'scene': (0.3, 1.2)}


def decode_compressed_depth(data):
    """sensor_msgs/CompressedImage from compressed_depth_image_transport, 16UC1 -> uint16 (H, W)."""
    data = bytes(data)
    if data[12:16] == b'\x89PNG':
        data = data[12:]  # ConfigHeader: int32 format + 2 float32 quantisation params
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None or img.dtype != np.uint16:
        raise ValueError('not a 16-bit compressedDepth PNG')
    return img


def backproject(depth_m, K, D, mask=None):
    """Depth image (m) -> camera-frame points for valid pixels (in mask if given)."""
    v, u = np.nonzero((depth_m > 0) if mask is None else (mask & (depth_m > 0)))
    z = depth_m[v, u]
    if len(z) == 0:  # e.g. the board region is occluded or has no depth
        return np.zeros((0, 3)), (v, u)
    rays = cv2.undistortPoints(np.stack([u, v], -1).astype(np.float64).reshape(-1, 1, 2), K, D).reshape(-1, 2)
    return np.column_stack([rays * z[:, None], z]), (v, u)


def pixel_rays(K, D, width, height):
    """(H, W, 2) normalised image coordinates (x/z, y/z) for every pixel, distortion removed."""
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    pts = np.stack([u, v], -1).reshape(-1, 1, 2)
    return cv2.undistortPoints(pts, K, D).reshape(height, width, 2)


def voxel_downsample(xyz, rgb, voxel):
    """Average points (and colours) per voxel."""
    if voxel <= 0 or len(xyz) == 0:
        return xyz, rgb
    keys = np.floor(xyz / voxel).astype(np.int64)
    keys -= keys.min(0)
    dims = keys.max(0) + 1
    flat = (keys[:, 0] * dims[1] + keys[:, 1]) * dims[2] + keys[:, 2]   # one int64 per voxel
    _, inv, counts = np.unique(flat, return_inverse=True, return_counts=True)
    out = np.stack([np.bincount(inv, weights=c, minlength=len(counts))
                    for c in np.column_stack([xyz, rgb]).T], 1) / counts[:, None]
    return out[:, :3], out[:, 3:]


def farthest_point_sampling(xyz, k, seed=0):
    """Indices of k points by farthest point sampling (pads by resampling if fewer points)."""
    n = len(xyz)
    if n == 0:
        return np.zeros(0, np.int64)
    if n <= k:
        extra = np.random.default_rng(seed).choice(n, k - n, replace=True) if n < k else []
        return np.concatenate([np.arange(n), extra]).astype(np.int64)
    idx = np.empty(k, np.int64)
    idx[0] = np.random.default_rng(seed).integers(n)
    dist = np.full(n, np.inf)
    for i in range(1, k):
        dist = np.minimum(dist, np.sum((xyz - xyz[idx[i - 1]]) ** 2, axis=1))
        idx[i] = int(np.argmax(dist))
    return idx


def sample_points(xyz, k, seed=0, max_fps_input=8192):
    """k indices by FPS: pytorch3d on GPU if available, else numpy on a random subset of <= max_fps_input."""
    n = len(xyz)
    if n > k:
        try:
            import torch
            from pytorch3d.ops import sample_farthest_points
            dev = 'cuda' if torch.cuda.is_available() else 'cpu'
            if dev == 'cuda':
                _, idx = sample_farthest_points(torch.as_tensor(xyz, dtype=torch.float32, device=dev)[None], K=k,
                                                random_start_point=False)
                return idx[0].cpu().numpy().astype(np.int64)
        except ImportError:
            pass
    if n > max_fps_input:
        sub = np.sort(np.random.default_rng(seed).choice(n, max_fps_input, replace=False))
        return sub[farthest_point_sampling(xyz[sub], k, seed)]
    return farthest_point_sampling(xyz, k, seed)


def fit_table_plane(xyz, max_tilt_deg=10.0, tol=0.005, iters=300, seed=0):
    """RANSAC for the largest near-horizontal plane: (unit normal pointing up, offset d) with n.x = d."""
    rng = np.random.default_rng(seed)
    best = None
    if len(xyz) < 100:
        return None
    for _ in range(iters):
        s = xyz[rng.choice(len(xyz), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n = n / norm
        if n[2] < 0:
            n = -n
        if n[2] < np.cos(np.radians(max_tilt_deg)):
            continue
        count = np.sum(np.abs(xyz @ n - n @ s[0]) < tol)
        if best is None or count > best[0]:
            best = (count, n, float(n @ s[0]))
    if best is None:
        return None
    # refine on inliers
    _, n, d = best
    inl = xyz[np.abs(xyz @ n - d) < tol]
    c = inl.mean(0)
    n = np.linalg.svd(inl - c, full_matrices=False)[2][2]
    n = n if n[2] > 0 else -n
    return n, float(n @ c)


class PointCloudBuilder:
    def __init__(self, calib_path, num_points=1024, crop=None, voxel=0.005, table_margin=0.01,
                 cameras=('wrist', 'scene'), depth_unit_m=0.001, table_mode='fused', wrist_max_depth=None,
                 table_z=None, table_z_window=0.05):
        # table_z: known table height (m, torso_lift_link). The table fit then only uses points within
        # table_z_window of it, so a large raised surface (e.g. the top of a box) cannot be taken for
        # the table; if no plane is found there, the horizontal plane z = table_z is used.
        self.table_z = None if table_z is None else float(table_z)
        self.table_z_window = float(table_z_window)
        if table_mode not in ('fused', 'per-camera'):
            raise ValueError(f'table_mode must be fused or per-camera, not {table_mode!r}')
        self.table_mode = table_mode
        # per-builder copy; wrist_max_depth shortens the wrist range (D405 depth on the white
        # table is biased upwards by 15-20 mm at 0.4-0.5 m but within ~4 mm at 0.2-0.3 m)
        self.depth_range = dict(DEPTH_RANGE_M)
        if wrist_max_depth is not None:
            self.depth_range['wrist'] = (DEPTH_RANGE_M['wrist'][0], float(wrist_max_depth))
        cal = yaml.safe_load(open(calib_path))
        self.cal = cal
        self.X = np.array(cal['T_ee_wrist']['matrix'])
        self.T_torso_scene = np.array(cal['T_torso_scene']['matrix'])
        self.intr = {name: (np.array(cal[name]['intrinsics']['K']), np.array(cal[name]['intrinsics']['D']),
                            cal[name]['intrinsics']['width'], cal[name]['intrinsics']['height'])
                     for name in ('wrist', 'scene')}
        self.scale = {k: cal.get('depth_scale', {}).get(k, 1.0) * depth_unit_m for k in ('wrist', 'scene')}
        self.rays = {name: pixel_rays(K, D, w, h) for name, (K, D, w, h) in self.intr.items()}
        self.num_points = num_points
        self.crop = None if crop is None else (np.asarray(crop[:3]), np.asarray(crop[3:]))
        self.voxel = voxel
        self.table_margin = table_margin
        self.cameras = tuple(cameras)
        self.table = None  # (normal, d), set by set_table() or the first frame
        self.table_cam = {}  # per-camera mode: name -> (normal, d); the wrist entry is per frame
        self.table_stats = {'wrist_fits': 0, 'wrist_fallbacks': 0}

    def config(self):
        return dict(num_points=self.num_points, voxel_m=self.voxel, table_margin_m=self.table_margin,
                    table_mode=self.table_mode, table_z_m=self.table_z,
                    table_z_window_m=self.table_z_window if self.table_z is not None else None,
                    crop=None if self.crop is None else [list(map(float, self.crop[0])), list(map(float, self.crop[1]))],
                    cameras=list(self.cameras), depth_scale={k: self.cal.get('depth_scale', {}).get(k, 1.0)
                                                             for k in ('wrist', 'scene')},
                    depth_range_m={k: list(v) for k, v in self.depth_range.items()},
                    frame='torso_lift_link', channels='xyz (m) + rgb [0, 1]')

    def camera_points(self, name, depth_raw, rgb, T_torso_cam):
        """One camera: raw uint16 aligned depth + RGB (H, W, 3) uint8 -> torso-frame xyz, rgb."""
        h, w = depth_raw.shape
        rays = self.rays[name]
        if rays.shape[:2] != (h, w):
            raise ValueError(f'{name}: depth {w}x{h} does not match intrinsics {rays.shape[1]}x{rays.shape[0]}')
        z = depth_raw.astype(np.float64) * self.scale[name]
        lo, hi = self.depth_range[name]
        valid = (z > lo) & (z < hi)
        z = z[valid]
        xyz = np.column_stack([rays[valid] * z[:, None], z])
        xyz = xyz @ T_torso_cam[:3, :3].T + T_torso_cam[:3, 3]
        if rgb.shape[:2] != (h, w):
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        return xyz, rgb[valid].astype(np.float64) / 255.0

    def _fit_table(self, xyz, seed=0):
        """fit_table_plane, restricted to points near table_z when it is set."""
        if self.table_z is None:
            return fit_table_plane(xyz, seed=seed)
        near = xyz[np.abs(xyz[:, 2] - self.table_z) < self.table_z_window]
        plane = fit_table_plane(near, seed=seed) if len(near) >= 100 else None
        return plane if plane is not None else (np.array([0.0, 0.0, 1.0]), self.table_z)

    def set_table(self, xyz):
        """Fit the table plane from a (cropped) cloud, e.g. the scene camera's first frame."""
        self.table = self._fit_table(xyz)
        return self.table

    def reset_table(self):
        """Forget the fitted table planes (call at the start of every episode)."""
        self.table = None
        self.table_cam = {}

    @staticmethod
    def _subsample(xyz, n, seed):
        if len(xyz) <= n:
            return xyz
        return xyz[np.random.default_rng(seed).choice(len(xyz), n, replace=False)]

    def _camera_table(self, name, xyz, seed, max_dz=0.03, max_angle_deg=8.0):
        """per-camera mode: the plane used to remove this camera's table points."""
        if name != 'wrist':
            if name not in self.table_cam:
                self.table_cam[name] = self._fit_table(self._subsample(xyz, 50000, seed), seed)
            return self.table_cam[name]
        ref = self.table_cam.get('scene')
        self.table_stats['wrist_fits'] += 1
        plane = self._fit_table(self._subsample(xyz, 30000, seed), seed)
        if plane is None or ref is None:
            if plane is None:
                self.table_stats['wrist_fallbacks'] += 1
            return plane if plane is not None else ref
        (n, d), (n0, d0) = plane, ref
        c = np.median(xyz[:, :2], axis=0)  # compare the two planes' heights under the wrist points
        dz = (d - n[:2] @ c) / n[2] - (d0 - n0[:2] @ c) / n0[2]
        angle = np.degrees(np.arccos(np.clip(n @ n0, -1.0, 1.0)))
        if abs(dz) > max_dz or angle > max_angle_deg:
            self.table_stats['wrist_fallbacks'] += 1
            return ref
        return plane

    def build(self, wrist=None, scene=None, T_torso_ee=None, seed=0, return_dense=False, T_ee_wrist=None):
        """wrist/scene: (raw depth uint16, rgb uint8) or None. Returns (num_points, 6) float32.

        T_ee_wrist overrides the calibrated wrist extrinsic (e.g. for episodes recorded with the
        wrist camera knocked out of place)."""
        parts = {}
        if 'scene' in self.cameras and scene is not None:  # scene first: per-camera mode needs its plane
            parts['scene'] = self.camera_points('scene', *scene, self.T_torso_scene)
        if 'wrist' in self.cameras and wrist is not None:
            parts['wrist'] = self.camera_points('wrist', *wrist, T_torso_ee @ (self.X if T_ee_wrist is None else T_ee_wrist))
        if not parts:
            raise ValueError('no camera data')
        if self.crop is not None:
            for name, (xyz, rgb) in parts.items():
                keep = np.all((xyz >= self.crop[0]) & (xyz <= self.crop[1]), axis=1)
                parts[name] = (xyz[keep], rgb[keep])
        if self.table_margin is not None and self.table_mode == 'per-camera':
            for name, (xyz, rgb) in parts.items():
                plane = self._camera_table(name, xyz, seed) if len(xyz) else None
                if plane is not None:
                    n, d = plane
                    keep = xyz @ n - d > self.table_margin
                    parts[name] = (xyz[keep], rgb[keep])
        xyz = np.concatenate([p[0] for p in parts.values()])
        rgb = np.concatenate([p[1] for p in parts.values()])
        if self.table_margin is not None and self.table_mode == 'fused':
            if self.table is None:
                self.set_table(xyz)
            if self.table is not None:
                n, d = self.table
                keep = xyz @ n - d > self.table_margin
                xyz, rgb = xyz[keep], rgb[keep]
        dense = (xyz, rgb)
        xyz, rgb = voxel_downsample(xyz, rgb, self.voxel)
        idx = sample_points(xyz, self.num_points, seed)
        out = np.zeros((self.num_points, 6), np.float32)
        if len(idx):
            out[:, :3], out[:, 3:] = xyz[idx], rgb[idx]
        return (out, dense) if return_dense else out


def write_ply(path, xyz, rgb):
    rec = np.empty(len(xyz), dtype=[('p', '<f4', 3), ('c', 'u1', 3)])
    rec['p'] = xyz
    rec['c'] = np.clip(np.asarray(rgb) * 255, 0, 255).astype(np.uint8)
    with open(path, 'wb') as f:
        f.write((f'ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n'
                 'property float x\nproperty float y\nproperty float z\n'
                 'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n').encode())
        f.write(rec.tobytes())
