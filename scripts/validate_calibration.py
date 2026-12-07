"""Validate a camera calibration (calib/cameras.yaml) on a separate validation bag.

The validation bag is recorded like the calibration bag, but with the board in a
NEW place and with aligned depth for both cameras:

    ros2 bag record -s sqlite3 -o calib_validation /joint_states /tf /tf_static \
      /wrist/color/image_rect_raw/compressed /wrist/color/camera_info \
      /wrist/aligned_depth_to_color/image_raw/compressedDepth /wrist/aligned_depth_to_color/camera_info \
      /scene/color/image_raw/compressed /scene/color/camera_info \
      /scene/aligned_depth_to_color/image_raw/compressedDepth /scene/aligned_depth_to_color/camera_info

Checks (all on data the calibration never saw):
  A  wrist hand-eye generalises: board position in torso_lift_link from every held
     arm pose (T_torso_ee * T_ee_wrist * T_wrist_board) agrees
  B  wrist and scene camera agree: the board seen through the arm vs through the D435
     (T_torso_scene * T_scene_board), per held pose; this is how far apart the two
     point clouds will be
  C  depth agrees with colour, per camera: measured depth on the board vs the depth
     the colour-image board pose predicts (depth scale/units, alignment, intrinsics)
  D  fused point clouds agree: each wrist depth cloud vs the scene depth cloud in
     torso_lift_link, around the board

Example:
    python scripts/validate_calibration.py /home/aist/calib_validation calib/cameras.yaml \
        --ply calib/validation_fused.ply
"""

import argparse
import struct
from pathlib import Path

import cv2
import numpy as np
import yaml
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore
from scipy.spatial import cKDTree

from calibrate_cameras import (detect_board_pose, inv_T, make_board, mean_T, pose7_to_T,
                               read_bag, spread, still_segments)
from tiago_bag_to_zarr import interp_pose, stamp_ns

DEPTH_TOPICS = {'wrist': '/wrist/aligned_depth_to_color/image_raw/compressedDepth',
                'scene': '/scene/aligned_depth_to_color/image_raw/compressedDepth'}
DEPTH_RANGE_M = {'wrist': (0.07, 0.5), 'scene': (0.3, 1.2)}

# pass thresholds
A_RMS_MM = 5.0
B_MM, B_DEG = 5.0, 1.0
C_SCALE_PCT, C_OFFSET_MM = 1.0, {'wrist': 2.0, 'scene': 7.0}
D_MEDIAN_MM = 3.0


def decode_compressed_depth(data):
    """sensor_msgs/CompressedImage from compressed_depth_image_transport, 16UC1 -> uint16 (H, W)."""
    data = bytes(data)
    if data[12:16] == b'\x89PNG':
        data = data[12:]  # ConfigHeader: int32 format + 2 float32 quantisation params
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None or img.dtype != np.uint16:
        raise ValueError('not a 16-bit compressedDepth PNG')
    return img


def read_depth(bag_dir):
    ts = get_typestore(Stores.ROS2_HUMBLE)
    out = {name: ([], []) for name in DEPTH_TOPICS}
    with Reader(bag_dir) as reader:
        conns = [c for c in reader.connections if c.topic in DEPTH_TOPICS.values()]
        for c, _, raw in reader.messages(connections=conns):
            m = ts.deserialize_cdr(raw, c.msgtype)
            name = next(k for k, v in DEPTH_TOPICS.items() if v == c.topic)
            out[name][0].append(stamp_ns(m.header))
            out[name][1].append(bytes(m.data))
    for name, (t, d) in out.items():
        order = np.argsort(t, kind='stable')
        out[name] = (np.asarray(t, np.int64)[order], [d[i] for i in order])
    return out


def board_corners_3d(board):
    return np.asarray(board.getChessboardCorners(), np.float64)


def transform(T, pts):
    return pts @ T[:3, :3].T + T[:3, 3]


def board_distance(Ta, Tb, corners):
    """Mean distance (mm) between the board's corners placed by two poses, and angle (deg)."""
    d = np.linalg.norm(transform(Ta, corners) - transform(Tb, corners), axis=1).mean() * 1000
    _, deg = spread([Ta], Tb)
    return float(d), float(deg[0])


def backproject(depth_m, K, D, mask=None):
    """Depth image (m) -> camera-frame points for valid pixels (in mask if given)."""
    v, u = np.nonzero((depth_m > 0) if mask is None else (mask & (depth_m > 0)))
    z = depth_m[v, u]
    rays = cv2.undistortPoints(np.stack([u, v], -1).astype(np.float64).reshape(-1, 1, 2), K, D).reshape(-1, 2)
    return np.column_stack([rays * z[:, None], z]), (v, u)


def board_mask(shape, img_pts, shrink=0.85):
    hull = cv2.convexHull(img_pts.astype(np.float32)).reshape(-1, 2)
    c = hull.mean(0)
    hull = c + (hull - c) * shrink  # stay clear of the board edge
    mask = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(mask, np.round(hull).astype(np.int32), 1)
    return mask.astype(bool)


def depth_vs_board(depth_m, K, D, T_cam_board, img_pts):
    """Measured depth on the board vs depth predicted by the colour PnP pose (ray-plane)."""
    mask = board_mask(depth_m.shape, img_pts)
    pts, _ = backproject(depth_m, K, D, mask)
    if len(pts) < 200:
        return None
    n = T_cam_board[:3, 2]                   # board normal in camera frame
    p0 = T_cam_board[:3, 3]
    rays = pts / pts[:, 2:3]                 # z = 1 rays
    z_pred = (n @ p0) / (rays @ n)
    z_meas = pts[:, 2]
    on_board = np.abs(z_meas - z_pred) < 0.03   # drop occluders (e.g. gripper fingers) in front of the board
    if on_board.sum() < 200:
        return None
    occluded = 1 - on_board.mean()
    pts, z_pred, z_meas = pts[on_board], z_pred[on_board], z_meas[on_board]
    ratio = z_meas / z_pred
    # plane fit to the measured points: angle against the PnP normal
    c = pts.mean(0)
    normal = np.linalg.svd(pts - c, full_matrices=False)[2][2]
    angle = np.degrees(np.arccos(min(1.0, abs(normal @ n))))
    return dict(n=len(pts), occluded=float(occluded), dist_m=float(np.median(z_pred)),
                scale_pct=float((np.median(ratio) - 1) * 100),
                offset_mm=float(np.median(z_meas - z_pred) * 1000),
                noise_mm=float(np.std((z_meas - z_pred) * 1000)), angle_deg=float(angle))


def nearest(t_src, t):
    i = int(np.clip(np.searchsorted(t_src, t), 1, len(t_src) - 1))
    return i - 1 if t - t_src[i - 1] <= t_src[i] - t else i


def write_ply(path, clouds):
    """clouds: list of ((N, 3) points, (r, g, b))."""
    pts = np.concatenate([p for p, _ in clouds])
    col = np.concatenate([np.tile(np.asarray(c, np.uint8), (len(p), 1)) for p, c in clouds])
    with open(path, 'wb') as f:
        f.write((f'ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\n'
                 'property float x\nproperty float y\nproperty float z\n'
                 'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n').encode())
        rec = np.empty(len(pts), dtype=[('p', '<f4', 3), ('c', 'u1', 3)])
        rec['p'], rec['c'] = pts, col
        f.write(rec.tobytes())


def verdict(ok):
    return 'PASS' if ok else 'FAIL'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag_dir', type=Path)
    ap.add_argument('calib', type=Path, help='cameras.yaml from calibrate_cameras.py')
    ap.add_argument('--depth-unit-m', type=float, default=0.001, help='metres per depth count (default mm)')
    ap.add_argument('--min-corners', type=int, default=10)
    ap.add_argument('--max-reproj-px', type=float, default=1.0)
    ap.add_argument('--joints', choices=['tf', 'absolute'], default=None,
                    help='arm pose source; default: whatever cameras.yaml was calibrated with')
    ap.add_argument('--depth-scale', type=float, nargs=2, metavar=('WRIST', 'SCENE'), default=None,
                    help='multiply each camera\'s depth by this factor (default: depth_scale from cameras.yaml, else 1)')
    ap.add_argument('--ply', type=Path, help='write the fused clouds (wrist: one colour per pose, scene: grey)')
    args = ap.parse_args()

    cal = yaml.safe_load(open(args.calib))
    b = cal['board']
    board = make_board(argparse.Namespace(squares_x=b['squares'][0], squares_y=b['squares'][1],
                                          square_mm=b['square_mm'], marker_mm=b['marker_mm'],
                                          dict=b['dictionary']))
    corners3d = board_corners_3d(board)
    X = np.array(cal['T_ee_wrist']['matrix'])
    T_ts = np.array(cal['T_torso_scene']['matrix'])
    intr = {'wrist': (np.array(cal['wrist']['intrinsics']['K']), np.array(cal['wrist']['intrinsics']['D']))}
    print(f"wrist intrinsics from {args.calib} ({cal['wrist']['intrinsics'].get('source', '?')})")

    scale = dict(zip(('wrist', 'scene'), args.depth_scale)) if args.depth_scale else \
        {k: cal.get('depth_scale', {}).get(k, 1.0) for k in ('wrist', 'scene')}
    if any(v != 1.0 for v in scale.values()):
        print(f'depth scale factors: wrist {scale["wrist"]:.4f}, scene {scale["scene"]:.4f}')
    joints = args.joints or cal.get('joints', 'tf')
    print(f'arm pose from: {joints}')
    ee_t, ee, images, infos = read_bag(args.bag_dir, joints)
    intr['scene'] = (infos['scene']['K'], infos['scene']['D'])
    depth = read_depth(args.bag_dir)
    print(', '.join(f'{k}: {len(v[0])} colour / {len(depth[k][0])} depth' for k, v in images.items()))

    w_t = np.asarray(images['wrist'][0], np.int64)
    order = np.argsort(w_t, kind='stable')
    w_t, w_frames = w_t[order], [images['wrist'][1][i] for i in order]
    s_t = np.asarray(images['scene'][0], np.int64)
    order = np.argsort(s_t, kind='stable')
    s_t, s_frames = s_t[order], [images['scene'][1][i] for i in order]
    segments = still_segments(w_t, ee_t, ee, 0.6, 1.0, 0.2, 0.3)
    print(f'{len(segments)} still periods\n')

    def detect(name, frame):
        bgr = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR)
        det = detect_board_pose(bgr, board, *intr[name], args.min_corners)
        return None if det is None or det[1] > args.max_reproj_px else det

    def depth_m(name, t):
        dt, dd = depth[name]
        i = nearest(dt, t)
        return (decode_compressed_depth(dd[i]).astype(np.float64) * args.depth_unit_m * scale[name],
                abs(dt[i] - t) / 1e6)

    rows, boards_w, C = [], [], {'wrist': [], 'scene': []}
    clouds_w, scene_cloud = [], None
    rng = np.random.default_rng(0)
    for k, seg in enumerate(segments):
        # wrist: average the board pose over the still period; keep the best frame for depth
        dets = [(i, d) for i in seg[::2] if (d := detect('wrist', w_frames[i])) is not None]
        if len(dets) < 3:
            continue
        T_wb = mean_T([d[0] for _, d in dets])
        i_best, d_best = max(dets, key=lambda x: x[1][2])
        A = pose7_to_T(interp_pose(ee_t.astype(np.float64), ee, np.array([float(w_t[i_best])]))[0])
        board_w = A @ X @ T_wb
        boards_w.append(board_w)
        row = dict(seg=k, dist=np.linalg.norm(T_wb[:3, 3]), corners=d_best[2], b_mm=None, b_deg=None)

        # scene: same time window
        t0, t1 = w_t[seg[0]], w_t[seg[-1]]
        sidx = np.flatnonzero((s_t >= t0) & (s_t <= t1))[::2]
        sdets = [(i, d) for i in sidx if (d := detect('scene', s_frames[i])) is not None]
        if len(sdets) >= 3:
            board_s = T_ts @ mean_T([d[0] for _, d in sdets])
            row['b_mm'], row['b_deg'] = board_distance(board_w, board_s, corners3d)
        rows.append(row)

        # depth checks (C) and clouds (D)
        obj, img = board.matchImagePoints(*d_best[3])
        dm, dt_ms = depth_m('wrist', w_t[i_best])
        r = depth_vs_board(dm, *intr['wrist'], d_best[0], img.reshape(-1, 2))
        if r:
            C['wrist'].append(r)
        lo, hi = DEPTH_RANGE_M['wrist']
        pts, _ = backproject(np.where((dm > lo) & (dm < hi), dm, 0), *intr['wrist'])
        clouds_w.append(transform(A @ X, pts))
        if sdets:
            i_s, d_s = max(sdets, key=lambda x: x[1][2])
            dms, _ = depth_m('scene', s_t[i_s])
            obj_s, img_s = board.matchImagePoints(*d_s[3])
            r = depth_vs_board(dms, *intr['scene'], d_s[0], img_s.reshape(-1, 2))
            if r:
                C['scene'].append(r)
            if scene_cloud is None:
                lo, hi = DEPTH_RANGE_M['scene']
                pts, _ = backproject(np.where((dms > lo) & (dms < hi), dms, 0), *intr['scene'])
                scene_cloud = transform(T_ts, pts)

    if len(boards_w) < 3:
        raise SystemExit('fewer than 3 usable wrist poses')
    far = sum(r['dist'] > DEPTH_RANGE_M['wrist'][1] for r in rows)
    print(f'{len(boards_w)} of {len(segments)} still periods usable (board seen in >= 3 frames)')
    if far:
        print(f'WARNING: {far} of {len(rows)} wrist poses are farther than {DEPTH_RANGE_M["wrist"][1]} m from '
              'the board: outside the D405 depth range, and the board pose is less precise. '
              'Re-record with the wrist 0.2-0.4 m from the board.')
    print()

    # ---- A
    ref = mean_T(boards_w)
    a_mm = np.array([board_distance(Tb, ref, corners3d)[0] for Tb in boards_w])
    a_deg = spread(boards_w, ref)[1]
    a_rms = float(np.sqrt(np.mean(a_mm ** 2)))

    print('pose  dist(m) corners | A: board vs mean (mm, deg) | B: wrist vs scene (mm, deg)')
    for row, mm, dg in zip(rows, a_mm, a_deg):
        b = '   (scene: board not seen)' if row['b_mm'] is None else f"   {row['b_mm']:6.2f} {row['b_deg']:5.2f}"
        print(f"{row['seg']:4d}  {row['dist']:6.2f}  {row['corners']:5d}   |   {mm:6.2f} {dg:5.2f}           |{b}")

    print(f'\nA  wrist hand-eye on a new board placement: {len(boards_w)} poses, '
          f'RMS {a_rms:.2f} mm, max {a_mm.max():.2f} mm / {a_deg.max():.2f} deg '
          f'-> {verdict(a_rms <= A_RMS_MM)} (<= {A_RMS_MM} mm RMS)')

    b_rows = [r for r in rows if r['b_mm'] is not None]
    if b_rows:
        bm = np.array([r['b_mm'] for r in b_rows])
        bd = np.array([r['b_deg'] for r in b_rows])
        ok = np.median(bm) <= B_MM and np.median(bd) <= B_DEG
        print(f'B  wrist vs scene camera: {len(b_rows)} poses, median {np.median(bm):.2f} mm / '
              f'{np.median(bd):.2f} deg, max {bm.max():.2f} mm / {bd.max():.2f} deg '
              f'-> {verdict(ok)} (median <= {B_MM} mm, {B_DEG} deg)')
    else:
        print('B  wrist vs scene camera: the D435 never saw the board during a held pose -> NOT RUN')

    for name in ('wrist', 'scene'):
        rs = C[name]
        if not rs:
            print(f'C  depth vs colour ({name}): no usable frames -> NOT RUN')
            continue
        sc = np.median([r['scale_pct'] for r in rs])
        off = np.median([r['offset_mm'] for r in rs])
        ang = np.median([r['angle_deg'] for r in rs])
        noise = np.median([r['noise_mm'] for r in rs])
        dist = np.median([r['dist_m'] for r in rs])
        ok = abs(sc) <= C_SCALE_PCT or abs(off) <= C_OFFSET_MM[name]
        hint = ''
        if dist > DEPTH_RANGE_M[name][1]:
            hint = f'  <- board beyond the {name} depth range ({DEPTH_RANGE_M[name][1]} m): not meaningful'
        if abs(sc) > 50:
            hint = f'  <- depth units look wrong; try --depth-unit-m {args.depth_unit_m / (1 + sc / 100):.6f}'
        print(f'C  depth vs colour ({name}): {len(rs)} frames at ~{dist:.2f} m, depth/predicted '
              f'{sc:+.2f}%, offset {off:+.1f} mm, noise {noise:.1f} mm, plane angle {ang:.2f} deg '
              f'-> {verdict(ok)} (|scale| <= {C_SCALE_PCT}% or |offset| <= {C_OFFSET_MM[name]} mm){hint}')

    if scene_cloud is not None and clouds_w:
        # region of interest: around the board, in torso_lift_link
        centre = transform(ref, corners3d).mean(0)
        roi = lambda p: p[np.linalg.norm(p - centre, axis=1) < 0.25]
        tree = cKDTree(roi(scene_cloud))
        meds = []
        for pw in clouds_w:
            pw = roi(pw)
            if len(pw) < 500:
                continue
            pw = pw[rng.choice(len(pw), min(20000, len(pw)), replace=False)]
            dists, _ = tree.query(pw, distance_upper_bound=0.05)
            meds.append(np.median(dists[np.isfinite(dists)]) * 1000)
        if meds:
            m = float(np.median(meds))
            print(f'D  wrist vs scene depth clouds near the board: {len(meds)} poses, median '
                  f'nearest-neighbour distance {m:.2f} mm (worst pose {max(meds):.2f} mm) '
                  f'-> {verdict(m <= D_MEDIAN_MM)} (<= {D_MEDIAN_MM} mm)')
        if args.ply:
            palette = (np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200],
                                 [245, 130, 48], [145, 30, 180], [70, 240, 240], [240, 50, 230]]))
            clouds = [(roi(scene_cloud), (160, 160, 160))]
            clouds += [(roi(p), palette[i % len(palette)]) for i, p in enumerate(clouds_w)]
            args.ply.parent.mkdir(parents=True, exist_ok=True)
            write_ply(args.ply, clouds)
            print(f'   wrote {args.ply} (scene grey, wrist poses coloured; torso_lift_link)')


if __name__ == '__main__':
    main()
