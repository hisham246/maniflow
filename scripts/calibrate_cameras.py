"""Calibrate the TIAGo Pro wrist camera (hand-eye) and the scene camera from a rosbag.

Outputs, in one YAML file:
  T_ee_wrist     pose of the wrist (D405) colour optical frame in arm_right_7_link
  T_torso_scene  pose of the scene (D435) colour optical frame in torso_lift_link
plus the colour intrinsics used, the board, and per-sample residuals.

Board: the ChArUco board from scripts/make_charuco_board.py (A4: 7x5 squares,
35 mm squares, 26 mm markers, DICT_5X5_100). Measure a printed square with
calipers and pass --square-mm / --marker-mm if it is not exactly 35 / 26 mm.

Recording the calibration bag
-----------------------------
1. Fix the board flat on the table; it must not move during the recording.
   Do not move the mobile base or the torso lift either: T_torso_scene is
   expressed in torso_lift_link and is only valid at this torso height.
2. Record:
     ros2 bag record -o calib_bag /recording/ee_pose \
         /wrist/color/image_rect_raw/compressed /wrist/color/camera_info \
         /scene/color/image_raw/compressed /scene/color/camera_info
3. Move the arm through 15-25 poses where the wrist camera sees the board
   from 0.15-0.4 m, and HOLD each pose still for about 2 s. Tilt and rotate
   the wrist about different axes (>30 deg between poses); avoid poses that
   only translate. In some of the poses, keep the arm out of the scene
   camera's view of the board so that camera sees it too.

The script keeps only frames where the measured EE pose was still, so motion
and camera/robot timestamp offsets do not matter. It needs one frame per still
period: one sample per held pose.

Example:
    python scripts/calibrate_cameras.py calib_bag calib/cameras.yaml --debug-dir calib/debug
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore
from scipy.spatial.transform import Rotation

from tiago_bag_to_zarr import TOPIC_EE, interp_pose, pose_to_vec, stamp_ns

EE_FRAME = 'arm_right_7_link'
ROOT_FRAME = 'torso_lift_link'
CAMERAS = {
    'wrist': dict(image='/wrist/color/image_rect_raw/compressed', info='/wrist/color/camera_info',
                  frame='wrist_color_optical_frame'),
    'scene': dict(image='/scene/color/image_raw/compressed', info='/scene/color/camera_info',
                  frame='scene_color_optical_frame'),
}
HAND_EYE_METHODS = {
    'tsai': cv2.CALIB_HAND_EYE_TSAI, 'park': cv2.CALIB_HAND_EYE_PARK,
    'horaud': cv2.CALIB_HAND_EYE_HORAUD, 'andreff': cv2.CALIB_HAND_EYE_ANDREFF,
    'daniilidis': cv2.CALIB_HAND_EYE_DANIILIDIS,
}


# ---------------------------------------------------------------- transforms

def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.ravel(t)
    return T


def pose7_to_T(p):
    """xyz + quat (x, y, z, w) -> 4x4."""
    return make_T(Rotation.from_quat(p[3:]).as_matrix(), p[:3])


def inv_T(T):
    return make_T(T[:3, :3].T, -T[:3, :3].T @ T[:3, 3])


def mean_T(Ts):
    """Chordal L2 mean of rotations, arithmetic mean of translations."""
    R = Rotation.from_matrix(np.stack([T[:3, :3] for T in Ts])).mean().as_matrix()
    return make_T(R, np.mean([T[:3, 3] for T in Ts], axis=0))


def spread(Ts, ref):
    """Per-sample translation distance (mm) and rotation angle (deg) from ref."""
    d_mm = np.array([np.linalg.norm(T[:3, 3] - ref[:3, 3]) * 1000 for T in Ts])
    d_deg = np.array([np.degrees(Rotation.from_matrix(ref[:3, :3].T @ T[:3, :3]).magnitude())
                      for T in Ts])
    return d_mm, d_deg


def T_to_dict(T, parent, child):
    return dict(parent=parent, child=child,
                xyz=[round(float(v), 6) for v in T[:3, 3]],
                quat_xyzw=[round(float(v), 8) for v in Rotation.from_matrix(T[:3, :3]).as_quat()],
                matrix=[[round(float(v), 8) for v in row] for row in T])


# ---------------------------------------------------------------- board

def make_board(args):
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dict))
    return cv2.aruco.CharucoBoard((args.squares_x, args.squares_y), args.square_mm / 1000.0,
                                  args.marker_mm / 1000.0, dictionary)


def detect_board_pose(bgr, board, K, D, min_corners):
    """T_cam_board, reprojection RMS (px), corner count; None if not usable."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(gray)
    if ids is None or len(ids) < min_corners:
        return None
    obj, img = board.matchImagePoints(corners, ids)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, D, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img.reshape(-1, 2)) ** 2, -1))))
    return make_T(cv2.Rodrigues(rvec)[0], tvec), rms, len(ids), (corners, ids)


# ---------------------------------------------------------------- bag

def read_bag(bag_dir):
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    topics = [TOPIC_EE] + [t for c in CAMERAS.values() for t in (c['image'], c['info'])]
    ee_t, ee = [], []
    images = {name: ([], []) for name in CAMERAS}
    infos = {}
    with Reader(bag_dir) as reader:
        conns = [c for c in reader.connections if c.topic in topics]
        present = {c.topic for c in conns}
        for need in [TOPIC_EE, CAMERAS['wrist']['image'], CAMERAS['wrist']['info']]:
            if need not in present:
                raise SystemExit(f'bag lacks {need}')
        for c, _, raw in reader.messages(connections=conns):
            m = typestore.deserialize_cdr(raw, c.msgtype)
            if c.topic == TOPIC_EE:
                ee_t.append(stamp_ns(m.header))
                ee.append(pose_to_vec(m.pose))
                continue
            for name, cam in CAMERAS.items():
                if c.topic == cam['image']:
                    images[name][0].append(stamp_ns(m.header))
                    images[name][1].append(bytes(m.data))
                elif c.topic == cam['info'] and name not in infos:
                    infos[name] = dict(K=np.asarray(m.k, np.float64).reshape(3, 3),
                                       D=np.asarray(m.d, np.float64), width=int(m.width),
                                       height=int(m.height), model=m.distortion_model,
                                       frame_id=m.header.frame_id)
    ee_t = np.asarray(ee_t, np.int64)
    order = np.argsort(ee_t, kind='stable')
    return ee_t[order], np.asarray(ee, np.float64)[order], images, infos


def still_segments(img_t, ee_t, ee, window_s, max_trans_mm, max_rot_deg, max_gap_s):
    """Group image indices whose surrounding EE motion is below thresholds."""
    half = int(window_s * 1e9 / 2)
    still = np.zeros(len(img_t), bool)
    for i, t in enumerate(img_t):
        lo, hi = np.searchsorted(ee_t, [t - half, t + half])
        if hi - lo < 3 or lo == 0 or hi == len(ee_t):
            continue
        w = ee[lo:hi]
        trans = np.linalg.norm(w[:, :3] - w[:, :3].mean(0), axis=1).max() * 1000
        rots = Rotation.from_quat(w[:, 3:])
        rot = np.degrees((rots.mean().inv() * rots).magnitude()).max()
        still[i] = trans < max_trans_mm and rot < max_rot_deg
    segments, cur = [], []
    for i in np.flatnonzero(still):
        if cur and img_t[i] - img_t[cur[-1]] > max_gap_s * 1e9:
            segments.append(cur)
            cur = []
        cur.append(i)
    if cur:
        segments.append(cur)
    return segments


def best_detection(indices, frames, board, info, min_corners, max_rms):
    """Detection with most corners (then lowest error) among the given frames."""
    best = None
    for i in indices:
        bgr = cv2.imdecode(np.frombuffer(frames[i], np.uint8), cv2.IMREAD_COLOR)
        det = detect_board_pose(bgr, board, info['K'], info['D'], min_corners)
        if det is None or det[1] > max_rms:
            continue
        if best is None or (det[2], -det[1]) > (best[1][2], -best[1][1]):
            best = (i, det, bgr)
    return best


def save_debug(path, bgr, det, info, board):
    T, rms, n, (corners, ids) = det
    out = bgr.copy()
    cv2.aruco.drawDetectedCornersCharuco(out, corners, ids)
    cv2.drawFrameAxes(out, info['K'], info['D'], cv2.Rodrigues(T[:3, :3])[0], T[:3, 3],
                      board.getSquareLength() * 2)
    cv2.putText(out, f'{n} corners, {rms:.2f}px', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 255), 2)
    cv2.imwrite(str(path), out)


# ---------------------------------------------------------------- solving

def solve_hand_eye(T_root_ee, T_cam_board):
    """Try every OpenCV method; keep the one whose board poses agree best."""
    R_g2b = [T[:3, :3] for T in T_root_ee]
    t_g2b = [T[:3, 3] for T in T_root_ee]
    R_t2c = [T[:3, :3] for T in T_cam_board]
    t_t2c = [T[:3, 3] for T in T_cam_board]
    results = {}
    for name, method in HAND_EYE_METHODS.items():
        R, t = cv2.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=method)
        X = make_T(R, t)
        boards = [A @ X @ B for A, B in zip(T_root_ee, T_cam_board)]
        ref = mean_T(boards)
        d_mm, d_deg = spread(boards, ref)
        results[name] = dict(X=X, boards=boards, board_mean=ref, d_mm=d_mm, d_deg=d_deg,
                             score=float(np.sqrt(np.mean(d_mm ** 2))))
    best = min(results, key=lambda k: results[k]['score'])
    return best, results


def rotation_diversity_deg(Ts):
    """Largest rotation angle between any two EE orientations."""
    rots = Rotation.from_matrix(np.stack([T[:3, :3] for T in Ts]))
    return max(np.degrees((rots[i].inv() * rots).magnitude()).max() for i in range(len(rots)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag_dir', type=Path)
    ap.add_argument('out', type=Path, help='output YAML')
    ap.add_argument('--squares-x', type=int, default=7)
    ap.add_argument('--squares-y', type=int, default=5)
    ap.add_argument('--square-mm', type=float, default=35.0, help='measured square size')
    ap.add_argument('--marker-mm', type=float, default=26.0, help='measured marker size')
    ap.add_argument('--dict', default='DICT_5X5_100')
    ap.add_argument('--min-corners', type=int, default=10)
    ap.add_argument('--max-reproj-px', type=float, default=1.0)
    ap.add_argument('--still-window-s', type=float, default=0.6)
    ap.add_argument('--still-trans-mm', type=float, default=1.0)
    ap.add_argument('--still-rot-deg', type=float, default=0.2)
    ap.add_argument('--debug-dir', type=Path, help='write annotated detections here')
    args = ap.parse_args()

    board = make_board(args)
    ee_t, ee, images, infos = read_bag(args.bag_dir)
    print(f'{len(ee_t)} EE poses, ' + ', '.join(f'{k}: {len(v[0])} images' for k, v in images.items()))
    for name, info in infos.items():
        if info['model'] not in ('plumb_bob', 'rational_polynomial', '') and np.any(info['D']):
            print(f'WARNING {name}: distortion model {info["model"]!r} with non-zero coefficients; '
                  'treated as OpenCV plumb_bob')
    if args.debug_dir:
        args.debug_dir.mkdir(parents=True, exist_ok=True)

    # ---- wrist: one detection per still period
    w_t, w_frames = (np.asarray(images['wrist'][0], np.int64), images['wrist'][1])
    order = np.argsort(w_t, kind='stable')
    w_t, w_frames = w_t[order], [w_frames[i] for i in order]
    segments = still_segments(w_t, ee_t, ee, args.still_window_s, args.still_trans_mm,
                              args.still_rot_deg, max_gap_s=0.3)
    print(f'{len(segments)} still periods')
    T_root_ee, T_cam_board, sample_times = [], [], []
    for k, seg in enumerate(segments):
        best = best_detection(seg, w_frames, board, infos['wrist'], args.min_corners,
                              args.max_reproj_px)
        if best is None:
            print(f'  still period {k}: no usable board detection')
            continue
        i, det, bgr = best
        T_root_ee.append(pose7_to_T(interp_pose(ee_t.astype(np.float64), ee,
                                                np.array([float(w_t[i])]))[0]))
        T_cam_board.append(det[0])
        sample_times.append(int(w_t[i]))
        print(f'  still period {k}: {det[2]} corners, {det[1]:.2f} px, '
              f'board at {np.linalg.norm(det[0][:3, 3]):.2f} m')
        if args.debug_dir:
            save_debug(args.debug_dir / f'wrist_{len(T_cam_board) - 1:02d}.jpg', bgr, det,
                       infos['wrist'], board)
    if len(T_root_ee) < 5:
        raise SystemExit(f'only {len(T_root_ee)} usable wrist samples; need at least 5 (aim for 15+)')

    div = rotation_diversity_deg(T_root_ee)
    print(f'\n{len(T_root_ee)} wrist samples; largest rotation between EE poses: {div:.0f} deg')
    if div < 30:
        print('WARNING: little rotation between poses; the hand-eye result is poorly constrained')

    best, results = solve_hand_eye(T_root_ee, T_cam_board)
    print('\nmethod        board-consistency RMS (mm)   max (mm)   max (deg)   T_ee_wrist xyz (m)')
    for name, r in results.items():
        mark = '*' if name == best else ' '
        print(f'{mark} {name:<11} {r["score"]:>10.2f}           {r["d_mm"].max():>8.2f}   '
              f'{r["d_deg"].max():>8.2f}    {np.round(r["X"][:3, 3], 4)}')
    res = results[best]
    T_ee_wrist, T_root_board = res['X'], res['board_mean']
    xs = np.stack([r['X'][:3, 3] for r in results.values()])
    print(f'translation disagreement between methods: '
          f'{np.linalg.norm(xs - xs.mean(0), axis=1).max() * 1000:.1f} mm')

    out = dict(
        board=dict(squares=[args.squares_x, args.squares_y], square_mm=args.square_mm,
                   marker_mm=args.marker_mm, dictionary=args.dict),
        T_ee_wrist=T_to_dict(T_ee_wrist, EE_FRAME, infos['wrist']['frame_id'] or CAMERAS['wrist']['frame']),
        T_root_board=T_to_dict(T_root_board, ROOT_FRAME, 'charuco_board'),
        wrist=dict(method=best, samples=len(T_root_ee), rotation_diversity_deg=round(float(div), 1),
                   board_consistency_mm=[round(float(v), 2) for v in res['d_mm']],
                   board_consistency_deg=[round(float(v), 3) for v in res['d_deg']],
                   intrinsics=dict(K=infos['wrist']['K'].tolist(), D=infos['wrist']['D'].tolist(),
                                   width=infos['wrist']['width'], height=infos['wrist']['height'])),
    )

    # ---- scene: fixed camera, fixed board -> every detection gives T_root_scene
    if images['scene'][0] and 'scene' in infos:
        s_t = np.asarray(images['scene'][0], np.int64)
        lo, hi = min(sample_times) - int(30e9), max(sample_times) + int(30e9)
        idx = [i for i in np.flatnonzero((s_t >= lo) & (s_t <= hi))][::5]  # every 5th frame
        T_scenes, rms_list = [], []
        for i in idx:
            bgr = cv2.imdecode(np.frombuffer(images['scene'][1][i], np.uint8), cv2.IMREAD_COLOR)
            det = detect_board_pose(bgr, board, infos['scene']['K'], infos['scene']['D'],
                                    args.min_corners)
            if det is None or det[1] > args.max_reproj_px:
                continue
            T_scenes.append(T_root_board @ inv_T(det[0]))
            rms_list.append(det[1])
            if args.debug_dir and len(T_scenes) <= 10:
                save_debug(args.debug_dir / f'scene_{len(T_scenes) - 1:02d}.jpg', bgr, det,
                           infos['scene'], board)
        if T_scenes:
            T_root_scene = mean_T(T_scenes)
            d_mm, d_deg = spread(T_scenes, T_root_scene)
            print(f'\nscene: {len(T_scenes)} detections, reprojection {np.mean(rms_list):.2f} px, '
                  f'spread {d_mm.max():.1f} mm / {d_deg.max():.2f} deg, '
                  f'camera at {np.round(T_root_scene[:3, 3], 3)} in {ROOT_FRAME}')
            out['T_torso_scene'] = T_to_dict(T_root_scene, ROOT_FRAME,
                                             infos['scene']['frame_id'] or CAMERAS['scene']['frame'])
            out['scene'] = dict(detections=len(T_scenes), spread_max_mm=round(float(d_mm.max()), 2),
                                spread_max_deg=round(float(d_deg.max()), 3),
                                intrinsics=dict(K=infos['scene']['K'].tolist(), D=infos['scene']['D'].tolist(),
                                                width=infos['scene']['width'], height=infos['scene']['height']),
                                note=f'valid only at the torso height used during calibration')
        else:
            print('\nscene: board never detected; T_torso_scene not computed')

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w') as f:
        yaml.safe_dump(out, f, sort_keys=False, default_flow_style=None)
    print(f'\nwrote {args.out}')
    for key in ('T_ee_wrist', 'T_torso_scene'):
        if key in out:
            d = out[key]
            print(f'  check in RViz: ros2 run tf2_ros static_transform_publisher '
                  f'--x {d["xyz"][0]} --y {d["xyz"][1]} --z {d["xyz"][2]} '
                  f'--qx {d["quat_xyzw"][0]} --qy {d["quat_xyzw"][1]} '
                  f'--qz {d["quat_xyzw"][2]} --qw {d["quat_xyzw"][3]} '
                  f'--frame-id {d["parent"]} --child-frame-id {d["child"]}_calib')


if __name__ == '__main__':
    main()
