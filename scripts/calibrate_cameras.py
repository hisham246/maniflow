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
     ros2 bag record -s sqlite3 -o calib_bag /joint_states /tf /tf_static \
         /wrist/color/image_rect_raw/compressed /wrist/color/camera_info \
         /scene/color/image_raw/compressed /scene/color/camera_info
   The EE pose (arm_right_7_link in torso_lift_link) is taken from
   /recording/ee_pose if the bag has it, otherwise computed from /tf + /tf_static.
3. Move the arm through 15-25 poses where the wrist camera sees the board
   from 0.15-0.4 m, and HOLD each pose still for about 2 s. Tilt and rotate
   the wrist about different axes (>30 deg between poses); avoid poses that
   only translate. In some of the poses, keep the arm out of the scene
   camera's view of the board so that camera sees it too.

The script keeps only frames where the measured EE pose was still, so motion
and camera/robot timestamp offsets do not matter. It needs one frame per still
period: one sample per held pose.

Full procedure (recording, depth scale, validation): calib/README.md.

Example (one or more calibration bags, then the output file):
    python scripts/calibrate_cameras.py calib_bag [calib_bag_2 ...] calib/cameras.yaml \\
        --intrinsics calib/intrinsics.yaml --square-mm 33.63 --marker-mm 24.94 --debug-dir calib/debug
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_types_from_msg, get_typestore
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from tiago_pointcloud import DEPTH_RANGE_M, backproject, decode_compressed_depth
from tiago_bag_to_zarr import TOPIC_EE, interp_pose, pose_to_vec, stamp_ns

EE_FRAME = 'arm_right_7_link'
TOPIC_DYN = '/dynamic_joint_states'
ARM_JOINTS = range(1, 8)  # arm_right_{i}_link is driven by arm_right_{i}_actuator
ROOT_FRAME = 'torso_lift_link'
CAMERAS = {
    'wrist': dict(image='/wrist/color/image_rect_raw/compressed', info='/wrist/color/camera_info',
                  frame='wrist_color_optical_frame'),
    'scene': dict(image='/scene/color/image_raw/compressed', info='/scene/color/camera_info',
                  frame='scene_color_optical_frame'),
}
DEPTH_TOPICS = {'wrist': '/wrist/aligned_depth_to_color/image_raw/compressedDepth',
                'scene': '/scene/aligned_depth_to_color/image_raw/compressedDepth'}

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

def joint_axis(E, q, name):
    """Unit joint axis in the child frame, signed so that rotation = +axis * q."""
    i0, i1 = int(np.argmin(q)), int(np.argmax(q))
    dq = q[i1] - q[i0]
    if abs(dq) < np.radians(5):
        return None
    rv = Rotation.from_matrix(E[i0, :3, :3].T @ E[i1, :3, :3]).as_rotvec()
    axis = rv / dq
    if abs(np.linalg.norm(axis) - 1) > 0.05:
        raise SystemExit(f'{name}: TF rotation does not match the joint position ({np.linalg.norm(axis):.2f})')
    return axis / np.linalg.norm(axis)


def ee_from_tf(edges, root, ee_frame, rate_hz=100.0, deflection=None):
    """EE pose (xyz + quat xyzw) in root, sampled at rate_hz from /tf + /tf_static.

    edges: child -> (parent, times_ns or None for static, xyz (N, 3), quat (N, 4)).
    deflection: optional child -> (times_ns, motor position, link-side minus motor position);
      each such joint transform is corrected by a rotation about its axis, so the chain
      follows the link-side (absolute) encoders instead of the motor positions TF uses.
    """
    chain, frame = [], ee_frame
    while frame != root:
        if frame not in edges:
            raise SystemExit(f'TF: no path from {root} to {ee_frame} (stuck at {frame})')
        chain.append(frame)
        frame = edges[frame][0]
    chain.reverse()  # root -> ... -> ee
    dynamic = [edges[f][1] for f in chain if edges[f][1] is not None]
    if not dynamic:
        raise SystemExit(f'TF: {root} -> {ee_frame} is static; the arm never moved?')
    t0, t1 = max(t[0] for t in dynamic), min(t[-1] for t in dynamic)
    grid = np.arange(t0, t1, int(1e9 / rate_hz), dtype=np.int64)
    T = np.tile(np.eye(4), (len(grid), 1, 1))
    for f in chain:
        _, t, xyz, quat = edges[f]
        if t is None:
            E = np.broadcast_to(make_T(Rotation.from_quat(quat[0]).as_matrix(), xyz[0]), T.shape)
        else:
            p = interp_pose(t.astype(np.float64), np.hstack([xyz, quat]), grid.astype(np.float64))
            E = np.zeros_like(T)
            E[:, :3, :3] = Rotation.from_quat(p[:, 3:]).as_matrix()
            E[:, :3, 3] = p[:, :3]
            E[:, 3, 3] = 1
        if deflection and f in deflection:
            td, qm, dq = deflection[f]
            qm_g = np.interp(grid, td, qm)
            axis = joint_axis(E, qm_g, f)
            if axis is None:
                print(f'  {f}: joint barely moved; constant deflection left to the hand-eye fit')
            else:
                E = E @ np.stack([make_T(R, np.zeros(3)) for R in
                                  Rotation.from_rotvec(np.outer(np.interp(grid, td, dq), axis)).as_matrix()])
        T = T @ E
    pose = np.hstack([T[:, :3, 3], Rotation.from_matrix(T[:, :3, :3]).as_quat()])
    src = 'TF + link-side encoders' if deflection else 'TF'
    print(f'EE pose from {src}: {" -> ".join([root] + chain)} ({len(grid)} samples at {rate_hz:g} Hz)')
    return grid, pose


def add_control_msgs(typestore):
    """control_msgs/DynamicJointState is not in the built-in store and bags may lack its definition."""
    types = get_types_from_msg('string[] interface_names\nfloat64[] values\n', 'control_msgs/msg/InterfaceValue')
    types.update(get_types_from_msg('std_msgs/Header header\nstring[] joint_names\n'
                                    'control_msgs/InterfaceValue[] interface_values\n',
                                    'control_msgs/msg/DynamicJointState'))
    typestore.register(types)


def read_bag(bag_dir, joints='tf', need_cameras=True):
    """joints: 'tf' (EE pose from /recording/ee_pose or /tf) or 'absolute' (from /tf corrected
    with the link-side encoders in /dynamic_joint_states)."""
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    add_control_msgs(typestore)
    topics = ([TOPIC_EE, '/tf', '/tf_static', TOPIC_DYN]
              + [t for c in CAMERAS.values() for t in (c['image'], c['info'])])
    dyn = {j: ([], [], []) for j in ARM_JOINTS}  # joint -> (t, motor position, absolute position)
    ee_t, ee = [], []
    tf = {}  # child -> (parent, static, [t], [xyz], [quat])
    images = {name: ([], []) for name in CAMERAS}
    infos = {}
    with Reader(bag_dir) as reader:
        conns = [c for c in reader.connections if c.topic in topics]
        present = {c.topic for c in conns}
        for need in [CAMERAS['wrist']['image'], CAMERAS['wrist']['info']] if need_cameras else []:
            if need not in present:
                raise SystemExit(f'bag lacks {need}')
        use_tf = TOPIC_EE not in present or joints == 'absolute'
        if use_tf and '/tf' not in present:
            raise SystemExit(f'bag has neither {TOPIC_EE} nor /tf: no EE pose to calibrate against')
        if joints == 'absolute' and TOPIC_DYN not in present:
            raise SystemExit(f'--joints absolute needs {TOPIC_DYN} in the bag')
        if not use_tf:
            conns = [c for c in conns if c.topic not in ('/tf', '/tf_static')]
        if joints != 'absolute':
            conns = [c for c in conns if c.topic != TOPIC_DYN]
        for c, _, raw in reader.messages(connections=conns):
            m = typestore.deserialize_cdr(raw, c.msgtype)
            if c.topic == TOPIC_EE:
                ee_t.append(stamp_ns(m.header))
                ee.append(pose_to_vec(m.pose))
                continue
            if c.topic == TOPIC_DYN:
                names = list(m.joint_names)
                for j in ARM_JOINTS:
                    name = f'arm_right_{j}_actuator'
                    if name in names:
                        iv = m.interface_values[names.index(name)]
                        d = dict(zip(iv.interface_names, iv.values))
                        if np.isfinite(d.get('absolute_position', np.nan)):
                            dyn[j][0].append(stamp_ns(m.header))
                            dyn[j][1].append(d['position'])
                            dyn[j][2].append(d['absolute_position'])
                continue
            if c.topic in ('/tf', '/tf_static'):
                for tr in m.transforms:
                    child = tr.child_frame_id.lstrip('/')
                    e = tf.setdefault(child, (tr.header.frame_id.lstrip('/'), c.topic == '/tf_static',
                                              [], [], []))
                    q, v = tr.transform.rotation, tr.transform.translation
                    e[2].append(stamp_ns(tr.header))
                    e[3].append([v.x, v.y, v.z])
                    e[4].append([q.x, q.y, q.z, q.w])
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
    if use_tf:
        edges = {}
        for child, (parent, static, t, xyz, quat) in tf.items():
            t, xyz, quat = np.asarray(t, np.int64), np.asarray(xyz), np.asarray(quat)
            if static:
                edges[child] = (parent, None, xyz[-1:], quat[-1:])
            else:
                t, idx = np.unique(t, return_index=True)  # sorted, duplicate stamps dropped
                edges[child] = (parent, t, xyz[idx], quat[idx])
        deflection = None
        if joints == 'absolute':
            deflection = {}
            for j, (t, qm, qa) in dyn.items():
                if not t:
                    raise SystemExit(f'{TOPIC_DYN}: no absolute_position for arm_right_{j}_actuator')
                t, idx = np.unique(np.asarray(t, np.int64), return_index=True)
                qm, qa = np.asarray(qm)[idx], np.asarray(qa)[idx]
                deflection[f'arm_right_{j}_link'] = (t, qm, qa - qm)
                print(f'  joint {j}: link-side minus motor position {np.degrees((qa - qm).min()):+.2f} '
                      f'to {np.degrees((qa - qm).max()):+.2f} deg')
        return (*ee_from_tf(edges, ROOT_FRAME, EE_FRAME, deflection=deflection), images, infos)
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


# ---------------------------------------------------------------- depth

def read_depth(bag_dir):
    ts = get_typestore(Stores.ROS2_HUMBLE)
    out = {name: ([], []) for name in DEPTH_TOPICS}
    with Reader(bag_dir) as reader:
        conns = [c for c in reader.connections if c.topic in DEPTH_TOPICS.values()]
        # an empty connection list would make rosbags read every message in the bag
        for c, _, raw in reader.messages(connections=conns) if conns else []:
            m = ts.deserialize_cdr(raw, c.msgtype)
            name = next(k for k, v in DEPTH_TOPICS.items() if v == c.topic)
            out[name][0].append(stamp_ns(m.header))
            out[name][1].append(bytes(m.data))
    for name, (t, d) in out.items():
        order = np.argsort(t, kind='stable')
        out[name] = (np.asarray(t, np.int64)[order], [d[i] for i in order])
    return out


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



# ---------------------------------------------------------------- solving

def depth_ratios(name, frames, depth, info, max_dt_ms=50.0):
    """Measured board depth / depth predicted by the colour board pose, per usable frame.

    frames: (image stamp ns, T_cam_board, image points (N, 2)) of board detections.
    Returns a list of (ratio, distance m) within the camera's depth range.
    """
    dt, dd = depth.get(name, ([], []))
    out = []
    if len(dt) == 0:
        return out
    lo, hi = DEPTH_RANGE_M[name]
    for t, T_cb, img in frames:
        i = int(np.clip(np.searchsorted(dt, t), 1, len(dt) - 1))
        i = i - 1 if t - dt[i - 1] <= dt[i] - t else i
        if abs(dt[i] - t) > max_dt_ms * 1e6:
            continue
        r = depth_vs_board(decode_compressed_depth(dd[i]).astype(np.float64) / 1000.0,
                           info['K'], info['D'], T_cb, img)
        if r is not None and lo <= r['dist_m'] <= hi:
            out.append((1 + r['scale_pct'] / 100, r['dist_m']))
    return out


def depth_scale_from_ratios(name, ratios, has_depth=True, min_frames=5, max_change=0.05):
    """(factor, report) from pooled depth ratios; factor is None if not reliable.
    The factor multiplies the camera's depth (metres) so it agrees with the colour geometry."""
    if not has_depth:
        return None, 'no aligned depth in the bag(s)'
    lo, hi = DEPTH_RANGE_M[name]
    if len(ratios) < min_frames:
        return None, f'only {len(ratios)} usable frames within {lo}-{hi} m (need {min_frames})'
    r = np.array([x[0] for x in ratios])
    ratio = float(np.median(r))
    spread_pct = float(np.percentile(r, 75) - np.percentile(r, 25)) * 100
    report = (f'{len(r)} frames at {np.median([x[1] for x in ratios]):.2f} m: depth reads '
              f'{100 * (ratio - 1):+.2f}% vs colour (interquartile range {spread_pct:.2f}%)')
    if abs(1 / ratio - 1) > max_change:
        return None, report + f'; correction above {100 * max_change:.0f}% looks wrong (depth units? intrinsics?)'
    return 1 / ratio, report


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


def fit_intrinsics(segments, frames, board, info, min_corners, per_segment=3):
    """Calibrate K, D from board views taken during the still periods."""
    detector = cv2.aruco.CharucoDetector(board)
    objs, imgs = [], []
    for seg in segments:
        for i in seg[::max(1, len(seg) // per_segment)][:per_segment]:
            gray = cv2.imdecode(np.frombuffer(frames[i], np.uint8), cv2.IMREAD_GRAYSCALE)
            corners, ids, _, _ = detector.detectBoard(gray)
            if ids is None or len(ids) < max(min_corners, 12):
                continue
            o, p = board.matchImagePoints(corners, ids)
            objs.append(o)
            imgs.append(p)
    if len(objs) < 15:
        return None
    size = (info['width'], info['height'])
    rms, K, D, _, _, std_int, _, _ = cv2.calibrateCameraExtended(
        objs, imgs, size, info['K'].copy(), info['D'][:5].copy() if len(info['D']) >= 5 else np.zeros(5),
        flags=cv2.CALIB_USE_INTRINSIC_GUESS)
    return dict(K=K, D=D.ravel(), rms=float(rms), views=len(objs), std=std_int.ravel()[:4])


def _pack(T):
    return np.concatenate([Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]])


def _unpack(x):
    return make_T(Rotation.from_rotvec(x[:3]).as_matrix(), x[3:6])


def refine_reprojection(T_root_ee, points, bag_idx, X0, Zs0, K, D):
    """Refine T_ee_cam (X) and one T_root_board per bag (Zs) by minimising board-corner reprojection.

    points: per sample (object points (N, 3), image points (N, 2)); bag_idx: per sample bag index.
    """
    def residuals(x):
        X = _unpack(x[:6])
        Zs = [_unpack(x[6 + 6 * b:12 + 6 * b]) for b in range(len(Zs0))]
        out = []
        for A, (obj, img), b in zip(T_root_ee, points, bag_idx):
            T = inv_T(A @ X) @ Zs[b]
            proj, _ = cv2.projectPoints(obj, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], K, D)
            out.append((proj.reshape(-1, 2) - img).ravel())
        return np.concatenate(out)

    sol = least_squares(residuals, np.concatenate([_pack(X0)] + [_pack(Z) for Z in Zs0]),
                        loss='soft_l1', f_scale=1.0, x_scale='jac')
    r = residuals(sol.x).reshape(-1, 2)
    return (_unpack(sol.x[:6]), [_unpack(sol.x[6 + 6 * b:12 + 6 * b]) for b in range(len(Zs0))],
            float(np.sqrt(np.mean(np.sum(r ** 2, 1)))))


def refine_3d(T_root_ee, T_cam_board, bag_idx, X0, board_corners, n_bags):
    """Refine T_ee_cam so the board corners, placed through the arm, agree within each bag
    (the board is fixed per bag; its pose is the per-bag mean). Robust (soft L1, 5 mm scale)."""
    def residuals(x):
        X = _unpack(x)
        out = []
        for b in range(n_bags):
            boards = [A @ X @ B for A, B, i in zip(T_root_ee, T_cam_board, bag_idx) if i == b]
            if not boards:
                continue
            ref = mean_T(boards)
            ref_pts = board_corners @ ref[:3, :3].T + ref[:3, 3]
            out += [((board_corners @ T[:3, :3].T + T[:3, 3]) - ref_pts).ravel() for T in boards]
        return np.concatenate(out)

    return _unpack(least_squares(residuals, _pack(X0), loss='soft_l1', f_scale=0.005).x)


def board_consistency(T_root_ee, T_cam_board, bag_idx, X, Zs=None):
    """Per-sample board position/angle error vs the bag's board pose (given, or the per-bag mean)."""
    boards = [A @ X @ B for A, B in zip(T_root_ee, T_cam_board)]
    n_bags = max(bag_idx) + 1
    if Zs is None:
        Zs = [mean_T([T for T, i in zip(boards, bag_idx) if i == b]) for b in range(n_bags)]
    mm, deg = np.zeros(len(boards)), np.zeros(len(boards))
    for k, (T, b) in enumerate(zip(boards, bag_idx)):
        m, d = spread([T], Zs[b])
        mm[k], deg[k] = m[0], d[0]
    return mm, deg, Zs


def load_intrinsics(path):
    """Per-camera colour intrinsics from a YAML file (see calib/intrinsics.yaml)."""
    raw = yaml.safe_load(open(path))
    out = {}
    for name, v in raw.items():
        if name not in CAMERAS:
            continue
        D = np.zeros(5) if v.get('D') is None else np.asarray(v['D'], np.float64)
        out[name] = dict(K=np.array([[v['fx'], 0, v['cx']], [0, v['fy'], v['cy']], [0, 0, 1.0]]), D=D,
                         width=int(v['width']), height=int(v['height']))
    return out


def rotation_diversity_deg(Ts):
    """Largest rotation angle between any two EE orientations."""
    rots = Rotation.from_matrix(np.stack([T[:3, :3] for T in Ts]))
    return max(np.degrees((rots[i].inv() * rots).magnitude()).max() for i in range(len(rots)))


def apply_intrinsics(infos, from_file, path, bag):
    """Override camera_info intrinsics with the file's; returns {camera: source}."""
    source = {name: 'camera_info' for name in infos}
    for name, v in from_file.items():
        if name not in infos:
            continue
        size = (infos[name]['width'], infos[name]['height'])
        if size != (v['width'], v['height']):
            raise SystemExit(f'{path}: {name} intrinsics are for {v["width"]}x{v["height"]} but the '
                             f'{name} images in {bag} are {size[0]}x{size[1]}; update the file for this profile')
        K0, K1 = infos[name]['K'], v['K']
        print(f'  {name} intrinsics from {path}: fx {K1[0, 0]:.1f} fy {K1[1, 1]:.1f} cx {K1[0, 2]:.1f} '
              f'cy {K1[1, 2]:.1f} (camera_info: fx {K0[0, 0]:.1f} fy {K0[1, 1]:.1f} cx {K0[0, 2]:.1f} '
              f'cy {K0[1, 2]:.1f})')
        if abs(K1[0, 0] / K0[0, 0] - 1) > 0.02:
            print(f'     note: the bag\'s {name} camera_info focal length differs by '
                  f'{100 * (K0[0, 0] / K1[0, 0] - 1):+.1f}%')
        infos[name] = dict(infos[name], K=K1, D=v['D'])
        source[name] = f'file {path}'
    return source


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bags', type=Path, nargs='+', metavar='BAG',
                    help='calibration bag(s); several bags are combined (same camera setup, the board may '
                         'be in a different place in each)')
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
    ap.add_argument('--use-camera-info-intrinsics', action='store_true',
                    help='use the wrist camera_info K/D as published instead of fitting them '
                         'from the board views (only without --intrinsics)')
    ap.add_argument('--no-depth-scale', action='store_true',
                    help='do not estimate depth_scale from the aligned depth in the bag(s)')
    ap.add_argument('--joints', choices=['tf', 'absolute'], default='tf',
                    help="arm pose from /tf (motor-side joint positions) or corrected with the "
                         "link-side encoders in /dynamic_joint_states ('absolute'; TIAGo Pro SEA arm)")
    ap.add_argument('--intrinsics', type=Path, metavar='YAML',
                    help='colour intrinsics per camera (calib/intrinsics.yaml, factory values from '
                         '`rs-enumerate-devices -c`); used instead of camera_info for the cameras it lists')
    args = ap.parse_args()

    board = make_board(args)
    if args.debug_dir:
        args.debug_dir.mkdir(parents=True, exist_ok=True)
    from_file = load_intrinsics(args.intrinsics) if args.intrinsics else {}
    multi = len(args.bags) > 1

    # ---- pass 1, one bag at a time: wrist detections at held poses, scene detections, depth ratios
    T_root_ee, T_cam_board, points, bag_idx = [], [], [], []
    scene_dets = []                       # (bag index, T_scene_board, reprojection px)
    ratios = {'wrist': [], 'scene': []}
    has_depth = {'wrist': False, 'scene': False}
    infos0, intr_source, wrist_info_published, intr_fit = None, None, None, None
    for b, bag in enumerate(args.bags):
        print(f'\n== bag {b}: {bag}')
        ee_t, ee, images, infos = read_bag(bag, args.joints)
        print(f'{len(ee_t)} EE poses, ' + ', '.join(f'{k}: {len(v[0])} images' for k, v in images.items()))
        for name, info in infos.items():
            if info['model'] not in ('plumb_bob', 'rational_polynomial', '') and np.any(info['D']):
                print(f'WARNING {name}: distortion model {info["model"]!r} with non-zero coefficients; '
                      'treated as OpenCV plumb_bob')
        published = dict(infos['wrist'])
        source = apply_intrinsics(infos, from_file, args.intrinsics, bag)

        w_t, w_frames = (np.asarray(images['wrist'][0], np.int64), images['wrist'][1])
        order = np.argsort(w_t, kind='stable')
        w_t, w_frames = w_t[order], [w_frames[i] for i in order]
        segments = still_segments(w_t, ee_t, ee, args.still_window_s, args.still_trans_mm,
                                  args.still_rot_deg, max_gap_s=0.3)
        print(f'{len(segments)} still periods')

        if 'wrist' not in from_file and not args.use_camera_info_intrinsics:
            if intr_fit is None:  # fitted once, on the first bag, and reused for the others
                intr_fit = fit_intrinsics(segments, w_frames, board, infos['wrist'], args.min_corners) or {}
                if not intr_fit:
                    print('WARNING: too few board views to fit wrist intrinsics; using camera_info')
                else:
                    K0, K1 = infos['wrist']['K'], intr_fit['K']
                    print(f"wrist intrinsics fitted from {intr_fit['views']} views ({intr_fit['rms']:.3f} px): "
                          f"fx {K1[0, 0]:.1f} fy {K1[1, 1]:.1f} cx {K1[0, 2]:.1f} cy {K1[1, 2]:.1f}  "
                          f"(camera_info: fx {K0[0, 0]:.1f} fy {K0[1, 1]:.1f} cx {K0[0, 2]:.1f} cy {K0[1, 2]:.1f})")
            if intr_fit:
                infos['wrist'] = dict(infos['wrist'], K=intr_fit['K'], D=intr_fit['D'])
                source['wrist'] = 'fitted from board views' + (' of the first bag' if multi else '')
        if infos0 is None:
            infos0, intr_source, wrist_info_published = infos, source, published

        tag = f'b{b}_' if multi else ''
        times = []
        for k, seg in enumerate(segments):
            best = best_detection(seg, w_frames, board, infos['wrist'], args.min_corners, args.max_reproj_px)
            if best is None:
                print(f'  still period {k}: no usable board detection')
                continue
            i, det, bgr = best
            T_root_ee.append(pose7_to_T(interp_pose(ee_t.astype(np.float64), ee, np.array([float(w_t[i])]))[0]))
            T_cam_board.append(det[0])
            obj, img = board.matchImagePoints(*det[3])
            points.append((obj.reshape(-1, 3), img.reshape(-1, 2)))
            bag_idx.append(b)
            times.append(int(w_t[i]))
            print(f'  still period {k}: {det[2]} corners, {det[1]:.2f} px, board at {np.linalg.norm(det[0][:3, 3]):.2f} m')
            if args.debug_dir:
                save_debug(args.debug_dir / f'{tag}wrist_{len(times) - 1:02d}.jpg', bgr, det, infos['wrist'], board)
        n_bag = len(times)
        print(f'{n_bag} usable wrist poses in this bag')

        scene_frames = []
        if images['scene'][0] and 'scene' in infos and times:
            s_t = np.asarray(images['scene'][0], np.int64)
            lo, hi = min(times) - int(30e9), max(times) + int(30e9)
            for i in np.flatnonzero((s_t >= lo) & (s_t <= hi))[::5]:  # every 5th frame
                bgr = cv2.imdecode(np.frombuffer(images['scene'][1][i], np.uint8), cv2.IMREAD_COLOR)
                det = detect_board_pose(bgr, board, infos['scene']['K'], infos['scene']['D'], args.min_corners)
                if det is None or det[1] > args.max_reproj_px:
                    continue
                scene_dets.append((b, det[0], det[1]))
                scene_frames.append((int(s_t[i]), det[0], board.matchImagePoints(*det[3])[1].reshape(-1, 2)))
                if args.debug_dir and len(scene_frames) <= 10:
                    save_debug(args.debug_dir / f'{tag}scene_{len(scene_frames) - 1:02d}.jpg', bgr, det,
                               infos['scene'], board)
            print(f'scene camera: board detected in {len(scene_frames)} frames')

        if not args.no_depth_scale:
            depth = read_depth(bag)
            wrist_frames = [(t, B, p[1]) for t, B, p in zip(times, T_cam_board[-n_bag:], points[-n_bag:])] if n_bag else []
            for name, frames in (('wrist', wrist_frames), ('scene', scene_frames)):
                has_depth[name] |= len(depth[name][0]) > 0
                ratios[name] += depth_ratios(name, frames, depth, infos[name])
        del images  # free this bag's images before reading the next one

    infos = infos0
    n_bags = len(args.bags)
    if len(T_root_ee) < 5:
        raise SystemExit(f'only {len(T_root_ee)} usable wrist samples; need at least 5 (aim for 15+)')
    div = rotation_diversity_deg(T_root_ee)
    counts = [bag_idx.count(b) for b in range(n_bags)]
    print(f'\n{len(T_root_ee)} wrist samples' + (f' ({" + ".join(map(str, counts))} from {n_bags} bags)' if multi else '')
          + f'; largest rotation between EE poses: {div:.0f} deg')
    if div < 30:
        print('WARNING: little rotation between poses; the hand-eye result is poorly constrained')

    # ---- wrist hand-eye: OpenCV per bag (each needs one fixed board), then joint refinements
    starts = {}
    for b in range(n_bags):
        sel = [k for k, i in enumerate(bag_idx) if i == b]
        if len(sel) < 5:
            print(f'bag {b}: only {len(sel)} poses, used in the joint fit but not on its own')
            continue
        best, results = solve_hand_eye([T_root_ee[k] for k in sel], [T_cam_board[k] for k in sel])
        print(f'\n{"bag " + str(b) + ": " if multi else ""}method        board-consistency RMS (mm)   max (mm)   max (deg)   T_ee_wrist xyz (m)')
        for name, r in results.items():
            print(f'{"*" if name == best else " "} {name:<11} {r["score"]:>10.2f}           {r["d_mm"].max():>8.2f}   '
                  f'{r["d_deg"].max():>8.2f}    {np.round(r["X"][:3, 3], 4)}')
        xs = np.stack([r['X'][:3, 3] for r in results.values()])
        print(f'translation disagreement between methods: {np.linalg.norm(xs - xs.mean(0), axis=1).max() * 1000:.1f} mm')
        starts[f'hand-eye ({best}{", bag " + str(b) if multi else ""})'] = results[best]['X']
    if not starts:
        raise SystemExit('no bag has 5 or more usable poses')

    def rms(X, Zs=None):
        mm, deg, Zs = board_consistency(T_root_ee, T_cam_board, bag_idx, X, Zs)
        return float(np.sqrt(np.mean(mm ** 2))), mm, deg, Zs

    init_label = min(starts, key=lambda k: rms(starts[k])[0])
    X0 = starts[init_label]
    Zs0 = rms(X0)[3]
    candidates = {k: (X, None) for k, X in starts.items()}
    corners = np.asarray(board.getChessboardCorners(), np.float64)
    candidates['refined on 3D board agreement'] = (refine_3d(T_root_ee, T_cam_board, bag_idx, X0, corners, n_bags), None)
    X_px, Zs_px, reproj = refine_reprojection(T_root_ee, points, bag_idx, X0, Zs0, infos['wrist']['K'], infos['wrist']['D'])
    candidates['refined on board-corner reprojection'] = (X_px, Zs_px)
    # Pixel refinement can trade 3D agreement for pixels when the arm's own pose error dominates,
    # so keep whichever candidate agrees best in 3D (what point clouds need).
    print()
    scored = {}
    for label, (X, Zs) in candidates.items():
        scored[label] = rms(X, Zs)
        r, mm, deg, _ = scored[label]
        print(f'{label}: board consistency RMS {r:.2f} mm, max {mm.max():.2f} mm / {deg.max():.2f} deg; '
              f'T_ee_wrist xyz {np.round(X[:3, 3], 4)}')
    chosen = min(scored, key=lambda k: scored[k][0])
    T_ee_wrist = candidates[chosen][0]
    _, d_mm, d_deg, Zs = scored[chosen]
    print(f'-> using {chosen}')
    if multi:
        for b in range(n_bags):
            sel = np.array(bag_idx) == b
            if sel.any():
                print(f'   bag {b}: {sel.sum()} poses, RMS {np.sqrt(np.mean(d_mm[sel] ** 2)):.2f} mm')

    out = dict(
        joints=args.joints,
        bags=[str(p.resolve()) for p in args.bags],
        board=dict(squares=[args.squares_x, args.squares_y], square_mm=args.square_mm,
                   marker_mm=args.marker_mm, dictionary=args.dict),
        T_ee_wrist=T_to_dict(T_ee_wrist, EE_FRAME, infos['wrist']['frame_id'] or CAMERAS['wrist']['frame']),
        T_root_board=T_to_dict(Zs[0], ROOT_FRAME, 'charuco_board'),
        wrist=dict(result=chosen, refined_reprojection_px=round(reproj, 3), samples=len(T_root_ee),
                   samples_per_bag=counts, rotation_diversity_deg=round(float(div), 1),
                   board_consistency_rms_mm=round(float(np.sqrt(np.mean(d_mm ** 2))), 2),
                   board_consistency_mm=[round(float(v), 2) for v in d_mm],
                   board_consistency_deg=[round(float(v), 3) for v in d_deg],
                   intrinsics=dict(source=intr_source['wrist'],
                                   K=np.asarray(infos['wrist']['K']).tolist(),
                                   D=np.asarray(infos['wrist']['D']).tolist(),
                                   width=infos['wrist']['width'], height=infos['wrist']['height']),
                   camera_info_intrinsics=dict(K=wrist_info_published['K'].tolist(),
                                               D=wrist_info_published['D'].tolist())),
    )
    if multi:
        out['T_root_boards'] = [T_to_dict(Z, ROOT_FRAME, f'charuco_board_bag{b}') for b, Z in enumerate(Zs)]

    # ---- scene: fixed camera; each detection gives T_root_scene through its bag's board pose
    if scene_dets:
        T_scenes = [Zs[b] @ inv_T(T_sb) for b, T_sb, _ in scene_dets]
        T_root_scene = mean_T(T_scenes)
        d_mm, d_deg = spread(T_scenes, T_root_scene)
        print(f'\nscene: {len(T_scenes)} detections, reprojection {np.mean([d[2] for d in scene_dets]):.2f} px, '
              f'spread {d_mm.max():.1f} mm / {d_deg.max():.2f} deg, '
              f'camera at {np.round(T_root_scene[:3, 3], 3)} in {ROOT_FRAME}')
        if multi:
            per_bag = {b: mean_T([T for T, d in zip(T_scenes, scene_dets) if d[0] == b])
                       for b in sorted({d[0] for d in scene_dets})}
            for b, T in per_bag.items():
                mm, deg = spread([T], T_root_scene)
                print(f'   bag {b}: camera {mm[0]:.1f} mm / {deg[0]:.2f} deg from the combined estimate')
                if mm[0] > 10 or deg[0] > 1:
                    print('   WARNING: the bags disagree on the scene camera pose; did the D435, torso or base '
                          'move between recordings?')
        out['T_torso_scene'] = T_to_dict(T_root_scene, ROOT_FRAME, infos['scene']['frame_id'] or CAMERAS['scene']['frame'])
        out['scene'] = dict(detections=len(T_scenes), spread_max_mm=round(float(d_mm.max()), 2),
                            spread_max_deg=round(float(d_deg.max()), 3),
                            intrinsics=dict(source=intr_source['scene'], K=np.asarray(infos['scene']['K']).tolist(),
                                            D=np.asarray(infos['scene']['D']).tolist(),
                                            width=infos['scene']['width'], height=infos['scene']['height']),
                            note='valid only at the torso height used during calibration')
    else:
        print('\nscene: board never detected; T_torso_scene not computed')

    # ---- depth scale: each camera's depth vs the board pose from its colour image (pooled over bags)
    if not args.no_depth_scale:
        scales, reports = {}, {}
        print('\ndepth scale:')
        for name in ('wrist', 'scene'):
            factor, reports[name] = depth_scale_from_ratios(name, ratios[name], has_depth[name])
            print(f'  {name}: {reports[name]}' + (f' -> depth_scale {factor:.4f}' if factor else ' -> not set (1.0)'))
            if factor:
                scales[name] = round(factor, 4)
        if scales:
            out['depth_scale'] = dict(wrist=scales.get('wrist', 1.0), scene=scales.get('scene', 1.0),
                                      source='board depth vs colour pose in ' + ', '.join(map(str, args.bags)),
                                      details=reports)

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
