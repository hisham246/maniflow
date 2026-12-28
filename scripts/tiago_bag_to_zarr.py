"""Convert a TIAGo Pro ROS 2 teleop recording (rosbag2, sqlite3) into a ManiFlow zarr.

The bag holds one continuous session; episodes are delimited by
/recording/episode_event (mirrored in episodes.jsonl next to the bag).
Every episode is resampled onto a uniform time grid at --fps and written as

    <out>.zarr/
      data/
        head_camera   uint8   (N, 3, H, W)  scene camera, RGB, NCHW
        wrist_camera  uint8   (N, 3, H, W)  wrist camera, RGB, NCHW
        state         float32 (N, 9)        measured EE pose: xyz + rot6d
        action        float32 (N, 9)        commanded (desired) EE pose: xyz + rot6d
        ee_pose       float32 (N, 7)        measured EE pose: xyz + quat (x, y, z, w)
        desired_pose  float32 (N, 7)        desired EE pose:  xyz + quat (x, y, z, w)
        joint_pos     float32 (N, 7)        right arm joint positions
        timestamp     float64 (N,)          seconds since the episode start
        point_cloud   float32 (N, P, 6)     only with --point-cloud: fused wrist + scene cloud in
                                            torso_lift_link, xyz (m) + rgb [0, 1] (scripts/tiago_pointcloud.py)
      meta/
        episode_ends  int64   (E,)

The key names head_camera / state / action match what RoboTwinImageDataset
reads, so that dataset class can load this zarr directly.

Poses are in the frame the recorder used (session_meta.json: root_link,
normally torso_lift_link). rot6d is the first two rows of the rotation
matrix, the pytorch3d `matrix_to_rotation_6d` convention.

Requires: rosbags, zarr (v2 format), numcodecs, opencv-python, numpy (+ pyyaml for point clouds).

Point clouds need the aligned depth topics in the bag and a camera calibration
(scripts/calibrate_cameras.py). Check the crop box on one episode with --preview-ply first.

Example:
    python scripts/tiago_bag_to_zarr.py data/tiago_pro data/tiago_pro.zarr --fps 10
    python scripts/tiago_bag_to_zarr.py data/tiago_pro data/tiago_pro_pc.zarr --fps 10 \\
        --point-cloud calib/cameras.yaml --crop 0.45 -0.45 -0.35 1.25 0.55 0.2 --preview-ply calib/preview
"""

import argparse
import json
import shutil
from bisect import bisect_right
from pathlib import Path

import cv2
import numpy as np
import zarr
from numcodecs import Blosc
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

TOPIC_EVENT = '/recording/episode_event'
TOPIC_JOINTS = '/joint_states'
TOPIC_EE = '/recording/ee_pose'
TOPIC_DESIRED = '/cartesian_impedance_controller_right/desired_pose'
TOPIC_SCENE = '/scene/color/image_raw/compressed'
TOPIC_WRIST = '/wrist/color/image_rect_raw/compressed'
TOPIC_SCENE_DEPTH = '/scene/aligned_depth_to_color/image_raw/compressedDepth'
TOPIC_WRIST_DEPTH = '/wrist/aligned_depth_to_color/image_raw/compressedDepth'
BYTES_TOPICS = (TOPIC_SCENE, TOPIC_WRIST, TOPIC_SCENE_DEPTH, TOPIC_WRIST_DEPTH)

RIGHT_ARM_JOINTS = [f'arm_right_{i}_joint' for i in range(1, 8)]


def stamp_ns(header):
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


def pose_to_vec(p):
    return [p.position.x, p.position.y, p.position.z,
            p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]


def quat_to_rot6d(q):
    """(..., 4) quaternion xyzw -> (..., 6) first two rows of the rotation matrix."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    row0 = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1)
    row1 = np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1)
    return np.concatenate([row0, row1], -1)


def make_quats_continuous(q):
    """Flip signs so consecutive quaternions lie in the same hemisphere."""
    q = q.copy()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return q


def interp_pose(t_src, poses, t_query):
    """Linear interpolation of xyz, normalised lerp of quaternions (fine at 50 Hz)."""
    poses = poses.copy()
    poses[:, 3:] = make_quats_continuous(poses[:, 3:])
    out = np.stack([np.interp(t_query, t_src, poses[:, k]) for k in range(7)], -1)
    out[:, 3:] /= np.linalg.norm(out[:, 3:], axis=-1, keepdims=True)
    return out


def hold_previous(t_src, values, t_query):
    """Zero-order hold: last sample at or before each query time (first sample before it)."""
    idx = np.searchsorted(t_src, t_query, side='right') - 1
    return values[np.clip(idx, 0, len(values) - 1)]


def nearest_index(t_src, t_query):
    idx = np.clip(np.searchsorted(t_src, t_query), 1, len(t_src) - 1)
    left_closer = (t_query - t_src[idx - 1]) <= (t_src[idx] - t_query)
    return np.where(left_closer, idx - 1, idx)


def prepare_image(jpeg_bytes, out_hw, crop_to_aspect, H=None):
    bgr = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
    h, w = bgr.shape[:2]
    if H is not None:  # undo a camera rotation (see wrist_fix in the manifest)
        bgr = cv2.warpPerspective(bgr, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    oh, ow = out_hw
    if crop_to_aspect:
        target = ow / oh
        if w / h > target:
            nw = int(round(h * target))
            x0 = (w - nw) // 2
            bgr = bgr[:, x0:x0 + nw]
        else:
            nh = int(round(w / target))
            y0 = (h - nh) // 2
            bgr = bgr[y0:y0 + nh]
    bgr = cv2.resize(bgr, (ow, oh), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1))


def load_episodes(bag_dir, reader, typestore, labels):
    """Episode windows from episode_event messages; episodes.jsonl is a fallback."""
    conns = [c for c in reader.connections if c.topic == TOPIC_EVENT]
    episodes, open_ep = [], {}
    for c, _, raw in reader.messages(connections=conns):
        ev = json.loads(typestore.deserialize_cdr(raw, c.msgtype).data)
        if ev['event'] == 'start':
            open_ep[ev['episode']] = ev['stamp_ns']
        elif ev['event'] == 'end' and ev['episode'] in open_ep:
            episodes.append(dict(episode=ev['episode'], start_ns=open_ep.pop(ev['episode']),
                                 end_ns=ev['stamp_ns'], label=ev.get('label', '')))
    if not episodes and (bag_dir / 'episodes.jsonl').exists():
        episodes = [json.loads(l) for l in open(bag_dir / 'episodes.jsonl') if l.strip()]
    if labels:
        episodes = [e for e in episodes if e.get('label') in labels]
    return sorted(episodes, key=lambda e: e['start_ns'])


def read_streams(reader, typestore, t_min, t_max, depth=False):
    """Read the streams inside [t_min, t_max]; images (and depth) are kept as compressed bytes."""
    topics = [TOPIC_JOINTS, TOPIC_EE, TOPIC_DESIRED, TOPIC_SCENE, TOPIC_WRIST]
    if depth:
        topics += [TOPIC_SCENE_DEPTH, TOPIC_WRIST_DEPTH]
    conns = [c for c in reader.connections if c.topic in topics]
    missing = set(topics) - {c.topic for c in conns}
    if missing:
        raise RuntimeError(f'bag lacks topics: {sorted(missing)}')

    s = {k: ([], []) for k in topics}  # topic -> (times_ns, values)
    joint_idx = None
    for c, t_bag, raw in reader.messages(connections=conns, start=t_min, stop=t_max):
        m = typestore.deserialize_cdr(raw, c.msgtype)
        if c.topic == TOPIC_JOINTS:
            if joint_idx is None:
                names = list(m.name)
                joint_idx = [names.index(j) for j in RIGHT_ARM_JOINTS]
            s[c.topic][0].append(stamp_ns(m.header))
            s[c.topic][1].append(np.asarray(m.position)[joint_idx])
        elif c.topic == TOPIC_EE:
            # ee_pose reaches the bag in bursts; its header stamp is the reliable time
            s[c.topic][0].append(stamp_ns(m.header))
            s[c.topic][1].append(pose_to_vec(m.pose))
        elif c.topic == TOPIC_DESIRED:
            # geometry_msgs/Pose has no header: bag receive time is all there is
            s[c.topic][0].append(t_bag)
            s[c.topic][1].append(pose_to_vec(m))
        else:
            s[c.topic][0].append(stamp_ns(m.header))
            s[c.topic][1].append(bytes(m.data))

    out = {}
    for k, (t, v) in s.items():
        t = np.asarray(t, dtype=np.int64)
        order = np.argsort(t, kind='stable')
        out[k] = (t[order], [v[i] for i in order] if k in BYTES_TOPICS
                  else np.asarray(v, dtype=np.float64)[order])
    return out


def decode_rgb(jpeg_bytes):
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def episode_point_clouds(builder, grid, t_ee, ee, color, depth, preview=None, T_ee_wrist=None):
    """One fused cloud per grid time. color/depth: name -> (times_ns, compressed bytes).

    Each camera uses the depth frame nearest the grid time and the colour frame nearest
    that depth frame; the wrist camera pose uses the EE pose at the wrist depth stamp.
    """
    from tiago_pointcloud import decode_compressed_depth, write_ply
    builder.reset_table()  # refit the table plane(s) on this episode's first frame
    builder.table_stats = {'wrist_fits': 0, 'wrist_fallbacks': 0}
    clouds, worst_ms = [], 0.0
    for k, t in enumerate(grid):
        frames = {}
        for name in ('wrist', 'scene'):
            td, dd = depth[name]
            i = int(nearest_index(td, np.array([t]))[0])
            tc, cc_ = color[name]
            j = int(nearest_index(tc, np.array([td[i]]))[0])
            worst_ms = max(worst_ms, abs(td[i] - t) / 1e6)
            frames[name] = (decode_compressed_depth(dd[i]), decode_rgb(cc_[j]), td[i])
        ee_w = interp_pose(t_ee.astype(np.float64), ee, np.array([float(frames['wrist'][2])]))[0]
        T_ee = np.eye(4)
        T_ee[:3, :3] = quat_to_matrix(ee_w[3:])
        T_ee[:3, 3] = ee_w[:3]
        pc, (dxyz, drgb) = builder.build(wrist=frames['wrist'][:2], scene=frames['scene'][:2],
                                         T_torso_ee=T_ee, seed=k, return_dense=True, T_ee_wrist=T_ee_wrist)
        clouds.append(pc)
        if preview is not None and k == 0:
            write_ply(f'{preview}_dense.ply', dxyz, drgb)
            write_ply(f'{preview}_sampled.ply', pc[:, :3], pc[:, 3:])
    return np.stack(clouds), worst_ms


def quat_to_matrix(q):
    """quaternion (x, y, z, w) -> 3x3 rotation matrix."""
    r6 = quat_to_rot6d(np.asarray(q)[None])[0]
    r0, r1 = r6[:3], r6[3:]
    return np.stack([r0, r1, np.cross(r0, r1)])


def convert_episode(ep, streams, fps, out_hw, crop, builder=None, preview=None, trim_start_s=0.0,
                    wrist_fix=None):
    """wrist_fix: optional (H, T_ee_wrist) for episodes recorded with a rotated wrist camera:
    H warps its images to the calibrated view, T_ee_wrist is the extrinsic its depth was taken with."""
    t0, t1 = ep['start_ns'] + int(round(trim_start_s * 1e9)), ep['end_ns']
    grid = np.arange(t0, t1, int(round(1e9 / fps)), dtype=np.int64)

    def window(topic):
        t, v = streams[topic]
        lo = max(bisect_right(t, t0) - 1, 0)          # keep one sample before start
        hi = min(bisect_right(t, t1) + 1, len(t))     # and one after end
        return t[lo:hi], v[lo:hi]

    t_ee, ee = window(TOPIC_EE)
    t_des, des = window(TOPIC_DESIRED)
    t_j, joints = window(TOPIC_JOINTS)
    t_sc, scene = window(TOPIC_SCENE)
    t_wr, wrist = window(TOPIC_WRIST)
    for name, t in [('ee_pose', t_ee), ('desired_pose', t_des), ('joints', t_j),
                    ('scene', t_sc), ('wrist', t_wr)]:
        if len(t) < 2:
            raise RuntimeError(f"episode {ep['episode']}: too few {name} samples")

    # The desired pose starts slightly after the episode start: drop grid points before it
    grid = grid[grid >= t_des[0]]

    ee_g = interp_pose(t_ee.astype(np.float64), ee, grid.astype(np.float64))
    des_q = des.copy()
    des_q[:, 3:] = make_quats_continuous(des_q[:, 3:])
    des_g = hold_previous(t_des, des_q, grid)
    joints_g = np.stack([np.interp(grid, t_j, joints[:, k]) for k in range(joints.shape[1])], -1)

    i_sc = nearest_index(t_sc, grid)
    i_wr = nearest_index(t_wr, grid)
    img_dt_ms = max(np.abs(t_sc[i_sc] - grid).max(), np.abs(t_wr[i_wr] - grid).max()) / 1e6
    head = np.stack([prepare_image(scene[i], out_hw, crop) for i in i_sc])
    H, T_ee_wrist = wrist_fix if wrist_fix is not None else (None, None)
    wrist_imgs = np.stack([prepare_image(wrist[i], out_hw, crop, H) for i in i_wr])

    extra = {}
    if builder is not None:
        color = {'scene': (t_sc, scene), 'wrist': (t_wr, wrist)}
        depth = {'scene': window(TOPIC_SCENE_DEPTH), 'wrist': window(TOPIC_WRIST_DEPTH)}
        for name, (t, _) in depth.items():
            if len(t) < 2:
                raise RuntimeError(f"episode {ep['episode']}: too few {name} depth samples")
        extra['point_cloud'], depth_dt_ms = episode_point_clouds(builder, grid, t_ee, ee, color, depth, preview,
                                                                 T_ee_wrist)
        img_dt_ms = max(img_dt_ms, depth_dt_ms)

    return dict(
        **extra,
        head_camera=head,
        wrist_camera=wrist_imgs,
        state=np.concatenate([ee_g[:, :3], quat_to_rot6d(ee_g[:, 3:])], -1).astype(np.float32),
        action=np.concatenate([des_g[:, :3], quat_to_rot6d(des_g[:, 3:])], -1).astype(np.float32),
        ee_pose=ee_g.astype(np.float32),
        desired_pose=des_g.astype(np.float32),
        joint_pos=joints_g.astype(np.float32),
        timestamp=(grid - t0) / 1e9,
    ), img_dt_ms


def session_bag(path):
    """A session directory (bag/ + episodes.jsonl + session_meta.json) or a bag directory."""
    path = Path(path).expanduser()
    return path / 'bag' if (path / 'bag' / 'metadata.yaml').exists() else path


def wrist_fix_for(fix, calib_path):
    """manifest wrist_fix -> (image homography, corrected T_ee_wrist).

    rotvec_deg is the camera rotation R that maps the knocked camera's rays onto the calibrated
    camera's rays (p_calibrated = R p_knocked): images are warped by K R K^-1 and the depth is
    back-projected with T_ee_wrist @ R."""
    import yaml
    from scipy.spatial.transform import Rotation
    cal = yaml.safe_load(open(calib_path))
    K = np.array(cal['wrist']['intrinsics']['K'])
    R = Rotation.from_rotvec(np.radians(fix['rotvec_deg'])).as_matrix()
    T = np.eye(4)
    T[:3, :3] = R
    return K @ R @ np.linalg.inv(K), np.array(cal['T_ee_wrist']['matrix']) @ T


def build_jobs(args):
    """One job per episode: (bag_dir, episode, trim_start_s, wrist_fix or None)."""
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    if args.manifest:
        import yaml
        man = yaml.safe_load(open(args.manifest))
        root = args.manifest.resolve().parent
        sessions = man['sessions']
    else:
        root, sessions = Path('.'), [dict(path=str(args.bag_dir))]
    jobs = []
    for s in sessions:
        bag = session_bag(root / Path(s['path']).expanduser())
        with Reader(bag) as reader:
            episodes = load_episodes(bag.parent if bag.name == 'bag' else bag, reader, typestore, args.labels)
        exclude = set(s.get('exclude', []))
        trims = {int(k): float(v) for k, v in (s.get('trim_start_s') or {}).items()}
        fix = s.get('wrist_fix')
        fix_eps = set()
        if fix:
            for r in fix['episodes']:
                lo, hi = (r, r) if isinstance(r, int) else map(int, str(r).split('-'))
                fix_eps |= set(range(lo, hi + 1))
        for ep in episodes:
            if ep['episode'] in exclude:
                continue
            jobs.append(dict(bag=str(bag), ep=ep, session=bag.parent.name if bag.name == 'bag' else bag.name,
                             trim_start_s=trims.get(ep['episode'], 0.0),
                             wrist_fix=fix if ep['episode'] in fix_eps else None))
    if args.max_episodes:
        jobs = jobs[:args.max_episodes]
    return jobs


_W = {}


def _init_worker(args):
    import os
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    cv2.setNumThreads(1)
    _W['args'] = args
    _W['typestore'] = get_typestore(Stores.ROS2_HUMBLE)
    _W['builder'] = None
    if args.point_cloud:
        from tiago_pointcloud import PointCloudBuilder
        _W['builder'] = PointCloudBuilder(args.point_cloud, num_points=args.num_points, crop=args.crop,
                                          voxel=args.voxel_mm / 1000,
                                          table_margin=None if args.table_margin_mm < 0 else args.table_margin_mm / 1000,
                                          cameras=args.pc_cameras, table_mode=args.table_mode,
                                          wrist_max_depth=args.wrist_max_depth, table_z=args.table_z,
                                          table_z_window=args.table_z_window_mm / 1000)


def _convert_job(job):
    args, builder = _W['args'], _W['builder']
    ep = job['ep']
    fix = None
    if job['wrist_fix'] is not None:
        calib = args.point_cloud or args.calibration
        if calib is None:
            raise SystemExit('wrist_fix needs the camera calibration: pass --point-cloud or --calibration')
        fix = wrist_fix_for(job['wrist_fix'], calib)
    pad = 1_000_000_000
    with Reader(Path(job['bag'])) as reader:
        try:
            streams = read_streams(reader, _W['typestore'], ep['start_ns'] - pad, ep['end_ns'] + pad,
                                   depth=builder is not None)
        except RuntimeError as e:
            if builder is not None and 'depth' in str(e):
                raise SystemExit(f'{e}\npoint clouds need the aligned depth topics; record them in the teleop bags')
            raise
    preview = (args.preview_ply / f"{job['session']}_episode_{ep['episode']:03d}") \
        if builder is not None and args.preview_ply else None
    d, img_dt_ms = convert_episode(ep, streams, args.fps, (args.height, args.width), not args.no_crop, builder,
                                   preview, trim_start_s=job['trim_start_s'], wrist_fix=fix)
    stats = dict(builder.table_stats) if builder is not None else {}
    return d, img_dt_ms, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag_dir', type=Path, nargs='?',
                    help='rosbag2 directory (holds metadata.yaml and *.db3) or a session directory holding bag/')
    ap.add_argument('out', type=Path, help='output .zarr path')
    ap.add_argument('--manifest', type=Path,
                    help='YAML listing several sessions to merge, with per-session exclude / trim_start_s / '
                         'wrist_fix (see calib/README.md); replaces bag_dir')
    ap.add_argument('--calibration', type=Path, help='cameras.yaml for wrist_fix when not writing point clouds')
    ap.add_argument('--workers', type=int, default=1, help='episodes converted in parallel')
    ap.add_argument('--fps', type=float, default=10.0, help='resampling rate in Hz (default 10)')
    ap.add_argument('--height', type=int, default=240)
    ap.add_argument('--width', type=int, default=320)
    ap.add_argument('--no-crop', action='store_true',
                    help='resize without centre-cropping to the output aspect ratio first')
    ap.add_argument('--labels', nargs='*', default=['success'],
                    help="episode labels to keep (default: success); pass with no values to keep all")
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--max-episodes', type=int, help='convert only the first N episodes (quick checks)')
    pc = ap.add_argument_group('point clouds')
    pc.add_argument('--point-cloud', type=Path, metavar='CAMERAS_YAML',
                    help='write data/point_cloud using this calibration (calib/cameras.yaml)')
    pc.add_argument('--num-points', type=int, default=1024)
    pc.add_argument('--crop', type=float, nargs=6, default=[0.45, -0.45, -0.35, 1.25, 0.55, 0.20],
                    metavar=('XMIN', 'YMIN', 'ZMIN', 'XMAX', 'YMAX', 'ZMAX'),
                    help='workspace box in torso_lift_link, metres (default: %(default)s)')
    pc.add_argument('--voxel-mm', type=float, default=5.0, help='voxel size before sampling (0: off)')
    pc.add_argument('--table-margin-mm', type=float, default=10.0,
                    help='drop points within this height above the fitted table plane (negative: keep the table)')
    pc.add_argument('--table-mode', choices=['fused', 'per-camera'], default='fused',
                    help='fused (default): one table plane for both cameras, fitted per episode; '
                         'per-camera: a plane per camera, the wrist one refitted every frame '
                         '(use when wrist table points survive the margin)')
    pc.add_argument('--table-z', type=float, metavar='M',
                    help='known table height in torso_lift_link (m), e.g. the calibration board z; the table '
                         'fit then only uses points within --table-z-window-mm of it, so a raised flat surface '
                         '(the top of a box) is not taken for the table')
    pc.add_argument('--table-z-window-mm', type=float, default=50.0,
                    help='half-height of the band around --table-z used for the table fit (default: %(default)s)')
    pc.add_argument('--wrist-max-depth', type=float, metavar='M',
                    help='ignore wrist (D405) depth beyond this many metres (default: 0.5); '
                         'its depth of the table grows 15-20 mm too high at 0.4-0.5 m')
    pc.add_argument('--pc-cameras', nargs='+', choices=['wrist', 'scene'], default=['wrist', 'scene'])
    pc.add_argument('--preview-ply', type=Path, metavar='DIR',
                    help="write each episode's first cloud (dense and sampled) as .ply here")
    args = ap.parse_args()
    if (args.bag_dir is None) == (args.manifest is None):
        ap.error('give either bag_dir or --manifest')

    if args.out.exists():
        if not args.overwrite:
            raise SystemExit(f'{args.out} exists; pass --overwrite to replace it')
        shutil.rmtree(args.out)
    if args.point_cloud and args.preview_ply:
        args.preview_ply.mkdir(parents=True, exist_ok=True)

    jobs = build_jobs(args)
    if not jobs:
        raise SystemExit('no episodes found')
    print(f'{len(jobs)} episodes from {len({j["bag"] for j in jobs})} bag(s)', flush=True)

    root = zarr.group(str(args.out))
    data_g, meta_g = root.create_group('data'), root.create_group('meta')
    compressor = Blosc(cname='zstd', clevel=3, shuffle=Blosc.SHUFFLE)
    arrays, ends, total = {}, [], 0
    if args.workers > 1:
        import multiprocessing as mp
        pool = mp.get_context('spawn').Pool(args.workers, _init_worker, (args,))
        results = pool.imap(_convert_job, jobs)
    else:
        _init_worker(args)
        pool, results = None, map(_convert_job, jobs)
    for job, (d, img_dt_ms, stats) in zip(jobs, results):
        ep = job['ep']
        n = len(d['action'])
        for k, v in d.items():
            if k not in arrays:
                chunks = (100,) + v.shape[1:] if v.ndim > 1 else (1000,)
                arrays[k] = data_g.zeros(k, shape=(0,) + v.shape[1:], chunks=chunks,
                                         dtype=v.dtype, compressor=compressor)
            arrays[k].append(v)
        total += n
        ends.append(total)
        notes = []
        if job['trim_start_s']:
            notes.append(f"trimmed {job['trim_start_s']:.1f}s")
        if job['wrist_fix'] is not None:
            notes.append('wrist fix')
        if stats and args.table_mode == 'per-camera':
            notes.append(f"wrist table fallback {stats['wrist_fallbacks']}/{stats['wrist_fits']}")
        print(f"  {job['session']} episode {ep['episode']:>3} ({ep.get('label', '')}): {n} steps, "
              f"{n / args.fps:.1f}s, worst image-to-grid offset {img_dt_ms:.1f}ms"
              + (f" [{', '.join(notes)}]" if notes else ''), flush=True)
    if pool is not None:
        pool.close()
        pool.join()

    meta_g.array('episode_ends', np.asarray(ends, dtype=np.int64), compressor=None)
    first = Path(jobs[0]['bag'])
    meta_file = (first.parent if first.name == 'bag' else first) / 'session_meta.json'
    root.attrs.update(dict(
        source_bag=sorted({str(Path(j['bag']).resolve()) for j in jobs}) if args.manifest
        else str(Path(jobs[0]['bag']).resolve()),
        fps=args.fps, image_hw=[args.height, args.width],
        crop_to_aspect=not args.no_crop, episodes=[int(j['ep']['episode']) for j in jobs],
        episode_sources=[dict(session=j['session'], episode=int(j['ep']['episode']),
                              trim_start_s=j['trim_start_s'],
                              wrist_fix=j['wrist_fix']) for j in jobs],
        frame=json.load(open(meta_file)).get('root_link', '') if meta_file.exists() else '',
        state='measured EE pose (/recording/ee_pose): xyz + rot6d (first two rows of R)',
        action=f'desired EE pose ({TOPIC_DESIRED}): xyz + rot6d (first two rows of R)',
    ))
    if args.manifest:
        import yaml
        root.attrs['manifest'] = yaml.safe_load(open(args.manifest))
    if args.point_cloud:
        from tiago_pointcloud import PointCloudBuilder
        b = PointCloudBuilder(args.point_cloud, num_points=args.num_points, crop=args.crop,
                              voxel=args.voxel_mm / 1000,
                              table_margin=None if args.table_margin_mm < 0 else args.table_margin_mm / 1000,
                              cameras=args.pc_cameras, table_mode=args.table_mode,
                              wrist_max_depth=args.wrist_max_depth, table_z=args.table_z,
                              table_z_window=args.table_z_window_mm / 1000)
        root.attrs['point_cloud'] = dict(b.config(), calibration=str(args.point_cloud.resolve()))
    print(f'wrote {args.out}: {total} steps, {len(ends)} episodes')


if __name__ == '__main__':
    main()
