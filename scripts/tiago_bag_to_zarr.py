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
      meta/
        episode_ends  int64   (E,)

The key names head_camera / state / action match what RoboTwinImageDataset
reads, so that dataset class can load this zarr directly.

Poses are in the frame the recorder used (session_meta.json: root_link,
normally torso_lift_link). rot6d is the first two rows of the rotation
matrix, the pytorch3d `matrix_to_rotation_6d` convention.

Requires: rosbags, zarr (v2 format), numcodecs, opencv-python, numpy.

Example:
    python scripts/tiago_bag_to_zarr.py data/tiago_pro data/tiago_pro.zarr --fps 10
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


def prepare_image(jpeg_bytes, out_hw, crop_to_aspect):
    bgr = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
    h, w = bgr.shape[:2]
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


def read_streams(reader, typestore, t_min, t_max):
    """Read the low-rate streams fully, and image JPEG bytes only inside [t_min, t_max]."""
    topics = [TOPIC_JOINTS, TOPIC_EE, TOPIC_DESIRED, TOPIC_SCENE, TOPIC_WRIST]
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
        out[k] = (t[order], [v[i] for i in order] if k in (TOPIC_SCENE, TOPIC_WRIST)
                  else np.asarray(v, dtype=np.float64)[order])
    return out


def convert_episode(ep, streams, fps, out_hw, crop):
    t0, t1 = ep['start_ns'], ep['end_ns']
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
    wrist_imgs = np.stack([prepare_image(wrist[i], out_hw, crop) for i in i_wr])

    return dict(
        head_camera=head,
        wrist_camera=wrist_imgs,
        state=np.concatenate([ee_g[:, :3], quat_to_rot6d(ee_g[:, 3:])], -1).astype(np.float32),
        action=np.concatenate([des_g[:, :3], quat_to_rot6d(des_g[:, 3:])], -1).astype(np.float32),
        ee_pose=ee_g.astype(np.float32),
        desired_pose=des_g.astype(np.float32),
        joint_pos=joints_g.astype(np.float32),
        timestamp=(grid - t0) / 1e9,
    ), img_dt_ms


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag_dir', type=Path, help='rosbag2 directory (holds metadata.yaml and *.db3)')
    ap.add_argument('out', type=Path, help='output .zarr path')
    ap.add_argument('--fps', type=float, default=10.0, help='resampling rate in Hz (default 10)')
    ap.add_argument('--height', type=int, default=240)
    ap.add_argument('--width', type=int, default=320)
    ap.add_argument('--no-crop', action='store_true',
                    help='resize without centre-cropping to the output aspect ratio first')
    ap.add_argument('--labels', nargs='*', default=['success'],
                    help="episode labels to keep (default: success); pass with no values to keep all")
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    if args.out.exists():
        if not args.overwrite:
            raise SystemExit(f'{args.out} exists; pass --overwrite to replace it')
        shutil.rmtree(args.out)

    typestore = get_typestore(Stores.ROS2_HUMBLE)
    out_hw = (args.height, args.width)
    with Reader(args.bag_dir) as reader:
        episodes = load_episodes(args.bag_dir, reader, typestore, args.labels)
        if not episodes:
            raise SystemExit('no episodes found')
        print(f'{len(episodes)} episodes; reading streams...')
        pad = 1_000_000_000
        streams = read_streams(reader, typestore,
                               min(e['start_ns'] for e in episodes) - pad,
                               max(e['end_ns'] for e in episodes) + pad)

    root = zarr.group(str(args.out))
    data_g, meta_g = root.create_group('data'), root.create_group('meta')
    compressor = Blosc(cname='zstd', clevel=3, shuffle=Blosc.SHUFFLE)
    arrays, ends, total = {}, [], 0
    for ep in episodes:
        d, img_dt_ms = convert_episode(ep, streams, args.fps, out_hw, not args.no_crop)
        n = len(d['action'])
        for k, v in d.items():
            if k not in arrays:
                chunks = (100,) + v.shape[1:] if v.ndim > 1 else (1000,)
                arrays[k] = data_g.zeros(k, shape=(0,) + v.shape[1:], chunks=chunks,
                                         dtype=v.dtype, compressor=compressor)
            arrays[k].append(v)
        total += n
        ends.append(total)
        print(f"  episode {ep['episode']:>3} ({ep.get('label', '')}): {n} steps, "
              f"{n / args.fps:.1f}s, worst image-to-grid offset {img_dt_ms:.1f}ms")

    meta_g.array('episode_ends', np.asarray(ends, dtype=np.int64), compressor=None)
    root.attrs.update(dict(
        source_bag=str(args.bag_dir.resolve()), fps=args.fps, image_hw=list(out_hw),
        crop_to_aspect=not args.no_crop, episodes=[int(e['episode']) for e in episodes],
        frame=json.load(open(args.bag_dir / 'session_meta.json')).get('root_link', '')
        if (args.bag_dir / 'session_meta.json').exists() else '',
        state='measured EE pose (/recording/ee_pose): xyz + rot6d (first two rows of R)',
        action=f'desired EE pose ({TOPIC_DESIRED}): xyz + rot6d (first two rows of R)',
    ))
    print(f'wrote {args.out}: {total} steps, {len(ends)} episodes')


if __name__ == '__main__':
    main()
