"""Add the SEA (joint spring) force at the gripper, and contact-zeroed force, to a converted zarr.

The force comes from the series-elastic joints, not the observer. Joint torque is
tau_j = k_j * (motor position - link position) + b_j + h_j * tanh(v_j / 0.01), from
/dynamic_joint_states and calib/sea_stiffness.yaml (scripts/fit_sea_stiffness.py,
calib/SEA_STIFFNESS.md). The external force at the end effector is the 3D force that best explains
(inverse dynamics - tau) on the usable joints (1-4). Same filtering as the fit: 3 Hz low-pass.

The scale was checked with a 765 g load (step read 8.0 N, expected 7.5 N). The absolute value has
posture-dependent offsets of up to ~10-25 N that stay steady over time, so contact force is zeroed
just before each contact.

Contact comes from the wrist D405: the median depth in a patch just above the fingertips. It drops
below --contact-depth-mm when the box face is at the fingertips (free air it sees the table, 200+ mm;
the fingertips are at ~176 mm).

    data/sea_force          float32 (N, 3)  force xyz [N] at arm_right_7_link, torso_lift_link axes,
                                            force the environment applies to the robot. Not zeroed.
    data/wrist_front_depth  float32 (N,)    median wrist depth above the fingertips [m]
    data/contact            uint8   (N,)    1 while the wrist depth is below --contact-depth-mm
    data/sea_force_contact  float32 (N, 3)  sea_force minus its mean over --baseline-s before each
                                            contact onset; 0 outside contact

Step times: episode start + trim_start_s + data/timestamp (as in add_observer_to_zarr.py); checked
against data/joint_pos.

Example:
    source /opt/ros/humble/setup.bash
    python3 scripts/add_sea_force_to_zarr.py ~/tiago_data/maniflow_data/box_pivot/maniflow_20261223_pivot.zarr
"""

import argparse
import datetime
from pathlib import Path

import cv2
import numpy as np
import pinocchio as pin
import yaml
import zarr
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore
from scipy.signal import butter, filtfilt, medfilt, savgol_filter

from fit_sea_stiffness import read_bag
from replay_observer import OBSERVER_YAML, build_model, load_params
from tiago_bag_to_zarr import load_episodes

TOPIC_WRIST_DEPTH = '/wrist/aligned_depth_to_color/image_raw/compressedDepth'
CALIB = Path(__file__).resolve().parents[1] / 'calib/sea_stiffness.yaml'
URDF_FALLBACK = Path(__file__).resolve().parents[1] / 'calib/tiago_pro_robot_description.urdf'


def sea_force(model, data, ee, iq, iv, cal, joints, t, qm, ql, lowpass_hz):
    dt = np.median(np.diff(t)) / 1e9
    bb, aa = butter(2, lowpass_hz / (0.5 / dt))
    qf = filtfilt(bb, aa, ql, axis=0)
    df = filtfilt(bb, aa, qm - ql, axis=0)
    v = savgol_filter(qf, 15, 3, deriv=1, delta=dt, axis=0)
    acc = savgol_filter(qf, 21, 3, deriv=2, delta=dt, axis=0)
    c = [cal['joints'][j] for j in joints]
    k = np.array([x['k_Nm_per_rad'] for x in c]); b = np.array([x['b_Nm'] for x in c])
    h = np.array([x['h_Nm'] for x in c])
    W = np.zeros(model.nv); W[iv] = [float(x['usable']) for x in c]
    tau = k * df + b + h * np.tanh(v / 0.01)
    F = np.zeros((len(t), 3))
    for i in range(len(t)):
        q = np.zeros(model.nq); q[iq] = qf[i]
        vv = np.zeros(model.nv); vv[iv] = v[i]
        ac = np.zeros(model.nv); ac[iv] = acc[i]
        r = np.zeros(model.nv); r[iv] = pin.rnea(model, data, q, vv, ac)[iv] - tau[i]
        pin.computeJointJacobians(model, data, q); pin.updateFramePlacements(model, data)
        J = pin.getFrameJacobian(model, data, ee, pin.LOCAL_WORLD_ALIGNED)[:3]
        F[i] = np.linalg.lstsq((J * W).T, W * r, rcond=None)[0]
    return F


def wrist_front_depth(bag, windows, roi, ts):
    """Median depth (m) in roi (fractions y0, y1, x0, x1) of wrist depth frames inside windows."""
    out = []
    with Reader(bag) as r:
        conns = [c for c in r.connections if c.topic == TOPIC_WRIST_DEPTH]
        if not conns:
            raise SystemExit(f'{bag} has no {TOPIC_WRIST_DEPTH}')
        for c, t, raw in r.messages(connections=conns):
            if not any(s <= t <= e for s, e in windows):
                continue
            m = ts.deserialize_cdr(raw, c.msgtype)
            d = cv2.imdecode(np.frombuffer(bytes(m.data)[12:], np.uint8), cv2.IMREAD_UNCHANGED)
            H, Wd = d.shape
            p = d[int(roi[0] * H):int(roi[1] * H), int(roi[2] * Wd):int(roi[3] * Wd)].astype(float)
            p = p[p > 0]
            out.append((m.header.stamp.sec * 10**9 + m.header.stamp.nanosec,
                        np.median(p) / 1000 if len(p) > 20 else np.nan))
    return np.array(out)


def segments(mask):
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def despike(d, jump_m, persist):
    """Wrist depth drops out (no reading, or a sudden far value) for single frames or stretches while
    the box is at the fingers. A real retreat rises gradually. Hold the last accepted value through any
    upward jump > jump_m, unless the new level persists for `persist` steps."""
    d = np.nan_to_num(d, nan=10.0).copy()
    out = d.copy()
    last = d[0]
    i = 0
    while i < len(d):
        if d[i] - last > jump_m:
            k = i
            while k < len(d) and d[k] - last > jump_m:
                k += 1
            if k - i < persist:
                out[i:k] = last
                i = k
                continue
        last = d[i]
        out[i] = d[i]
        i += 1
    return out


def label_contacts(depth, F, fps, a, ee_z=None):
    """depth (n,) m and sea_force F (n, 3) at the zarr steps of one episode -> contact mask, zeroed force, segments.
    With --contact-from ee-height, contact is instead ee_z (n,) below --ee-z-max (tool pressed on a surface)."""
    if a.contact_from == 'ee-height':
        c = medfilt(ee_z, a.depth_median) < a.ee_z_max
    else:
        c = medfilt(despike(depth, a.jump_mm / 1000, a.jump_persist), a.depth_median) < a.contact_depth_mm / 1000
    for s0, s1 in segments(~c):              # fill short gaps between contacts
        if s0 > 0 and s1 < len(c) and (s1 - s0) / fps < a.merge_s:
            c[s0:s1] = True
    for s0, s1 in segments(c):               # drop blips
        if (s1 - s0) / fps < a.min_contact_s:
            c[s0:s1] = False
    nb = max(1, round(a.baseline_s * fps))
    fc = np.zeros_like(F)
    segs = segments(c)
    for s0, s1 in segs:
        base = F[max(0, s0 - nb):s0].mean(0) if s0 > 0 else F[0]
        fc[s0:s1] = F[s0:s1] - base
    return c, fc, segs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('zarr', type=Path)
    ap.add_argument('--sessions-root', type=Path, help="folder holding the session_* folders (default: the zarr's)")
    ap.add_argument('--calib', type=Path, default=CALIB)
    ap.add_argument('--contact-from', choices=['wrist-depth', 'ee-height'], default='wrist-depth',
                    help='wrist-depth (default, box pivot): wrist D405 depth just above the fingertips; '
                         'ee-height (board wipe): EE z in torso_lift_link below --ee-z-max')
    ap.add_argument('--ee-z-max', type=float, metavar='M', help='contact threshold on EE z for --contact-from ee-height')
    ap.add_argument('--contact-depth-mm', type=float, default=185.0)
    ap.add_argument('--roi', type=float, nargs=4, default=[200 / 480, 270 / 480, 290 / 640, 350 / 640],
                    metavar=('Y0', 'Y1', 'X0', 'X1'), help='depth patch above the fingertips, image fractions')
    ap.add_argument('--baseline-s', type=float, default=0.3)
    ap.add_argument('--depth-median', type=int, default=5, help='median filter on the depth, in steps (odd)')
    ap.add_argument('--jump-mm', type=float, default=40.0, help='upward depth jumps above this are dropouts...')
    ap.add_argument('--jump-persist', type=int, default=8, help='...unless the new level lasts this many steps')
    ap.add_argument('--relabel-only', action='store_true',
                    help='recompute contact and sea_force_contact from the stored sea_force and wrist_front_depth '
                         '(seconds; no bag reading)')
    ap.add_argument('--merge-s', type=float, default=0.5, help='contacts closer than this are merged')
    ap.add_argument('--min-contact-s', type=float, default=0.2, help='shorter contacts are dropped')
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()
    if a.contact_from == 'ee-height' and a.ee_z_max is None:
        ap.error('--contact-from ee-height needs --ee-z-max')

    root = zarr.open(str(a.zarr), 'r+')
    keys = ('sea_force', 'wrist_front_depth', 'contact', 'sea_force_contact')
    if any(k in root['data'] for k in keys) and not (a.overwrite or a.relabel_only):
        raise SystemExit('SEA/contact arrays exist; pass --overwrite to replace them')
    srcs = root.attrs['episode_sources']
    if isinstance(srcs, str):
        raise SystemExit('episode_sources attr is a string; expected a list')
    ends = root['meta/episode_ends'][:]
    starts = np.r_[0, ends[:-1]]
    ts_rel = root['data/timestamp'][:]
    jpos = root['data/joint_pos'][:]
    eez = root['data/ee_pose'][:, 2]
    fps = float(root.attrs['fps'])
    cal = yaml.safe_load(open(a.calib))
    sroot = a.sessions_root or a.zarr.parent
    prm = load_params(OBSERVER_YAML)
    joints = prm['joints']
    actuators = [j.replace('_joint', '_actuator') for j in joints]
    ts = get_typestore(Stores.ROS2_HUMBLE)

    N = len(ts_rel)
    F = np.full((N, 3), np.nan, np.float32)
    D = np.full(N, np.nan, np.float32)
    C = np.zeros(N, np.uint8)
    FC = np.zeros((N, 3), np.float32)
    model = None
    n_contacts = []
    if a.relabel_only:
        F[:] = root['data/sea_force'][:]
        D[:] = root['data/wrist_front_depth'][:]
        for i, s in enumerate(srcs):
            sl = slice(starts[i], ends[i])
            c, fc, segs = label_contacts(D[sl], F[sl], fps, a, eez[sl])
            C[sl], FC[sl] = c, fc
            n_contacts.append((s['session'], s['episode'], len(segs)))
    for sess in ([] if a.relabel_only else dict.fromkeys(s['session'] for s in srcs)):
        bag = sroot / sess / 'bag'
        with Reader(bag) as reader:
            eps = {e['episode']: e for e in load_episodes(bag.parent, reader, ts, None)}
        A, urdf, _ = read_bag(bag, actuators)
        if model is None:
            model, ee, iq, iv = build_model(urdf or URDF_FALLBACK.read_text(), prm)
            data = model.createData()
        mine = [(i, s) for i, s in enumerate(srcs) if s['session'] == sess]
        windows = [(eps[s['episode']]['start_ns'] - 2 * 10**9, eps[s['episode']]['end_ns'] + 10**9) for _, s in mine]
        dep = wrist_front_depth(bag, windows, a.roi, ts)
        errs = []
        for (i, s), (w0, w1) in zip(mine, windows):
            sl = slice(starts[i], ends[i])
            m = (A[:, 0] >= w0) & (A[:, 0] <= w1)
            t, qm, ql = A[m, 0], A[m, 1:8], A[m, 8:15]
            Fe = sea_force(model, data, ee, iq, iv, cal, joints, t, qm, ql, cal.get('lowpass_hz', 3.0))
            tq = eps[s['episode']]['start_ns'] + round(s['trim_start_s'] * 1e9) + ts_rel[sl] * 1e9
            F[sl] = np.stack([np.interp(tq, t, Fe[:, c]) for c in range(3)], 1)
            errs.append(min(np.abs(np.stack([np.interp(tq, t, x[:, c]) for c in range(7)], 1) - jpos[sl]).max()
                            for x in (qm, ql)))   # /joint_states may carry the motor or the link side
            # contact from wrist depth, nearest frame per step
            dm = (dep[:, 0] >= w0) & (dep[:, 0] <= w1) & np.isfinite(dep[:, 1])
            td, dd = dep[dm, 0], dep[dm, 1]
            j = np.clip(np.searchsorted(td, tq), 1, len(td) - 1)
            j = np.where(np.abs(td[j - 1] - tq) < np.abs(td[j] - tq), j - 1, j)
            D[sl] = dd[j]
            c, fc, segs = label_contacts(D[sl], F[sl], fps, a, eez[sl])
            C[sl] = c
            FC[sl] = fc
            n_contacts.append((sess, s['episode'], len(segs)))
            print(f'  {sess} ep {s["episode"]:>3}: {len(segs)} contact(s), '
                  f'{c.mean() * 100:4.0f}% of steps; contact |F| median '
                  f'{np.median(np.linalg.norm(fc[c], axis=1)) if c.any() else 0:5.1f} N, p90 '
                  f'{np.percentile(np.linalg.norm(fc[c], axis=1), 90) if c.any() else 0:5.1f} N')
        print(f'{sess}: joint_pos alignment max error {max(errs):.2e} rad')
        if max(errs) > 1e-3:
            raise SystemExit('step alignment is off; nothing written')

    none = [(se, e) for se, e, n in n_contacts if n == 0]
    if none:
        print(f'warning: {len(none)} episode(s) with no contact detected: {none}')
    if not np.isfinite(F).all() or not np.isfinite(D).all():
        raise SystemExit('some steps got no SEA force or wrist depth')
    comp = root['data/joint_pos'].compressor
    for k, arr in (('sea_force', F), ('wrist_front_depth', D), ('contact', C), ('sea_force_contact', FC)):
        root['data'].array(k, arr, chunks=(100,) + arr.shape[1:], compressor=comp, overwrite=True)
    attrs = dict(root.attrs)
    attrs['sea_force'] = dict(
        note='force the environment applies at arm_right_7_link, torso_lift_link axes [N], from SEA joint '
             'deflection (joints 1-4) and inverse dynamics; not zeroed (posture-dependent offsets up to ~10-25 N)',
        calib=str(a.calib), added=datetime.datetime.now().isoformat(timespec='seconds'))
    attrs['contact_labels'] = dict(
        source=('EE z (data/ee_pose, torso_lift_link) below ee_z_max' if a.contact_from == 'ee-height'
                else 'wrist D405 median depth above the fingertips (data/wrist_front_depth)'),
        ee_z_max=a.ee_z_max if a.contact_from == 'ee-height' else None,
        roi_fractions_y0y1x0x1=a.roi, contact_depth_m=a.contact_depth_mm / 1000, depth_median_steps=a.depth_median, jump_m=a.jump_mm / 1000, jump_persist=a.jump_persist, merge_s=a.merge_s,
        min_contact_s=a.min_contact_s, baseline_s=a.baseline_s,
        note='sea_force_contact = sea_force minus its mean over the baseline_s of steps before each contact onset; 0 outside contact')
    root.attrs.put(attrs)
    fc = FC[C.astype(bool)]
    print(f'wrote {", ".join(keys)}: {C.mean() * 100:.0f}% of steps in contact; contact force per axis '
          f'median {np.median(fc, 0).round(1)} N, p5 {np.percentile(fc, 5, 0).round(1)}, '
          f'p95 {np.percentile(fc, 95, 0).round(1)}')


if __name__ == '__main__':
    main()
