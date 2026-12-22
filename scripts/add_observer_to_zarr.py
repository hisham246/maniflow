"""Add the residual momentum observer's output to an existing converted zarr, without reconverting.

For each source session of the zarr (attrs['episode_sources']), the observer is replayed offline from
the bag's commanded torque and joint states (scripts/replay_observer.py; on a session recorded with
the live observer the replay matched it with correlation 0.999 and 0.2-0.4 N residual). The result
is sampled at every zarr step and written as new arrays; existing arrays are not touched.

    data/external_wrench  float32 (N, 6)  force xyz (N) + torque xyz (Nm) at the ee frame, axes of
                                          base_footprint (= torso_lift_link axes). +z: pushed up.
                                          Not zeroed: subtract a free-space baseline if needed.
    data/external_torque  float32 (N, 7)  observer residual r per arm joint (Nm), joints 1..7

Step times: episode start (episode_event, same clock as the header stamps) + trim_start_s +
data/timestamp. The alignment is checked by sampling /joint_states at those times and comparing with
data/joint_pos (reported as max error).

Needs pinocchio: run on the host after `source /opt/ros/humble/setup.bash`.

Example:
    source /opt/ros/humble/setup.bash
    python3 scripts/add_observer_to_zarr.py ~/tiago_data/maniflow_data/lid_press/maniflow_20261217_curated.zarr
"""

import argparse
import datetime
import subprocess
from pathlib import Path

import numpy as np
import zarr
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

from replay_observer import OBSERVER_YAML, XACRO, build_model, load_params, read_session, replay
from tiago_bag_to_zarr import load_episodes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('zarr', type=Path)
    ap.add_argument('--sessions-root', type=Path,
                    help='folder holding the session_* folders (default: the zarr\'s folder)')
    ap.add_argument('--urdf', type=Path, help='default: xacro on the TIAGo Pro description')
    ap.add_argument('--observer-config', type=Path, default=OBSERVER_YAML)
    ap.add_argument('--rate', type=float, default=200.0)
    ap.add_argument('--overwrite', action='store_true', help='replace existing external_* arrays')
    a = ap.parse_args()

    root = zarr.open(str(a.zarr), 'r+')
    for k in ('external_wrench', 'external_torque'):
        if k in root['data'] and not a.overwrite:
            raise SystemExit(f'data/{k} exists; pass --overwrite to replace it')
    srcs = root.attrs['episode_sources']
    ends = root['meta/episode_ends'][:]
    starts = np.r_[0, ends[:-1]]
    ts_rel = root['data/timestamp'][:]
    jpos = root['data/joint_pos'][:]
    assert len(srcs) == len(ends)
    sroot = a.sessions_root or a.zarr.parent

    prm = load_params(a.observer_config)
    urdf = a.urdf.read_text() if a.urdf else subprocess.run(
        ['xacro', str(XACRO)], check=True, capture_output=True, text=True).stdout
    model, ee_id, idx_q, idx_v = build_model(urdf, prm)

    N = len(ts_rel)
    W = np.full((N, 6), np.nan, np.float32)
    R = np.full((N, 7), np.nan, np.float32)
    ts = get_typestore(Stores.ROS2_HUMBLE)
    worst = []
    for sess in dict.fromkeys(s['session'] for s in srcs):
        bag = sroot / sess / 'bag'
        with Reader(bag) as reader:
            eps = {e['episode']: e for e in load_episodes(bag.parent, reader, ts, None)}
        js, tau = read_session(bag, prm['joints'], prm['torque_topic'])
        t, F, Rr, ok = replay(model, ee_id, idx_q, idx_v, prm, js, tau, a.rate)
        tf = t.astype(np.float64)
        errs = []
        for i, s in enumerate(srcs):
            if s['session'] != sess:
                continue
            sl = slice(starts[i], ends[i])
            tq = eps[s['episode']]['start_ns'] + round(s['trim_start_s'] * 1e9) + ts_rel[sl] * 1e9
            if tq[0] < tf[0] or tq[-1] > tf[-1]:
                raise SystemExit(f'{sess} ep {s["episode"]}: steps outside the replayed range')
            k = np.clip(np.searchsorted(tf, tq), 1, len(tf) - 1)
            if not (ok[k] & ok[k - 1]).all():
                print(f'  warning: {sess} ep {s["episode"]}: {np.sum(~(ok[k] & ok[k - 1]))} steps in an observer gap')
            W[sl] = np.stack([np.interp(tq, tf, F[:, c]) for c in range(6)], 1)
            R[sl] = np.stack([np.interp(tq, tf, Rr[:, c]) for c in range(7)], 1)
            qj = np.stack([np.interp(tq, js[:, 0], js[:, 1 + c]) for c in range(7)], 1)
            errs.append(np.abs(qj - jpos[sl]).max())
        worst.append(max(errs))
        print(f'{sess}: {len(errs)} episodes, joint_pos alignment max error {max(errs):.2e} rad')

    if not np.isfinite(W).all():
        raise SystemExit('some steps got no observer value')
    if max(worst) > 1e-3:
        raise SystemExit(f'step alignment is off (joint_pos error {max(worst):.3g} rad); nothing written')

    comp = root['data/joint_pos'].compressor
    for k, arr in (('external_wrench', W), ('external_torque', R)):
        root['data'].array(k, arr, chunks=(100, arr.shape[1]), compressor=comp, overwrite=True)
    attrs = dict(root.attrs)
    attrs['external_wrench'] = ('residual momentum observer replayed offline from tau_cmd + joint_states '
                                '(scripts/replay_observer.py): force xyz [N] + torque xyz [Nm] at arm_right_7_link, '
                                'torso_lift_link axes, not zeroed')
    attrs['external_torque'] = 'observer residual per arm joint 1..7 [Nm]'
    attrs['observer_replay'] = dict(config=str(a.observer_config), urdf=str(a.urdf or XACRO), rate_hz=a.rate,
                                    added=datetime.datetime.now().isoformat(timespec='seconds'))
    root.attrs.put(attrs)
    print(f'wrote data/external_wrench {W.shape}, data/external_torque {R.shape}')
    f = W[:, :3]
    print(f'force per axis: median {np.median(f, 0).round(1)} N, p5 {np.percentile(f, 5, 0).round(1)}, '
          f'p95 {np.percentile(f, 95, 0).round(1)}')


if __name__ == '__main__':
    main()
