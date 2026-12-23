"""Fit the series-elastic (SEA) joint stiffness of the TIAGo Pro right arm from a posture-sweep session.

Each arm joint drives its link through a spring. /dynamic_joint_states gives, per actuator, the
motor-side angle (`position`) and the link-side angle (`absolute_position`); their difference is the
spring deflection d. The torque that reaches the link, after the gearbox friction, is

    tau_j = k_j * d_j + b_j  (+ h_j * s_j)

with s_j = +-1 the direction the joint approached the hold from (optional hysteresis term, --hysteresis).
In free air and at rest that torque equals the model's gravity torque g(q), so holding the arm still
in many postures gives (d, g) pairs per joint, and a least-squares fit gives k, b (and h).
This is the torque source a friction-free observer can use (calib/SEA_STIFFNESS.md).

What it does
  1. Reads /dynamic_joint_states (arm_right_N_actuator: position, absolute_position) and
     /robot_description (or --urdf), and the observer params (payload) from the session folder.
  2. Finds holds: link velocity below --still-rads for at least --min-hold-s; uses the middle of each
     hold. Per hold: mean deflection, mean link angles, g(q) from Pinocchio (same reduced model and
     payload as the observer).
  3. Fits each joint, with leave-one-hold-out cross-validation: torque RMS error, spread of k across
     folds. A joint is 'usable' when its deflection varies enough and the fit predicts held-out holds.
  4. Checks the result where it matters: held-out torque errors mapped to a force at the end effector
     (free air: should be ~0 N). With --mass-episodes, holds inside those episodes (a known mass
     hanging from the gripper, --mass-kg) are left out of the fit and must read Fz = -m g.

Output: --out (default calib/sea_stiffness.yaml) and a figure next to it.

Example:
    source /opt/ros/humble/setup.bash
    python3 scripts/fit_sea_stiffness.py ~/tiago_data/sea_calib/session_YYYYmmdd_HHMMSS \\
        --mass-episodes 3 --mass-kg 1.0
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pinocchio as pin
import yaml
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore, get_types_from_msg
from scipy.signal import butter, filtfilt, savgol_filter

from replay_observer import OBSERVER_YAML, build_model, load_params

G = 9.81


def typestore():
    ts = get_typestore(Stores.ROS2_HUMBLE)
    ts.register({
        **get_types_from_msg('string[] interface_names\nfloat64[] values', 'control_msgs/msg/InterfaceValue'),
        **get_types_from_msg('std_msgs/Header header\nstring[] joint_names\ncontrol_msgs/InterfaceValue[] '
                             'interface_values', 'control_msgs/msg/DynamicJointState')})
    return ts


def read_bag(bag, actuators):
    ts = typestore()
    rows, urdf, events = [], None, []
    with Reader(bag) as r:
        topics = {c.topic for c in r.connections}
        if '/dynamic_joint_states' not in topics:
            raise SystemExit(f'{bag} has no /dynamic_joint_states')
        conns = [c for c in r.connections
                 if c.topic in ('/dynamic_joint_states', '/robot_description', '/recording/episode_event')]
        for c, _, raw in r.messages(connections=conns):
            m = ts.deserialize_cdr(raw, c.msgtype)
            if c.topic == '/robot_description':
                urdf = m.data
            elif c.topic == '/recording/episode_event':
                events.append(json.loads(m.data))
            else:
                d = {j: dict(zip(iv.interface_names, iv.values)) for j, iv in zip(m.joint_names, m.interface_values)}
                if not all(a in d for a in actuators):
                    continue
                a = [d[x] for x in actuators]
                rows.append([m.header.stamp.sec * 10**9 + m.header.stamp.nanosec,
                             *[x['position'] for x in a], *[x['absolute_position'] for x in a]])
    A = np.array(rows)
    A = A[np.argsort(A[:, 0], kind='stable')]
    eps, open_ = {}, {}
    for e in events:
        if e['event'] == 'start':
            open_[e['episode']] = e['stamp_ns']
        elif e['event'] == 'end' and e['episode'] in open_:
            eps[e['episode']] = (open_.pop(e['episode']), e['stamp_ns'])
    return A, urdf, eps


def find_holds(t, ql, still, min_hold_s, trim_s):
    dt = np.median(np.diff(t)) / 1e9
    v = savgol_filter(ql, 11, 2, deriv=1, delta=dt, axis=0)
    s = np.abs(v).max(1) < still
    d = np.diff(np.r_[0, s.astype(np.int8), 0])
    holds = []
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if (t[b - 1] - t[a]) / 1e9 < min_hold_s:
            continue
        m = (t >= t[a] + trim_s * 1e9) & (t <= t[b - 1] - trim_s * 1e9)
        if m.sum() >= 5:
            holds.append((a, b, np.flatnonzero(m)))
    return holds


def session_rows(model, data, idx_q, idx_v, t, qm, ql, mode, a):
    """Rows for the fit. Returns dict of arrays: d (n,7) deflection, y (n,7) link torque from the
    model, s (n,7) direction feature, q (n,7) link angles, grp (n,) CV group, t (n,) stamps."""
    if mode == 'holds':
        rows = []
        for gi, (h0, h1, idx) in enumerate(find_holds(t, ql, a.still_rads, a.min_hold_s, a.trim_s)):
            q = np.zeros(model.nq); q[idx_q] = ql[idx].mean(0)
            k0 = np.searchsorted(t, t[h0] - 1e9)          # where the joints were 1 s before the hold
            rows.append(((qm[idx] - ql[idx]).mean(0), pin.computeGeneralizedGravity(model, data, q)[idx_v],
                         np.sign(ql[h0] - ql[max(k0, 0)]), ql[idx].mean(0), gi, t[idx].mean()))
        if not rows:
            return None
        d, y, s, q, g, tt = map(np.array, zip(*rows))
        return dict(d=d, y=y, s=s, q=q, grp=g, t=tt)
    # all samples: same low-pass on both sides, full inverse dynamics (gravity + inertia + Coriolis)
    dt = np.median(np.diff(t)) / 1e9
    bb, aa = butter(2, a.lowpass_hz / (0.5 / dt))
    qf = filtfilt(bb, aa, ql, axis=0)
    df = filtfilt(bb, aa, qm - ql, axis=0)
    v = savgol_filter(qf, 15, 3, deriv=1, delta=dt, axis=0)
    acc = savgol_filter(qf, 21, 3, deriv=2, delta=dt, axis=0)
    step = max(1, int(round(0.1 / dt)))                   # 10 Hz is plenty after a 3 Hz low-pass
    k = np.arange(0, len(t), step)
    y = np.zeros((len(k), 7))
    for i, kk in enumerate(k):
        q = np.zeros(model.nq); q[idx_q] = qf[kk]
        vv = np.zeros(model.nv); vv[idx_v] = v[kk]
        ac = np.zeros(model.nv); ac[idx_v] = acc[kk]
        y[i] = pin.rnea(model, data, q, vv, ac)[idx_v]
    grp = ((t[k] - t[0]) / 1e9 // a.block_s).astype(int)
    return dict(d=df[k], y=y, s=np.tanh(v[k] / 0.01), q=qf[k], grp=grp, t=t[k], speed=np.abs(v[k]).max(1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sessions', type=Path, nargs='+', help='session folder(s) (with bag/) or bag folder(s)')
    ap.add_argument('--urdf', type=Path, help='default: /robot_description from the bag')
    ap.add_argument('--observer-config', type=Path,
                    help='observer params (payload); default: the session\'s params dump, else the repo config')
    ap.add_argument('--mode', choices=['all', 'holds'], default='all',
                    help="all: every free-air sample against full inverse dynamics (default; continuous slow motion "
                         "is fine). holds: only still postures against gravity")
    ap.add_argument('--lowpass-hz', type=float, default=3.0, help='all mode: low-pass on angles and deflection')
    ap.add_argument('--block-s', type=float, default=20.0, help='all mode: cross-validation block length')
    ap.add_argument('--still-rads', type=float, default=0.004, help='holds mode: max link speed of a hold (rad/s)')
    ap.add_argument('--min-hold-s', type=float, default=1.0)
    ap.add_argument('--trim-s', type=float, default=0.3, help='holds mode: dropped at each end of a hold')
    ap.add_argument('--no-hysteresis', action='store_true',
                    help='do not fit the direction term h (velocity sign in all mode, approach direction in holds mode)')
    ap.add_argument('--mass-episodes', type=int, nargs='*', default=[],
                    help='episodes with a known mass hanging from the gripper (validation only)')
    ap.add_argument('--mass-sessions', type=Path, nargs='*', default=[],
                    help='whole recordings with the known mass hanging (validation only)')
    ap.add_argument('--mass-kg', type=float, default=0.0)
    ap.add_argument('--min-torque-std', type=float, default=0.5,
                    help='a joint must carry at least this much torque variation (Nm) to be used')
    ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1] / 'calib/sea_stiffness.yaml')
    a = ap.parse_args()
    hyst = not a.no_hysteresis

    R = []
    model = None
    for sess in [*a.sessions, *a.mass_sessions]:
        whole_mass = sess in a.mass_sessions
        bag = sess / 'bag' if (sess / 'bag').is_dir() else sess
        cfg = a.observer_config or next(iter(sorted(bag.parent.glob('residual_momentum_observer_right_params.yaml'))),
                                        OBSERVER_YAML)
        prm = load_params(cfg)
        actuators = [j.replace('_joint', '_actuator') for j in prm['joints']]
        A, urdf, eps = read_bag(bag, actuators)
        urdf = a.urdf.read_text() if a.urdf else urdf
        if urdf is None:
            raise SystemExit(f'{bag} has no /robot_description; pass --urdf calib/tiago_pro_robot_description.urdf')
        if model is None:
            model, ee_id, idx_q, idx_v = build_model(urdf, prm)
            data = model.createData()
            payload = prm['payload_mass']
        r = session_rows(model, data, idx_q, idx_v, A[:, 0], A[:, 1:8], A[:, 8:15], a.mode, a)
        if r is None:
            print(f'{sess}: no holds'); continue
        windows = [eps[e] for e in a.mass_episodes if e in eps]
        r['mass'] = np.array([whole_mass or any(s <= x <= e for s, e in windows) for x in r['t']])
        r['grp'] = r['grp'] + 10000 * len(R)
        R.append(r)
        print(f'{sess}: {len(A)} samples, {len(r["t"])} rows ({int(r["mass"].sum())} with the mass)')
    cat = {k: np.concatenate([r[k] for r in R]) for k in R[0] if all(k in r for r in R)}
    fit = ~cat['mass']
    D, Y, S, Q, GRP = cat['d'][fit], cat['y'][fit], cat['s'][fit], cat['q'][fit], cat['grp'][fit]
    groups = np.unique(GRP)
    if len(groups) < 5:
        raise SystemExit(f'only {len(groups)} cross-validation groups; record more (calib/SEA_STIFFNESS.md)')

    def design(j, rows):
        cols = [D[rows, j], np.ones(len(rows))]
        if hyst:
            cols.append(S[rows, j])
        return np.stack(cols, 1)

    res = {}
    pred_cv = np.zeros_like(Y)
    allr = np.arange(len(Y))
    for j in range(7):
        coef = np.linalg.lstsq(design(j, allr), Y[:, j], rcond=None)[0]
        ks = []
        for g in groups:              # leave one group (hold or time block) out
            te = allr[GRP == g]; tr = allr[GRP != g]
            c = np.linalg.lstsq(design(j, tr), Y[tr, j], rcond=None)[0]
            ks.append(c[0])
            pred_cv[te, j] = design(j, te) @ c
        cv_rms = float(np.sqrt(np.mean((pred_cv[:, j] - Y[:, j]) ** 2)))
        y_std = float(Y[:, j].std())
        k_spread = float(np.std(ks) / max(abs(coef[0]), 1e-9))
        rng_mrad = float(np.ptp(D[:, j]) * 1000)
        usable = coef[0] > 0 and y_std >= a.min_torque_std and cv_rms < 0.7 * y_std and k_spread < 0.1
        res[j] = dict(k_Nm_per_rad=float(coef[0]), b_Nm=float(coef[1]), h_Nm=float(coef[2]) if hyst else 0.0,
                      cv_rms_Nm=round(cv_rms, 3), torque_std_Nm=round(y_std, 3),
                      k_relative_spread=round(k_spread, 4), deflection_range_mrad=round(rng_mrad, 2),
                      usable=bool(usable))
        print(f'joint {j + 1}: k {coef[0]:8.0f} Nm/rad  b {coef[1]:+6.2f}' + (f'  h {coef[2]:+5.2f}' if hyst else '') +
              f' | held-out RMS {cv_rms:5.2f} Nm (torque std {y_std:5.2f}) | k spread {k_spread * 100:5.1f}% '
              f'| deflection range {rng_mrad:5.1f} mrad | {"usable" if usable else "NOT usable"}')

    W = np.array([1.0 if res[j]['usable'] else 0.0 for j in range(7)])
    if W.sum() < 3:
        raise SystemExit(f'only {int(W.sum())} usable joint(s): the sweep does not load the joints enough '
                         f'(see calib/SEA_STIFFNESS.md); nothing written')
    Wv = np.zeros(model.nv); Wv[idx_v] = W

    def force(qlink, r7):
        q = np.zeros(model.nq); q[idx_q] = qlink
        pin.computeJointJacobians(model, data, q); pin.updateFramePlacements(model, data)
        # force only (no moment): 3 unknowns from the usable joints (>= 3). A full 6D wrench from
        # 4 joints is underdetermined and its minimum-norm solution shrinks the force (the 765 g
        # check read 3.7 N that way, 8.1 N force-only).
        J = pin.getFrameJacobian(model, data, ee_id, pin.LOCAL_WORLD_ALIGNED)[:3]
        r = np.zeros(model.nv); r[idx_v] = r7
        return np.linalg.lstsq((J * Wv).T, Wv * r, rcond=None)[0]

    F = np.array([force(Q[i], Y[i] - pred_cv[i]) for i in range(len(Y))])
    Fn = np.linalg.norm(F, axis=1)
    print(f'free air, held out: force at the end effector |F| median {np.median(Fn):.1f} N, p90 '
          f'{np.percentile(Fn, 90):.1f} N, per-axis std {F.std(0).round(1)} N (joints used: '
          f'{[j + 1 for j in range(7) if W[j]]})')

    def tau_model(d, s):
        return np.array([res[j]['k_Nm_per_rad'] * d[j] + res[j]['b_Nm'] + res[j]['h_Nm'] * s[j] for j in range(7)])

    mass_report = None
    m = cat['mass'].copy()
    if a.mode == 'all' and m.any():
        m &= cat['speed'] < 0.02          # a swinging mass is not in the model: use the slow parts
    if m.any():
        Fm = np.array([force(cat['q'][i], cat['y'][i] - tau_model(cat['d'][i], cat['s'][i]))
                       for i in np.flatnonzero(m)])
        exp = -a.mass_kg * G
        print(f'known mass {a.mass_kg} kg ({int(m.sum())} rows): Fz median {np.median(Fm[:, 2]):+.1f} N '
              f'(expected {exp:+.1f}), |Fxy| median {np.median(np.linalg.norm(Fm[:, :2], axis=1)):.1f} N')
        mass_report = dict(mass_kg=a.mass_kg, rows=int(m.sum()), fz_median_N=round(float(np.median(Fm[:, 2])), 2),
                           fz_expected_N=round(exp, 2))

    out = dict(
        description='TIAGo Pro right-arm SEA joint torque: tau = k * (position - absolute_position) + b + h * dir, '
                    'from /dynamic_joint_states arm_right_N_actuator. dir = tanh(link velocity / 0.01 rad/s) in '
                    'mode all, approach direction in mode holds. Use only joints with usable: true.',
        mode=a.mode, lowpass_hz=a.lowpass_hz if a.mode == 'all' else None, hysteresis=hyst,
        sessions=[str(s) for s in a.sessions], mass_sessions=[str(s) for s in a.mass_sessions],
        rows_used=int(len(Y)), payload_kg=payload,
        joints={f'arm_right_{j + 1}_joint': res[j] for j in range(7)},
        check=dict(free_air_force_median_N=round(float(np.median(Fn)), 2),
                   free_air_force_p90_N=round(float(np.percentile(Fn, 90)), 2), known_mass=mass_report))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(out, open(a.out, 'w'), sort_keys=False)
    print(f'wrote {a.out}')

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 4, figsize=(18, 8))
        for j in range(7):
            x = ax.flat[j]
            x.scatter(D[:, j] * 1000, Y[:, j], s=4, c=S[:, j], cmap='coolwarm', vmin=-1, vmax=1, alpha=.6)
            xs = np.linspace(D[:, j].min(), D[:, j].max(), 2)
            x.plot(xs * 1000, res[j]['k_Nm_per_rad'] * xs + res[j]['b_Nm'], 'k')
            x.set_title(f'joint {j + 1}: k={res[j]["k_Nm_per_rad"]:.0f} Nm/rad, RMS {res[j]["cv_rms_Nm"]:.2f} Nm'
                        + ('' if res[j]['usable'] else ' (NOT usable)'), fontsize=9)
            x.set_xlabel('deflection (mrad)'); x.set_ylabel('model link torque (Nm)'); x.grid(alpha=.3)
        ax.flat[7].hist(Fn, bins=40); ax.flat[7].set_title('free-air force at EE, held out (N)')
        plt.tight_layout(); plt.savefig(a.out.with_suffix('.png'), dpi=80)
        print(f'wrote {a.out.with_suffix(".png")}  (dot colour: direction of motion)')
    except ImportError:
        pass


if __name__ == '__main__':
    main()
