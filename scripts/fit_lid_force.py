"""Fit a lid-press force model (force from lid depression) against the residual momentum observer.

The pressed lid is spring-loaded: while the tip pushes it down, the contact force is a function
of how far the lid is depressed (plus damping and friction). Older sessions have no force
measurement, only the tip height, so this script fits that function on a calibration session
recorded WITH the observer and writes a model that can be applied to the older data.

Calibration protocol: calib/LID_FORCE.md.

What it does
  1. Reads /recording/ee_pose (header stamps) and the observer's external_wrench (header stamps)
     and resamples both at 100 Hz. Tip height = EE pose + tip offset (--tip, arm_right_7_link frame).
     The observer wrench is in base_footprint, whose axes match torso_lift_link (identity rotations),
     so force.z is the vertical force; +z = the lid pushing the tip up.
  2. Finds the presses from the force: the force minus a slow baseline (rolling low percentile)
     above --on-n. Each press gets its own baseline from the hover just before it, so observer drift
     and payload error cancel.
  3. Lid rest height = tip height at touchdown (median over presses). Presses that touch down far
     below the lid (> 5 cm) are table touches; they are only reported (a check of the tip offset).
  4. Fits, on the contact samples, depression d = rest - tip_z (mm) and its rate dd (mm/s):
        linear     F = F0 + k d
        quadratic  F = F0 + k d + k2 d^2
        full       F = F0 + k d + k2 d^2 + c dd + h sign(dd)
     Every feature is passed through the observer's own first-order lag (time constant
     1/observer_gain) so the model sees the same filtering as the measurement. The time offset
     between the two streams is searched over +-100 ms. Each model is cross-validated by press
     (5 folds): RMS error, R^2, and per-press impulse and peak-force errors.
  5. Optional (--vision): estimates the lid rest height from the wrist depth camera during the
     hovers, the way it is estimated for sessions without the observer, and stores the offset
     between that estimate and the touchdown height (vision_lid_offset_m).

Output: a YAML model (--out, default calib/lid_force_model.yaml) and a figure next to it.

Example:
    python3 scripts/fit_lid_force.py ~/tiago_data/lid_force_calib/session_YYYYmmdd_HHMMSS \\
        --calibration calib/cameras.yaml --vision
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

from tiago_bag_to_zarr import TOPIC_EE, make_quats_continuous, quat_to_matrix, session_bag, stamp_ns

OBSERVER = 'residual_momentum_observer_right'
# tip of the closed gripper in arm_right_7_link, from the wrist-camera tip pixel (session 20261215)
TIP_DEFAULT = [-0.0018, -0.0013, 0.1989]
RATE = 100.0


def quat_rotate(q, v):
    """(N, 4) xyzw quaternions applied to a fixed vector v."""
    return np.einsum('nij,j->ni', np.stack([quat_to_matrix(x) for x in q]), v)


def read_bag(bag, observer):
    ts = get_typestore(Stores.ROS2_HUMBLE)
    topic_w = f'/{observer}/external_wrench'
    ee, wr = [], []
    with Reader(bag) as r:
        topics = {c.topic for c in r.connections}
        for t in (TOPIC_EE, topic_w):
            if t not in topics:
                raise SystemExit(f'{bag} has no {t}; record with the rebuilt record_demos.launch.py '
                                 f'and the observer active (calib/LID_FORCE.md)')
        conns = [c for c in r.connections if c.topic in (TOPIC_EE, topic_w)]
        for c, _, raw in r.messages(connections=conns):
            m = ts.deserialize_cdr(raw, c.msgtype)
            if c.topic == TOPIC_EE:
                p = m.pose
                ee.append([stamp_ns(m.header), p.position.x, p.position.y, p.position.z,
                           p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w])
            else:
                f, tq = m.wrench.force, m.wrench.torque
                wr.append([stamp_ns(m.header), f.x, f.y, f.z, tq.x, tq.y, tq.z])
    ee, wr = np.array(ee), np.array(wr)
    ee, wr = ee[np.argsort(ee[:, 0])], wr[np.argsort(wr[:, 0])]
    if len(ee) < 100 or len(wr) < 100:
        raise SystemExit(f'too few samples: ee_pose {len(ee)}, external_wrench {len(wr)}')
    return ee, wr


def observer_gain(session_dir, default):
    """observer_gain from the parameter dump record_demos writes into the session, if present."""
    f = session_dir / f'{OBSERVER}_params.yaml'
    if f.exists():
        try:
            p = yaml.safe_load(open(f))
            return float(next(iter(p.values()))['ros__parameters']['observer_gain']), str(f)
        except Exception:  # noqa: BLE001  any malformed dump: fall back
            pass
    return default, None


def lowpass(x, tau, dt):
    """First-order lag y' = (x - y) / tau, the observer's own residual dynamics."""
    if tau <= 0:
        return np.asarray(x, float).copy()
    from scipy.signal import lfilter
    a = dt / (tau + dt)
    x = np.asarray(x, float)
    return lfilter([a], [1, a - 1], x, zi=[(1 - a) * x[0]])[0]


def rolling_percentile(x, win, q):
    """Percentile over a centred window (computed on a 10x decimated copy for speed)."""
    step = 10
    xs = x[::step]
    h = max(1, win // step // 2)
    out = np.array([np.percentile(xs[max(0, i - h):i + h + 1], q) for i in range(len(xs))])
    return np.interp(np.arange(len(x)), np.arange(len(xs)) * step, out)


def segments(mask, min_len):
    """[start, end) index pairs of True runs at least min_len long."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    s, e = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    keep = (e - s) >= min_len
    return list(zip(s[keep], e[keep]))


def find_presses(t, F, tip_z, on_n, off_n, hover_s):
    """Presses from the force: hysteresis thresholds on F minus a slow baseline."""
    n = len(F)
    base = rolling_percentile(F, int(6 * RATE), 20)
    rel = F - base
    on = np.zeros(n, bool)
    state = False
    for i in range(n):
        state = rel[i] > (off_n if state else on_n)
        on[i] = state
    presses = []
    for s, e in segments(on, int(0.1 * RATE)):
        # walk the start back to where the force left its baseline (touchdown)
        while s > 0 and rel[s - 1] > 0.3 * on_n:
            s -= 1
        h0, h1 = s - int(hover_s * RATE), s - int(0.15 * RATE)
        if h0 < 0:
            continue
        presses.append(dict(s=s, e=e, base=float(np.median(F[h0:h1])),
                            z_touch=float(tip_z[s]), hover_z=float(np.median(tip_z[h0:h1]))))
    return presses


def design(d, dd, kind):
    """Model columns; every term is switched off while the tip is above the lid (d <= 0)."""
    c = (d > 0).astype(float)
    d = np.clip(d, 0, None)
    cols = {'linear': [c, d], 'quadratic': [c, d, d ** 2],
            'full': [c, d, d ** 2, c * dd, c * np.tanh(dd / 2.0)]}[kind]  # tanh: smooth sign, 2 mm/s
    return np.stack(cols, 1)


NAMES = {'linear': ['F0', 'k'], 'quadratic': ['F0', 'k', 'k2'], 'full': ['F0', 'k', 'k2', 'c', 'h']}


def fit_eval(kind, X, y, groups, t, fold_of):
    """Least squares + 5-fold cross-validation by press."""
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    pred_cv = np.empty_like(y)
    for f in np.unique(fold_of[groups]):
        te = fold_of[groups] == f
        c = np.linalg.lstsq(X[~te], y[~te], rcond=None)[0]
        pred_cv[te] = X[te] @ c
    res = y - pred_cv
    imp_err, peak_err = [], []
    for g in np.unique(groups):
        m = groups == g
        tt = t[m]
        imp_m = np.trapz(y[m], tt)
        if imp_m > 0.2:
            imp_err.append((np.trapz(pred_cv[m], tt) - imp_m) / imp_m)
            peak_err.append((pred_cv[m].max() - y[m].max()) / max(y[m].max(), 1e-6))
    return dict(coef=coef, pred_cv=pred_cv,
                rms_n=float(np.sqrt(np.mean(res ** 2))),
                r2=float(1 - np.sum(res ** 2) / np.sum((y - y.mean()) ** 2)),
                impulse_err_pct=float(np.median(np.abs(imp_err)) * 100) if imp_err else float('nan'),
                impulse_bias_pct=float(np.median(imp_err) * 100) if imp_err else float('nan'),
                peak_err_pct=float(np.median(np.abs(peak_err)) * 100) if peak_err else float('nan'))


def vision_lid_heights(bag, calib, ee, t_grid, tip_z, presses, rest_z):
    """Lid height from the wrist depth (as for the old sessions) during the hovers before presses."""
    import cv2
    from tiago_pointcloud import PointCloudBuilder, decode_compressed_depth
    ts = get_typestore(Stores.ROS2_HUMBLE)
    B = PointCloudBuilder(calib)
    rays, sc, X = B.rays['wrist'], B.scale['wrist'], B.X
    topic_c = '/wrist/color/image_rect_raw/compressed'
    topic_d = '/wrist/aligned_depth_to_color/image_raw/compressedDepth'
    windows = [(t_grid[max(p['s'] - int(1.0 * RATE), 0)], t_grid[p['s'] - int(0.15 * RATE)]) for p in presses]
    rng = np.random.default_rng(0)
    with Reader(bag) as r:
        # gripper silhouette: pixels dark in nearly every frame
        cc = [c for c in r.connections if c.topic == topic_c]
        n = sum(c.msgcount for c in cc)
        imgs = []
        for k, (c, _, raw) in enumerate(r.messages(connections=cc)):
            if k % max(1, n // 150):
                continue
            m = ts.deserialize_cdr(raw, c.msgtype)
            imgs.append(cv2.imdecode(np.frombuffer(bytes(m.data), np.uint8), cv2.IMREAD_GRAYSCALE))
        dark = (np.array(imgs) < 60).mean(0) > 0.9
        mask = cv2.dilate(dark.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
        dc = [c for c in r.connections if c.topic == topic_d]
        if not dc:
            print('  --vision: no wrist depth in the bag, skipped')
            return None
        heights = []
        for (w0, w1) in windows:
            for c, _, raw in r.messages(connections=dc, start=int(w0 * 1e9), stop=int(w1 * 1e9)):
                m = ts.deserialize_cdr(raw, c.msgtype)
                tw = stamp_ns(m.header)
                i = np.clip(np.searchsorted(ee[:, 0], tw), 0, len(ee) - 1)
                T = np.eye(4)
                T[:3, :3] = quat_to_matrix(ee[i, 4:8])
                T[:3, 3] = ee[i, 1:4]
                T = T @ X
                dep = decode_compressed_depth(bytes(m.data)).astype(float)
                v, u = np.nonzero((dep > 0) & ~mask)
                z = dep[v, u] * sc
                ok = (z > 0.07) & (z < 0.45)
                P = np.column_stack([rays[v[ok], u[ok]] * z[ok, None], z[ok]]) @ T[:3, :3].T + T[:3, 3]
                Q = P[np.abs(P[:, 2] - rest_z) < 0.03]          # within 3 cm of the touchdown height
                if len(Q) < 500:
                    continue
                best = None
                for _ in range(150):
                    s = Q[rng.choice(len(Q), 3, replace=False)]
                    nrm = np.cross(s[1] - s[0], s[2] - s[0])
                    nn = np.linalg.norm(nrm)
                    if nn < 1e-9:
                        continue
                    nrm = nrm / nn * np.sign(nrm[2] if nrm[2] != 0 else 1)
                    if nrm[2] < np.cos(np.radians(15)):
                        continue
                    cnt = np.sum(np.abs(Q @ nrm - nrm @ s[0]) < 0.003)
                    if best is None or cnt > best[0]:
                        best = (cnt, nrm, nrm @ s[0])
                if best is None or best[0] < 800:
                    continue
                _, nrm, dd = best
                heights.append(float(np.median(Q[np.abs(Q @ nrm - dd) < 0.004][:, 2])))
    return np.array(heights)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('session', type=Path, help='calibration session directory (holds bag/) or a bag directory')
    ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parent.parent / 'calib' / 'lid_force_model.yaml')
    ap.add_argument('--tip', type=float, nargs=3, default=TIP_DEFAULT, metavar=('X', 'Y', 'Z'),
                    help='gripper tip in arm_right_7_link, m (default: %(default)s)')
    ap.add_argument('--observer', default=OBSERVER)
    ap.add_argument('--observer-gain', type=float, default=20.0,
                    help="observer K [1/s] if the session has no <observer>_params.yaml (default 20)")
    ap.add_argument('--on-n', type=float, default=1.5, help='press detection: force above baseline, N')
    ap.add_argument('--off-n', type=float, default=0.8, help='press end: force above baseline, N')
    ap.add_argument('--hover-s', type=float, default=0.8, help='hover before each press used as its baseline, s')
    ap.add_argument('--model', choices=['linear', 'quadratic', 'full', 'best'], default='best',
                    help='model written as the default one (best: lowest cross-validated RMS)')
    ap.add_argument('--fit-lag', action='store_true',
                    help='also fit a pose -> wrench time offset (only for clock problems; it trades off '
                         'against the damping term)')
    ap.add_argument('--calibration', type=Path, help='cameras.yaml, needed for --vision')
    ap.add_argument('--vision', action='store_true',
                    help='also estimate the lid height from the wrist depth and store its offset')
    args = ap.parse_args()

    bag = session_bag(args.session)
    session_dir = bag.parent if bag.name == 'bag' else bag
    tip = np.asarray(args.tip)
    K, gain_src = observer_gain(session_dir, args.observer_gain)
    tau = 1.0 / K
    print(f'observer_gain {K:g} 1/s ({gain_src or "default"}): lag time constant {tau * 1000:.0f} ms')

    ee, wr = read_bag(bag, args.observer)
    t0 = max(ee[0, 0], wr[0, 0])
    t1 = min(ee[-1, 0], wr[-1, 0])
    t = np.arange(t0, t1, 1e9 / RATE)
    q = make_quats_continuous(ee[:, 4:8])
    qg = np.stack([np.interp(t, ee[:, 0], q[:, k]) for k in range(4)], 1)
    qg /= np.linalg.norm(qg, axis=1, keepdims=True)
    pg = np.stack([np.interp(t, ee[:, 0], ee[:, 1 + k]) for k in range(3)], 1)
    tip_z = pg[:, 2] + quat_rotate(qg, tip)[:, 2]
    F_raw = np.interp(t, wr[:, 0], wr[:, 3])
    ts_s = (t - t0) / 1e9
    gap = np.diff(ee[:, 0]).max() / 1e6, np.diff(wr[:, 0]).max() / 1e6
    print(f'{ts_s[-1]:.0f} s of data; largest gaps: ee_pose {gap[0]:.0f} ms, wrench {gap[1]:.0f} ms')

    presses = find_presses(ts_s, F_raw, tip_z, args.on_n, args.off_n, args.hover_s)
    if not presses:
        raise SystemExit('no presses found; check the force sign and --on-n')
    z_touch = np.array([p['z_touch'] for p in presses])
    lid_like = z_touch > np.median(z_touch) - 0.05
    table = [p for p, ok in zip(presses, lid_like) if not ok]
    presses = [p for p, ok in zip(presses, lid_like) if ok]
    rest = float(np.median([p['z_touch'] for p in presses]))
    spread = np.percentile([p['z_touch'] for p in presses], [10, 90]) - rest
    print(f'{len(presses)} lid presses; lid rest height (tip z at touchdown) {rest * 1000:.1f} mm '
          f'(p10/p90 {spread[0] * 1000:+.1f}/{spread[1] * 1000:+.1f} mm)')
    if table:
        tz = np.array([p['z_touch'] for p in table])
        print(f'{len(table)} table touches: tip z at touchdown {np.median(tz) * 1000:.1f} mm '
              f'(compare with the table height; a mismatch means the tip offset is off)')

    # contact samples, per-press baseline removed
    d_all = (rest - tip_z) * 1000.0                          # mm, > 0 = lid pushed down
    dd_all = np.gradient(lowpass(d_all, 0.02, 1 / RATE), 1 / RATE)  # mm/s
    idx, grp, y = [], [], []
    pad = int(0.3 * RATE)                                     # keep the lag tail after release
    for g, p in enumerate(presses):
        sl = np.arange(max(p['s'] - pad, 0), min(p['e'] + pad, len(t)))
        idx.append(sl)
        grp.append(np.full(len(sl), g))
        y.append(F_raw[sl] - p['base'])
    idx, grp, y = np.concatenate(idx), np.concatenate(grp), np.concatenate(y)
    if np.median(y) < 0:
        print('WARNING: the force falls during presses; flipping the sign (observer convention?)')
        y = -y
        F_raw = -F_raw
    rng = np.random.default_rng(0)
    fold_of = rng.permutation(len(presses)) % 5

    # Touchdown is found from the (lagged) force, so it comes out late and the rest height low.
    # Refine the rest height over +-4 mm with the full model; the on/off switch at d = 0 makes it
    # identifiable. Both streams carry robot-clock header stamps, so the time offset is taken as 0:
    # a time offset is nearly indistinguishable from the damping / friction terms (lid friction makes
    # the force lead the depression). --fit-lag searches it too (+-100 ms), for clock problems.
    def cv_free_r2(rest_try, lag, kind='full'):
        dz = (rest_try - tip_z) * 1000.0
        ddz = np.gradient(lowpass(dz, 0.02, 1 / RATE), 1 / RATE)
        jj = np.clip(idx - lag, 0, len(t) - 1)
        Xf = np.stack([lowpass(col, tau, 1 / RATE) for col in design(dz, ddz, kind).T], 1)[jj]
        c = np.linalg.lstsq(Xf, y, rcond=None)[0]
        return 1 - np.sum((y - Xf @ c) ** 2) / np.sum((y - y.mean()) ** 2)
    lags = range(-10, 11, 2) if args.fit_lag else [0]
    _, off0, lag0 = max((cv_free_r2(rest + o / 1000, lag), o, lag) for o in np.arange(-4, 4.01, 0.5) for lag in lags)
    lags = range(lag0 - 2, lag0 + 3) if args.fit_lag else [0]
    best_r2, off, best_lag = max((cv_free_r2(rest + o / 1000, lag), o, lag)
                                 for o in np.arange(off0 - 0.5, off0 + 0.51, 0.1) for lag in lags)
    rest_touch, rest = float(rest), float(rest + off / 1000)
    lag_ms = best_lag * 1000 / RATE
    print(f'refined lid rest height {rest * 1000:.1f} mm ({off:+.1f} mm vs touchdown)'
          + (f', pose -> wrench time offset {lag_ms:+.0f} ms' if args.fit_lag else '')
          + ('  <- at the search limit, check the clocks' if abs(best_lag) >= 10 else ''))
    j = np.clip(idx - best_lag, 0, len(t) - 1)
    d_all = (rest - tip_z) * 1000.0
    dd_all = np.gradient(lowpass(d_all, 0.02, 1 / RATE), 1 / RATE)

    results = {}
    for kind in ('linear', 'quadratic', 'full'):
        Xfull = design(d_all, dd_all, kind)
        Xf = np.stack([lowpass(col, tau, 1 / RATE) for col in Xfull.T], 1)[j]
        results[kind] = fit_eval(kind, Xf, y, grp, ts_s[idx], fold_of)
        r = results[kind]
        print(f'  {kind:9s} ' + ' '.join(f'{n}={v:+.3f}' for n, v in zip(NAMES[kind], r['coef']))
              + f' | CV RMS {r["rms_n"]:.2f} N, R^2 {r["r2"]:.3f}, per-press impulse error {r["impulse_err_pct"]:.0f}% '
                f'(bias {r["impulse_bias_pct"]:+.0f}%), peak error {r["peak_err_pct"]:.0f}%')
    chosen = min(results, key=lambda k: results[k]['rms_n']) if args.model == 'best' else args.model
    print(f'default model: {chosen}')

    vision = None
    if args.vision:
        if args.calibration is None:
            raise SystemExit('--vision needs --calibration calib/cameras.yaml')
        h = vision_lid_heights(bag, args.calibration, ee, t / 1e9, tip_z, presses, rest)  # vs refined rest
        if h is not None and len(h):
            vision = dict(n_frames=int(len(h)), median_m=float(np.median(h)),
                          offset_m=float(np.median(h) - rest),
                          spread_p10_p90_m=[float(x) for x in np.percentile(h - rest, [10, 90])])
            print(f'wrist-depth lid height: {len(h)} frames, offset vs touchdown {vision["offset_m"] * 1000:+.1f} mm '
                  f'(p10/p90 {vision["spread_p10_p90_m"][0] * 1000:+.1f}/{vision["spread_p10_p90_m"][1] * 1000:+.1f})')

    out = dict(
        description='Lid-press force from depression d = lid_rest_z - tip_z (mm, clipped at 0) and its rate dd '
                    '(mm/s): F [N, upward on the tip] = [d > 0] (F0 + k d + k2 d^2 + c dd + h tanh(dd/2)). '
                    'Terms absent from a model are 0; F = 0 for d <= 0. Apply only while the tip is over the lid. Fitted against the residual momentum observer '
                    '(per-press hover baseline removed), features passed through the observer lag.',
        session=str(session_dir.resolve()),
        tip_in_ee_m=[float(x) for x in tip],
        lid_rest_z_m=rest,
        lid_touchdown_z_m=rest_touch,
        observer=dict(name=args.observer, gain=K, lag_time_constant_s=tau, pose_to_wrench_offset_ms=lag_ms),
        n_presses=len(presses),
        default_model=chosen,
        models={k: dict(**{n: float(v) for n, v in zip(NAMES[k], r['coef'])},
                        cv_rms_n=r['rms_n'], cv_r2=r['r2'], impulse_err_pct=r['impulse_err_pct'],
                        impulse_bias_pct=r['impulse_bias_pct'], peak_err_pct=r['peak_err_pct'])
                for k, r in results.items()},
    )
    if vision:
        out['vision_lid_offset_m'] = vision['offset_m']
        out['vision'] = vision
    args.out.parent.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(out, open(args.out, 'w'), sort_keys=False)
    print(f'wrote {args.out}')

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(14, 8))
        r = results[chosen]
        ax[0].plot(ts_s[idx], y, '.', ms=1.5, label='observer (press baseline removed)')
        ax[0].plot(ts_s[idx], r['pred_cv'], '.', ms=1.5, label=f'{chosen} model (cross-validated)')
        ax[0].set_xlabel('s')
        ax[0].set_ylabel('N')
        ax[0].legend()
        ax[1].scatter(d_all[j], y, s=1, alpha=.3)
        ax[1].set_xlabel('lid depression (mm)')
        ax[1].set_ylabel('observer force (N)')
        fig.tight_layout()
        fig.savefig(args.out.with_suffix('.png'), dpi=80)
        print(f'wrote {args.out.with_suffix(".png")}')
    except ImportError:
        pass
    print(json.dumps({k: round(v['rms_n'], 2) for k, v in results.items()}))


if __name__ == '__main__':
    main()
