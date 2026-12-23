"""Add contact labels and a touchdown-zeroed contact force to a zarr that has data/external_wrench.

The replayed observer force (scripts/add_observer_to_zarr.py) drifts by up to ~20 N while the arm
moves freely (the arm lags its target and joint friction holds it; the observer cannot see
friction). Zeroing at the episode start therefore fails when the approach is long. Here every
contact is zeroed just before its own touchdown instead, which leaves the force the contact added.

    data/tip_lid_gap            float32 (N,)    tip height above the lid's resting height (m);
                                                negative = lid pressed down
    data/contact                uint8   (N,)    1 where tip_lid_gap <= --contact-mm
    data/external_wrench_contact float32 (N, 6) external_wrench minus its mean over the --baseline-s
                                                before the touchdown of the current contact; 0 outside
                                                contact. +z: the lid pushes the tip up.

Tip: ee_pose (arm_right_7_link) + --tip offset. Lid resting height per episode: a YAML
(session -> episode -> z in torso_lift_link, null = use the session median), estimated from the
wrist depth camera. Contacts separated by less than --merge-s count as one press (one baseline).

Example:
    python3 scripts/add_contact_force_to_zarr.py ~/tiago_data/maniflow_data/lid_press/maniflow_20261217_curated.zarr \\
        --lid-rest ~/tiago_data/maniflow_data/lid_press/lid_rest.yaml
"""

import argparse
from pathlib import Path

import numpy as np
import yaml
import zarr

from tiago_bag_to_zarr import quat_to_matrix

TIP_DEFAULT = [-0.0018, -0.0013, 0.1989]   # closed-gripper tip in arm_right_7_link (see fit_lid_force.py)


def segments(mask):
    """(start, end) index pairs of runs of True, end exclusive."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('zarr', type=Path)
    ap.add_argument('--lid-rest', type=Path, required=True)
    ap.add_argument('--tip', type=float, nargs=3, default=TIP_DEFAULT)
    ap.add_argument('--contact-mm', type=float, default=5.0)
    ap.add_argument('--baseline-s', type=float, default=0.3)
    ap.add_argument('--merge-s', type=float, default=0.3)
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()

    root = zarr.open(str(a.zarr), 'r+')
    keys = ('tip_lid_gap', 'contact', 'external_wrench_contact')
    if any(k in root['data'] for k in keys) and not a.overwrite:
        raise SystemExit('contact arrays exist; pass --overwrite to replace them')
    if 'external_wrench' not in root['data']:
        raise SystemExit('run scripts/add_observer_to_zarr.py first')
    fps = float(root.attrs['fps'])
    srcs = root.attrs['episode_sources']
    ends = root['meta/episode_ends'][:]
    starts = np.r_[0, ends[:-1]]
    ee = root['data/ee_pose'][:].astype(np.float64)
    W = root['data/external_wrench'][:].astype(np.float64)
    rest_cfg = yaml.safe_load(open(a.lid_rest))
    tip = np.asarray(a.tip)

    R = np.stack([quat_to_matrix(q) for q in ee[:, 3:7]])
    tipz = ee[:, 2] + (R @ tip)[:, 2]
    gap = np.zeros(len(ee)); contact = np.zeros(len(ee), np.uint8); Wc = np.zeros_like(W)
    nb = max(1, int(round(a.baseline_s * fps))); merge = int(round(a.merge_s * fps))
    n_fallback = 0; n_press = 0
    for i, s in enumerate(srcs):
        sl = slice(starts[i], ends[i])
        per = rest_cfg[s['session']]
        rest = per.get(s['episode'])
        if rest is None:
            rest = float(np.median([v for v in per.values() if v is not None])); n_fallback += 1
        g = tipz[sl] - rest
        c = g <= a.contact_mm / 1000
        segs = segments(c)
        merged = []                       # join presses separated by a short lift
        for s0, s1 in segs:
            if merged and s0 - merged[-1][1] < merge:
                merged[-1] = (merged[-1][0], s1)
            else:
                merged.append((s0, s1))
        w = W[sl]; wc = np.zeros_like(w)
        for s0, s1 in merged:
            b0 = max(0, s0 - nb)
            base = w[b0:s0].mean(0) if s0 > 0 else w[0]
            wc[s0:s1] = w[s0:s1] - base
            n_press += 1
        wc[~c] = 0.0
        gap[sl] = g; contact[sl] = c; Wc[sl] = wc

    comp = root['data/joint_pos'].compressor
    root['data'].array('tip_lid_gap', gap.astype(np.float32), chunks=(1000,), compressor=comp, overwrite=True)
    root['data'].array('contact', contact, chunks=(1000,), compressor=comp, overwrite=True)
    root['data'].array('external_wrench_contact', Wc.astype(np.float32), chunks=(100, 6), compressor=comp,
                       overwrite=True)
    attrs = dict(root.attrs)
    attrs['contact_labels'] = dict(lid_rest=str(a.lid_rest), tip_in_ee_m=list(map(float, tip)),
                                   contact_mm=a.contact_mm, baseline_s=a.baseline_s, merge_s=a.merge_s,
                                   note='external_wrench_contact = external_wrench minus its mean just before '
                                        'touchdown of each press; 0 outside contact')
    root.attrs.put(attrs)
    fz = Wc[contact.astype(bool), 2]
    print(f'{len(srcs)} episodes ({n_fallback} with the session-median lid height), {n_press} presses, '
          f'contact {contact.mean() * 100:.0f}% of steps')
    print(f'contact Fz: median {np.median(fz):+.1f} N, p10 {np.percentile(fz, 10):+.1f}, p90 {np.percentile(fz, 90):+.1f}')
    for lo, hi in [(-5, 0), (0, 4), (4, 8), (8, 12), (12, 30)]:
        m = contact.astype(bool) & (-gap * 1000 >= lo) & (-gap * 1000 < hi)
        if m.any():
            print(f'  pressed {lo:+3d}..{hi:+3d} mm: n={m.sum():5d}  Fz median {np.median(Wc[m, 2]):+6.1f} N  '
                  f'IQR {np.percentile(Wc[m, 2], 25):+.1f}..{np.percentile(Wc[m, 2], 75):+.1f}')
    print(f'corr(depth, Fz) in contact: {np.corrcoef(-gap[contact.astype(bool)], fz)[0, 1]:.2f}')


if __name__ == '__main__':
    main()
