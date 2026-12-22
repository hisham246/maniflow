"""Replay the residual momentum observer offline on a recorded session (no observer topic needed).

The demo sessions recorded the joint states and the torque the Cartesian impedance controller
commanded (/cartesian_impedance_controller_right/tau_cmd, ~180 Hz), but not the observer's output.
The observer (tiago_pro_custom_controllers/src/ResidualMomentumObserver.cpp) has a 'command' torque
source that uses exactly that topic, so it can be rerun afterwards. This is a line-by-line port of
its update():

    p     = M(q) v_f                                   (v_f: joint velocity, 1st-order low-pass)
    beta  = g(q) - C(q, v_f)^T v_f
    r     = K_O (p - p0 - integral(tau - beta + r) dt) (trapezoidal integration)
    F     = (J W J^T + lambda I)^-1 J W (r - r0)       (J at the ee frame, LOCAL_WORLD_ALIGNED)

Same model (URDF reduced to the 7 arm joints, other joints locked at neutral, payload point mass),
same gains, filter, damping and joint weights, read from the observer's yaml.

Differences from the live observer:
  * Torque is the COMMANDED torque. On the robot the observer runs on measured motor current
    ('measured' source); joint friction and torque-tracking error make the two differ. The size of
    that difference has to be measured on a session where both are recorded (calib/LID_FORCE.md).
  * It runs on a fixed grid (--rate, default 200 Hz) instead of the controller rate. Joint positions
    and velocities (/joint_states, 50 Hz) are interpolated linearly; the torque is held (zero-order),
    as the live observer holds the last tau_cmd message.
  * Where either input has a gap (joint states > 0.1 s apart, torque older than 0.2 s) the observer
    is re-initialised, as the live one does.
  * No zeroing: r0 = 0. Subtract a free-space baseline (e.g. the start of each episode) downstream.

Output (npz, at --out-rate): t_ns, force (N,3) and torque (N,3) in the URDF root frame
(base_footprint; axes match torso_lift_link), tau_ext (N,7) = r, valid (N,) bool.

Needs pinocchio: run on the host after `source /opt/ros/humble/setup.bash`.

Example:
    source /opt/ros/humble/setup.bash
    python3 scripts/replay_observer.py ~/tiago_data/maniflow_data/lid_press/session_20261217_124024 \\
        --urdf tiago_pro.urdf --out /tmp/observer_124024.npz
"""

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
import pinocchio as pin
import yaml
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

CONTROL_WS = Path.home() / 'hisham/tiago_control_ws/src/tiago_pro_custom_controllers'
OBSERVER_YAML = CONTROL_WS / 'config/residual_momentum_observer_right.yaml'
XACRO = Path.home() / 'hisham/tiago_ws/src/tiago_pro_robot/tiago_pro_description/robots/tiago_pro.urdf.xacro'
TOPIC_JS = '/joint_states'
TOPIC_TAU = '/cartesian_impedance_controller_right/tau_cmd'
JS_GAP_S = 0.1           # the live observer re-inits when dt > 0.1 s
TAU_TIMEOUT_S = 0.2      # torque_command_timeout_s


def stamp_ns(h):
    return h.stamp.sec * 1_000_000_000 + h.stamp.nanosec


def load_params(path):
    p = yaml.safe_load(open(path))
    p = next(iter(p.values()))['ros__parameters']
    n = len(p['joint_state_names'])
    return dict(
        joints=p['joint_state_names'], ee=p['ee_name'],
        payload_mass=p.get('payload_mass', 0.0), payload_com=p.get('payload_com', [0, 0, 0]),
        payload_frame=p.get('payload_frame', '') or p['ee_name'],
        gain=p['observer_gain'], fc=p.get('velocity_filter_cutoff_hz', 0.0),
        damping=p.get('wrench_damping', 1e-3),
        weights=p.get('wrench_joint_weights') or [1.0] * n,
        torque_topic=p.get('torque_command_topic', TOPIC_TAU))


def build_model(urdf_xml, prm):
    full = pin.buildModelFromXML(urdf_xml)                     # fixed base, like the C++
    for j in prm['joints']:
        if not full.existJointName(j):
            raise SystemExit(f'joint {j} not in the URDF')
    lock = [jid for jid in range(1, full.njoints) if full.names[jid] not in prm['joints']]
    model = pin.buildReducedModel(full, lock, pin.neutral(full))
    assert model.nq == model.nv == len(prm['joints']), (model.nq, model.nv)
    if prm['payload_mass'] > 0:
        fr = model.frames[model.getFrameId(prm['payload_frame'])]
        model.appendBodyToJoint(
            fr.parentJoint, pin.Inertia(prm['payload_mass'], np.array(prm['payload_com'], float),
                                        np.zeros((3, 3))), fr.placement)
    idx_v = [model.joints[model.getJointId(j)].idx_v for j in prm['joints']]
    idx_q = [model.joints[model.getJointId(j)].idx_q for j in prm['joints']]
    return model, model.getFrameId(prm['ee']), np.array(idx_q), np.array(idx_v)


def read_session(bag, joints, torque_topic):
    ts = get_typestore(Stores.ROS2_HUMBLE)
    js, tau = [], []
    with Reader(bag) as r:
        conns = [c for c in r.connections if c.topic in (TOPIC_JS, torque_topic)]
        if {c.topic for c in conns} != {TOPIC_JS, torque_topic}:
            raise SystemExit(f'{bag} needs {TOPIC_JS} and {torque_topic}')
        idx = {}
        for c, _, raw in r.messages(connections=conns):
            m = ts.deserialize_cdr(raw, c.msgtype)
            key = (c.topic, tuple(m.name))
            if key not in idx:
                idx[key] = [list(m.name).index(j) for j in joints]
            k = idx[key]
            if c.topic == TOPIC_JS:
                js.append([stamp_ns(m.header), *np.asarray(m.position)[k], *np.asarray(m.velocity)[k]])
            else:
                tau.append([stamp_ns(m.header), *np.asarray(m.effort)[k]])
    js, tau = np.array(js), np.array(tau)
    js = js[np.argsort(js[:, 0], kind='stable')]
    tau = tau[np.argsort(tau[:, 0], kind='stable')]
    return js, tau


def replay(model, ee_id, idx_q, idx_v, prm, js, tau, rate, t0=None, t1=None):
    n = len(idx_v)
    data = model.createData()
    dt = 1.0 / rate
    t0 = max(js[0, 0], tau[0, 0]) if t0 is None else t0
    t1 = min(js[-1, 0], tau[-1, 0]) if t1 is None else t1
    grid = np.arange(t0, t1, dt * 1e9)

    # inputs on the grid
    q = np.stack([np.interp(grid, js[:, 0], js[:, 1 + i]) for i in range(n)], 1)
    v = np.stack([np.interp(grid, js[:, 0], js[:, 1 + n + i]) for i in range(n)], 1)
    k_tau = np.searchsorted(tau[:, 0], grid, side='right') - 1           # last message so far
    tau_ok = (k_tau >= 0) & ((grid - tau[np.maximum(k_tau, 0), 0]) <= TAU_TIMEOUT_S * 1e9)
    u_tau = tau[np.maximum(k_tau, 0), 1:]
    # joint-state gap: grid point inside an interval longer than JS_GAP_S
    k_js = np.clip(np.searchsorted(js[:, 0], grid, side='right'), 1, len(js) - 1)
    js_ok = (js[k_js, 0] - js[k_js - 1, 0]) <= JS_GAP_S * 1e9
    ok = tau_ok & js_ok & np.isfinite(u_tau).all(1) & np.isfinite(q).all(1) & np.isfinite(v).all(1)

    W = np.asarray(prm['weights'], float)
    Wv = np.zeros(model.nv); Wv[idx_v] = W
    alpha = dt / (dt + 1.0 / (2 * np.pi * prm['fc'])) if prm['fc'] > 0 else 1.0
    K = prm['gain']

    R = np.zeros((len(grid), n)); F = np.zeros((len(grid), 6))
    qq = np.zeros(model.nq); vr = np.zeros(model.nv); tm = np.zeros(model.nv)
    first = True
    for k in range(len(grid)):
        if not ok[k]:
            first = True
            continue
        qq[idx_q] = q[k]; vr[idx_v] = v[k]; tm[idx_v] = u_tau[k]
        if first:
            vf = vr.copy()
        else:
            vf = vf + alpha * (vr - vf)
        M = pin.crba(model, data, qq)
        M = np.triu(M) + np.triu(M, 1).T
        C = pin.computeCoriolisMatrix(model, data, qq, vf)
        g = pin.computeGeneralizedGravity(model, data, qq)
        p = M @ vf
        beta = g - C.T @ vf
        if first:
            p0 = p.copy(); u_prev = tm - beta; integ = np.zeros(model.nv); r = np.zeros(model.nv)
            first = False
        else:
            u = tm - beta + r
            integ += 0.5 * (u_prev + u) * dt
            u_prev = u
            r = K * (p - p0 - integ)
        pin.computeJointJacobians(model, data, qq)
        pin.updateFramePlacements(model, data)
        J = pin.getFrameJacobian(model, data, ee_id, pin.LOCAL_WORLD_ALIGNED)
        A = (J * Wv) @ J.T + prm['damping'] * np.eye(6)
        F[k] = np.linalg.solve(A, J @ (Wv * r))
        R[k] = r[idx_v]
    return grid.astype(np.int64), F, R, ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('session', type=Path, help='session folder (with bag/) or a bag folder')
    ap.add_argument('--urdf', type=Path, help='robot URDF; default: run xacro on the TIAGo Pro description')
    ap.add_argument('--observer-config', type=Path, default=OBSERVER_YAML)
    ap.add_argument('--rate', type=float, default=200.0, help='observer rate (Hz)')
    ap.add_argument('--out-rate', type=float, default=100.0, help='output rate (Hz), like publish_rate_hz')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()

    bag = a.session / 'bag' if (a.session / 'bag').is_dir() else a.session
    prm = load_params(a.observer_config)
    if a.urdf:
        urdf = a.urdf.read_text()
    else:
        urdf = subprocess.run(['xacro', str(XACRO)], check=True, capture_output=True, text=True).stdout
    model, ee_id, idx_q, idx_v = build_model(urdf, prm)
    print(f'model: {model.nq} joints, ee {prm["ee"]}, payload {prm["payload_mass"]} kg, '
          f'gain {prm["gain"]}, v filter {prm["fc"]} Hz, rate {a.rate} Hz')

    tic = time.time()
    js, tau = read_session(bag, prm['joints'], prm['torque_topic'])
    print(f'read {len(js)} joint states, {len(tau)} torque commands ({time.time() - tic:.0f} s)')

    tic = time.time()
    t, F, R, ok = replay(model, ee_id, idx_q, idx_v, prm, js, tau, a.rate)
    step = max(1, int(round(a.rate / a.out_rate)))
    t, F, R, ok = t[::step], F[::step], R[::step], ok[::step]
    print(f'replayed {len(t)} samples at {a.out_rate} Hz, {ok.mean() * 100:.1f}% valid '
          f'({time.time() - tic:.0f} s)')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, t_ns=t, force=F[:, :3], torque=F[:, 3:], tau_ext=R, valid=ok,
                        joints=np.array(prm['joints']))
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
