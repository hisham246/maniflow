# SEA joint stiffness calibration (right arm)

The residual momentum observer can't see joint friction. Its torque input is the commanded torque:
measured `effort_state` equals the command to within 0.03–0.17 Nm. So wherever the arm lags its
target and friction holds it, the observer reports a force. On the pivot-box session that error was
20–45 N in free air.

Each arm joint is series-elastic: the motor drives the link through a spring. `/dynamic_joint_states`
gives both sides of the spring for every `arm_right_N_actuator`:

- `position`: motor side.
- `absolute_position`: link side.

The spring deflection `d = position - absolute_position` measures the torque that reaches the link,
after the gearbox friction:

```
tau_j = k_j * d_j + b_j
```

A first test on the pivot session used a rough fit from the few still moments between episodes.
With it, the free-air force error dropped from about 18 N to about 4 N on held-out data. This
calibration measures `k` and `b` properly.

PAL doesn't support SEA calibration yet, and its `sea_calibration` tool failed when it was tried in
October 2026. So we fit the stiffness ourselves from the robot model's gravity torques.

## Idea

In free air, the torque each spring carries equals the torque the robot model needs for the arm's
motion: gravity, plus inertia and Coriolis terms, which are small at teleop speeds. Each still posture gives one `(d, g)` pair per joint. Many postures
that load each joint differently give a line per joint, whose slope is `k`.

## Before recording

- **Same setup as for demos:**
  - impedance controller active;
  - observer running;
  - rebuilt `record_demos.launch.py`;
  - gripper closed;
  - wrist camera mounted.

  The camera is the payload in the model, so take nothing else off or put nothing else on the arm.
- **Check `/dynamic_joint_states` is recorded at about 50 Hz.** It's the only topic this needs.
  `/actuators_statistics` isn't needed.
- **Arm warm:** a few minutes of motion first. Deflection offsets can drift with temperature.

## Recording (about 10 minutes)

```bash
ros2 launch tiago_pro_custom_controllers record_demos.launch.py \
    controller_name:=cartesian_impedance_controller_right root_link:=torso_lift_link ee_link:=arm_right_7_link \
    output_root:=~/tiago_data/sea_calib
```

**Without cameras (smaller bags).** The fit needs only `/dynamic_joint_states` and
`/robot_description`, so the cameras can stay off. Record the free-air postures (blocks A–D) and the
known-mass postures (block E) as two separate bags:

```bash
ros2 bag record -o ~/tiago_data/sea_calib/sweep /dynamic_joint_states /robot_description /joint_states
ros2 bag record -o ~/tiago_data/sea_calib/mass  /dynamic_joint_states /robot_description /joint_states
```

and fit with `--mass-sessions ~/tiago_data/sea_calib/mass --mass-kg <kg>` instead of
`--mass-episodes`. If `/robot_description` is missing from a bag (it's published only once), pass
`--urdf calib/tiago_pro_robot_description.urdf` (saved from the 2026-12-23 pivot session).

**How to move.** The fit uses every free-air sample, with the robot model's full dynamics, so
continuous slow motion through many postures works. Pauses are optional. The 2026-12-23 sweep
(5.5 min of mostly continuous motion) fitted joints 1–4 well.
- **Touch nothing.** Nothing may contact the gripper or arm, and stay clear of the table and the body.
- **Move slowly and smoothly:** well under 0.5 rad/s per joint. Avoid jerks: fast motion makes the
  inertia terms large and the fit noisier.
- **Go back and forth over each range,** so every joint is seen moving in both directions. That fits
  the direction-dependent term `h`.

**Blocks** (each as one episode, so they're easy to find):

| Block | What | Postures |
|---|---|---|
| A. Shoulder (joints 1–2) | Arm reaching out at several heights: low, table height, shoulder height, high; and at several sideways angles. | 12–15 |
| B. Elbow (joint 4) | Same gripper height, elbow from nearly straight to strongly bent. | 8–10 |
| C. Upper-arm twist (joint 3) | Rotate the upper arm so the forearm hangs left, level or right. | 6–8 |
| D. Wrist (joints 5–7) | Gripper pointing down, forward, sideways, up. The wrist carries little gravity torque, so expect these joints to come out "not usable". That's fine. | 6 |
| E. Known force (validation, recommended) | Either hang a known mass from the closed gripper (1 kg bottle on a string, 4–5 still postures), or press the closed gripper straight down onto a kitchen scale on the table at a few forces (about 5, 10, 20 N), holding each for 3 s. Write down the readings and the times. | 4–5 |

That's about 35–45 postures, 8–10 minutes.

**Why the variety matters:** a joint's stiffness is the slope of torque versus deflection, so each
joint needs postures with very different gravity torques. In the pivot session the arm stayed in a
small region: gravity torque on joints 2 and 4 varied by less than 1 Nm, so their slopes couldn't
be fitted.

## Fitting

Run on the host:

```bash
source /opt/ros/humble/setup.bash
python3 scripts/fit_sea_stiffness.py ~/tiago_data/sea_calib/session_<stamp> \
    --mass-episodes <E> --mass-kg 1.0          # leave these out without block E
```

The default `--mode all` fits every free-air sample against full inverse dynamics, after the same 3 Hz low-pass on both sides. Cross-validation is by 20 s blocks. `--mode holds` uses only still postures against gravity. The direction term is fitted unless `--no-hysteresis` is passed.

This writes `calib/sea_stiffness.yaml` and `calib/sea_stiffness.png`. The figure shows model
torque against deflection per joint, with the fitted line; dot colour is the approach direction.
Several sessions can be passed together.

**What to look at:**

| Line | Good | If not |
|---|---|---|
| `rows` | ≈ 10 per second of recording | The bag is missing `/dynamic_joint_states` samples. |
| per joint `held-out RMS` vs `torque std` | RMS well below the std | Too little variety for that joint: add postures that load it. |
| per joint `k spread` | < 10% | Same: the slope isn't pinned down. |
| joints 1–4 `usable` | all four | At least 3 usable joints are needed. If fewer, nothing is written. |
| `free air, held out: |F|` | ≲ 3 N median | Check the figure for outliers (a touch, or fast motion). |
| `known mass ... Fz` | ≈ −m·g (−9.8 N for 1 kg), within ~1 N | Scale error: the payload or the URDF inertias are off. |
| approach colours split into two parallel lines | — | Spring hysteresis: refit with `--hysteresis`. |

**Result, 2026-12-23** (sweep + `~/tiago_data/sea_calib/mass`, 765 g held still at one pose, unloaded/loaded/unloaded):
the loaded−unloaded step read Fz −8.0 N (expected −7.5 N, +7%) with 3 N sideways. Per joint, the torque
steps matched the expected load within 4–32%. So the stiffness scale is right. The absolute force at
that pose was off by about 25 N, steady to within 0.7 N over 30 s. That pose was outside the sweep
(joints 1 and 3 out of range). **Use SEA force relative to a still moment just before contact,
not as an absolute value.** The force at the gripper is estimated as force only (3 unknowns from
joints 1–4). A full 6D wrench from 4 joints is underdetermined, and it read the same step as only 3.7 N.

Joints 5–7 usually come out "not usable": their deflection is too small to read. The force
estimate then relies on joints 1–4, which carry most of the load for pushes at the gripper.

## Using it

1. **Offline:** compute the SEA torque for new sessions, which record `/dynamic_joint_states`, and run
   the observer on it instead of on `tau_cmd`. The Dec-17 lid sessions can't use this, because
   they don't have `/dynamic_joint_states`.
2. **On the robot:** add a torque source to `ResidualMomentumObserver` that computes
   `k * (position - absolute_position) + b` per joint, with `k` and `b` from `sea_stiffness.yaml`.
   - Use the link-side angles (`absolute_position`) for the dynamics too.
   - Give joints that aren't usable weight 0 in `wrench_joint_weights`.
3. **Recheck every few weeks, and after any arm service.** Spring offsets can drift.
