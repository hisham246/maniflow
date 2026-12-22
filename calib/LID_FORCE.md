# Lid-press force calibration

The demo sessions from Dec 2026 have no force measurement: the residual momentum observer was not
recorded. They do record how far the tip pushes the spring-loaded lid down, at about 100 Hz. That
depth can be turned into a force once the lid's force-vs-depth curve is known.

This calibration measures that curve against the observer. It needs one short session (~10 min) with
the observer recorded. `scripts/fit_lid_force.py` then fits:

```
F = [d > 0] (F0 + k d + k2 d^2 + c dd + h sign(dd))
```

- `d` is the lid depression (mm) and `dd` its rate (mm/s).
- `F0` is the preload, `k` and `k2` the spring, `c` the damping and `h` the lid friction (so pressing and releasing differ).

The script cross-validates the fit by press and reports how well it predicts the force and the per-press impulse.

## Before recording

1. **Rebuild the package in the recording container**, so `ros2 launch` runs the current launch file:
   ```bash
   cd <ws> && colcon build --packages-select tiago_pro_custom_controllers --symlink-install
   source install/setup.bash
   grep -c external_wrench $(ros2 pkg prefix tiago_pro_custom_controllers)/share/tiago_pro_custom_controllers/launch/record_demos.launch.py   # 2
   ```
2. **Start the impedance controller and the observer.** Check the observer:
   ```bash
   ros2 control list_controllers | grep -E "cartesian_impedance|residual"   # both active
   ros2 topic hz /residual_momentum_observer_right/external_wrench           # ~100 Hz
   ```
3. **Set up the scene as in the demos:**
   - same cylinder and lid;
   - same place on the table;
   - same torso height (0.300–0.303 m);
   - both cameras running. The wrist depth is needed for `--vision`.
4. **Zero the observer.** With the arm still and touching nothing, run:
   ```bash
   ros2 service call /residual_momentum_observer_right/zero std_srvs/srv/Trigger
   ```
   The fit removes a baseline before each press anyway. Zeroing just keeps the numbers readable.

## Recording

```bash
ros2 launch tiago_pro_custom_controllers record_demos.launch.py \
    controller_name:=cartesian_impedance_controller_right root_link:=torso_lift_link ee_link:=arm_right_7_link \
    output_root:=~/tiago_data/lid_force_calib
```

Record the whole protocol in one session. Episode start/stop markers are not needed, because the bag runs for the whole session.

**Rules for every press:**
- **Hover first.** Hover 2–3 cm above the lid centre, still, for **at least 1 s** before each press. The script uses that hover as the press's force baseline. A press without a hover before it is skipped.
- **Keep the gripper as in the demos** (same orientation), and press the **lid centre**. Don't touch the cylinder wall or the lid rim.
- **Don't bottom the lid out hard.** If it has a hard stop, stay just above it, or note that you hit it.

**Blocks:**

| Block | What | Count |
|---|---|---|
| A. Slow holds | Descend slowly, press to ~5 mm, hold 2 s, release slowly, back to the hover. Repeat at ~10 mm, ~15 mm and full depth. | each depth ×2 (8 presses) |
| B. Speeds | Quick taps (in and out in ~0.3 s), then medium presses (~1 s) | 5 + 5 |
| C. Demo-like | Presses the way you did them in the demos, teleoperated | 5–8 |
| D. Table touches (optional) | Gentle touches on the bare table next to the cylinder, each after a hover. They check the tip offset. | 3 |

That's about 30 presses and 8–10 minutes.

**After recording, check the session folder:**
- It has `cartesian_impedance_controller_right_params.yaml` and `residual_momentum_observer_right_params.yaml`.
- `ros2 bag info <session>/bag` lists `/residual_momentum_observer_right/external_wrench` with about 100 messages/s, and `/recording/ee_pose`.

## Fitting

Run on the host, where rosbags, OpenCV and scipy are installed:

```bash
python3 scripts/fit_lid_force.py ~/tiago_data/lid_force_calib/session_<stamp> \
    --calibration calib/cameras.yaml --vision
```

This writes `calib/lid_force_model.yaml` and `calib/lid_force_model.png`. The figure shows the
observer force against the cross-validated model, and force against depression.

**What to look at in the output:**

| Line | Good | If not |
|---|---|---|
| `N lid presses` | ≈ the number you did | Missed presses: they had no 1 s hover before them, or the force threshold is too high (lower `--on-n`). |
| lid rest height p10/p90 | within ±2 mm | The cylinder moved, or presses hit the rim. |
| `table touches: tip z` | ≈ −256 mm (the table in `torso_lift_link`; the ChArUco board surface lying on it was at −254.9 mm) | The tip offset (`--tip`) is off by the difference. |
| `refined lid rest height` vs touchdown | within ~1 mm | Large shifts mean the force at touchdown is unclear (soft first contact). |
| model CV RMS / impulse error | a few tenths of a newton; impulse error ≲ 10–15% | Check the figure for presses that don't follow the curve. |
| `wrist-depth lid height ... offset` | a few mm | This is the bias of the camera-based lid height used for old sessions. The model stores it as `vision_lid_offset_m` and corrects it automatically. |

`default_model` is the variant with the lowest cross-validated RMS (`--model` overrides it).

**Time offset.** Both streams carry robot-clock header stamps, so no time offset is fitted. A time
offset and the damping/friction terms are nearly indistinguishable. Use `--fit-lag` only when the
clocks are suspect.

## Using the model

For each step of an old session:

1. Compute the tip height from the EE pose and `tip_in_ee_m`.
2. Get the lid rest height for the episode: the wrist-depth estimate plus `-vision_lid_offset_m`.
3. Compute `d = lid_rest - tip_z` and apply the default model.

The impulse is the time integral of F over contact. Because the lid is the only thing the tip
touches in these demos, F is the contact force.

The applying step is not part of `fit_lid_force.py`. It will be added to the dataset tooling once a model exists.
