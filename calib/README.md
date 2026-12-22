# TIAGo Pro camera calibration

Calibration of the two RealSense cameras used for point-cloud demonstrations, and how to check it.

| Camera | Mount | Topics | Calibrated transform |
|---|---|---|---|
| D405 (wrist) | right gripper | `/wrist/...` | `T_ee_wrist`: colour optical frame in `arm_right_7_link` |
| D435 (scene) | fixed, side view | `/scene/...` | `T_torso_scene`: colour optical frame in `torso_lift_link` |

Everything is expressed in `torso_lift_link`, the frame of the recorded EE pose (`state`) and commands (`action`).

## Files

| File | What |
|---|---|
| `calib/intrinsics.yaml` | Colour intrinsics of both cameras (factory values). Input to the calibration. |
| `calib/cameras.yaml` | Calibration result: both transforms, intrinsics, depth scale factors (estimated automatically), residuals. Input to the point-cloud converter. |
| `calib/debug/` | Board detections drawn on the images (written with `--debug-dir`). |
| `scripts/make_charuco_board.py` | Generates the printable board. |
| `scripts/calibrate_cameras.py` | Calibration from a rosbag. |
| `scripts/validate_calibration.py` | Checks a calibration on a separate rosbag. |
| `scripts/tiago_pointcloud.py`, `scripts/tiago_bag_to_zarr.py --point-cloud` | Use the calibration to build point clouds. |
| `LID_FORCE.md`, `scripts/fit_lid_force.py` | Lid-press force model fitted against the force observer (for sessions without force data). |

## When to recalibrate

`calib/cameras.yaml` is valid only while all of these stay as they were during calibration:

- the D435 position and orientation,
- the wrist camera mount,
- the torso height (`T_torso_scene` is relative to `torso_lift_link`),
- the robot base position relative to the table,
- the camera stream profiles (resolution).

If any of them changes, redo steps 1 to 5.

## Prerequisites

- **Board**: ChArUco 7 x 5 squares, `DICT_5X5_100`, printed from `scripts/make_charuco_board.py` (A4).
  Measure the printed board across all 7 squares and divide by 7; do not trust the nominal size.
  The current print measures **235.4 mm, so square 33.63 mm and marker 24.94 mm**.
  Mount it flat on something rigid.
- **Python**: `rosbags`, `opencv-python` (with `aruco`), `numpy`, `scipy`, `pyyaml` (`pip install rosbags` on the host if missing).
- **Intrinsics**: `calib/intrinsics.yaml` must match the recorded colour profiles: wrist 640x480, scene 848x480.
  If you change a profile, copy the new values from `rs-enumerate-devices -c` ("Intrinsic of "Color" / WxH").
  The script refuses a file whose image size does not match the bag.
- Run the `ros2` commands from a terminal that sees the robot's topics (same ROS domain and DDS config as the recorder), in a writable folder.

## Step 1: record the calibration bag

Put the D435 and the torso where they will be during data collection. Lay the board flat on the table where both cameras see it. **From now on only the arm moves**: not the board, the D435, the torso or the base.

```bash
ros2 topic hz /wrist/color/image_rect_raw/compressed   # both cameras must be publishing
ros2 topic hz /scene/color/image_raw/compressed

ros2 bag record -s sqlite3 -o /home/aist/<calib_bag> /joint_states /tf /tf_static \
  /wrist/color/image_rect_raw/compressed /wrist/color/camera_info \
  /wrist/aligned_depth_to_color/image_raw/compressedDepth /wrist/aligned_depth_to_color/camera_info \
  /scene/color/image_raw/compressed /scene/color/camera_info \
  /scene/aligned_depth_to_color/image_raw/compressedDepth /scene/aligned_depth_to_color/camera_info
```

Check that the recorder prints `Subscribed to topic ...` for every topic. Then:

1. About 5 s with the arm out of the D435's view of the board.
2. **15 to 25 poses**, each held **still for 2 to 3 s**:
   - wrist camera **0.2 to 0.4 m** from the board (it should fill about half the wrist image or more),
   - tilt and rotate the wrist about different axes, more than 30 degrees between poses; avoid poses that only translate.
3. About 5 s with the arm out of the D435's view again. Stop with Ctrl+C.

The script uses only frames where the arm was still, one per held pose, so moving between poses is fine.

**Several bags.** You can record more than one calibration bag and combine them in step 2: more poses and more varied wrist rotations give a better-constrained result than any single bag (two bags with 20 and 30 poses disagreed by 12 mm on their own; combined, the result fits both).
Between the bags only the board may move (each bag gets its own board pose); the D435, the wrist mount, the torso and the base must stay as they are.

## Step 2: run the calibration

```bash
python3 scripts/calibrate_cameras.py /home/aist/<calib_bag> [/home/aist/<calib_bag_2> ...] calib/cameras.yaml \
  --intrinsics calib/intrinsics.yaml --joints tf \
  --square-mm 33.63 --marker-mm 24.94 --debug-dir calib/debug
```

List one or more bags, then the output file. The current calibration was made from two bags:
`calibrate_cameras.py /home/aist/calib_2 /home/aist/calib_3 calib/cameras.yaml ...` (same options as above).

Read the output:

- `N still periods`: should match the number of held poses. `no usable board detection` on a few is fine.
- `largest rotation between EE poses`: at least about 60 degrees; below 30 degrees prints a warning and the result is poorly constrained.
- Several candidate results, each with its board consistency: OpenCV `hand-eye (...)` per bag, `refined on 3D board agreement` and `refined on board-corner reprojection` (all bags together). The script keeps the one with the lowest RMS (`-> using ...`). About 4 to 7 mm RMS is normal for this arm.
- With several bags: the RMS per bag, and how far each bag's scene-camera estimate is from the combined one. A `WARNING: the bags disagree` (more than 10 mm or 1 degree) means something moved between the recordings.
- `scene: ... spread`: a few mm.
- `depth scale`: one factor per camera, see step 3.
- It prints `static_transform_publisher` commands to show both frames in RViz as a sanity check.

Always pass `--intrinsics`. Without it the wrist intrinsics are fitted from the board views (close, slightly noisier). With `--use-camera-info-intrinsics` they come from the bag, which is **wrong for the D405** (see Known issues).

## Step 3: check the depth scale factors

Nothing to do by hand. The depth of both cameras reads slightly short compared with the board pose from the colour image (D435 about 1%, D405 about 0.4%), so the converter multiplies each camera's depth by a factor.
`calibrate_cameras.py` measures it on the calibration bag (board depth vs colour-based board pose, held poses only, within each camera's depth range) and writes it to `calib/cameras.yaml`:

```
depth scale:
  wrist: 19 frames at 0.38 m: depth reads -0.44% vs colour (interquartile range 0.3%) -> depth_scale 1.0044
  scene: 120 frames at 0.63 m: depth reads -1.04% vs colour (interquartile range 0.1%) -> depth_scale 1.0105
```

Expect factors within about 1.00 to 1.02. If a camera prints `not set`, its factor stays 1.0. Causes:
- the bag has no aligned depth (record the depth topics of step 1),
- too few held poses within its depth range (wrist 0.07 to 0.5 m, scene 0.3 to 1.2 m),
- a correction above 5%, which points to wrong depth units or intrinsics rather than a real scale error.

`--no-depth-scale` skips the estimate. Check C of the validation (step 5) confirms the factors on independent data.

## Step 4: record the validation bag

Move the board to a **different** place: raised or tilted is fine. Leave everything else unchanged.
Record with the same command as step 1, with a new name (`/home/aist/<val_bag>`).
Use **10 to 15 held poses** at **0.2 to 0.4 m**. In most of them keep the arm out of the D435's view of the board: checks B and D need both cameras to see it.

## Step 5: validate

```bash
python3 scripts/validate_calibration.py /home/aist/<val_bag> calib/cameras.yaml --ply calib/validation_fused.ply
```

Every check uses data the calibration never saw:

| Check | Measures | Good | Last result (2026-12-07) |
|---|---|---|---|
| A | wrist calibration at the new board place: board position through the arm, pose to pose | <= 5 mm RMS | 4.7 mm |
| B | wrist and scene camera agree on the board | <= about 6 mm, 1 degree | 5.9 mm, 0.9 degrees |
| C | each camera's depth against the colour-based board pose (depth scale, intrinsics) | within about 0.5% | wrist -0.2%, scene -0.3% |
| D | fused wrist and scene depth clouds near the board | <= about 10 mm | about 8 mm |

The script's own pass thresholds for D (3 mm) and B (5 mm) are stricter than this hardware reaches; use the "Good" column.
`calib/validation_fused.ply` shows the overlap: scene cloud grey, each wrist pose in its own colour. Open it in CloudCompare or MeshLab.

If a check fails:

| Symptom | Likely cause | Fix |
|---|---|---|
| Warning that poses are farther than 0.5 m | wrist held too far from the board | re-record the validation bag closer |
| Few usable still periods | board too small or dark in the wrist image, or poses not held still | closer, more light, hold 3 s |
| C off by more than 1% | depth scale `not set` during calibration, or the cameras changed since | check the step 2 output; recalibrate if the cameras changed |
| A or B much worse than before | something moved: D435, mount, torso height, base | recalibrate (steps 1 to 5) |

## Known issues

- **The D405's `camera_info` is wrong.** realsense-ros publishes the 848x480 colour intrinsics (fx 435.3) while the stream is 640x480 (fx 392.8).
  Taken from the bag, the wrist intrinsics put every wrist distance about 10% off.
  This is why `calib/intrinsics.yaml` exists, and why the converter takes the wrist intrinsics from `calib/cameras.yaml`.
  To fix it at the source, set the D405 colour profile explicitly in its launch (likely `depth_module.color_profile:=640x480x30`) and check `/wrist/color/camera_info`.
- **The D405 depth is tilted about 3.6 degrees** relative to its colour image at 0.4 m. The RealSense on-chip calibration did not change it. It costs a few mm in the fused clouds.
- **Arm accuracy is the limit.** Pose to pose the arm's reported EE pose is good to about 5 mm.
  The TIAGo Pro arm has series elastic actuators: `/tf` and `/joint_states` are motor-side, and `/dynamic_joint_states` has the link-side `absolute_position`.
  Using the link-side angles (`--joints absolute`) or a spring model did **not** improve the held-out checks, so use `--joints tf`. Teleop bags do not need `/dynamic_joint_states`.
- **Joint zero offsets** were fitted and came out at about 0.01 degrees: not a factor.

## Using the calibration

Teleop recordings must include the aligned depth topics (`/wrist|/scene/aligned_depth_to_color/image_raw/compressedDepth` and their `camera_info`).
Then:

```bash
python3 scripts/tiago_bag_to_zarr.py <session>/bag data/<task>_pc.zarr --fps 10 \
  --point-cloud calib/cameras.yaml --max-episodes 1 --preview-ply calib/preview   # check the crop box first
```

See `python3 scripts/tiago_bag_to_zarr.py --help` for the point-cloud options (`--crop`, `--num-points`, `--voxel-mm`, `--table-margin-mm`, `--table-mode`, `--wrist-max-depth`).

### If table points survive in the clouds

The wrist D405 sees the white table higher than the D435 does: within a few mm at 0.2–0.3 m, but 15–20 mm too high (some points 30–40 mm) at 0.4–0.5 m, with a tilt that changes with the arm pose.
With the default table removal (one plane for both cameras) those wrist table points pass the 1 cm margin, and in `session_20261215_054055` they took 40–75% of the 1024 points.
Two options, both off by default:

- `--table-mode per-camera`: each camera's table is removed with its own plane (the D435 plane once per episode, the wrist plane refitted every frame; a wrist fit more than 3 cm or 8° from the D435 plane falls back to it). The converter prints how often it fell back.
- `--wrist-max-depth 0.35`: ignore wrist depth beyond 0.35 m, where it is least accurate. The D435 still covers the far part of the scene.

On that session, using both (with `--crop 0.45 -0.45 -0.35 1.10 0.55 0.20`) cut the table-height points from a median of 37–75% per episode to 15–27%, and raised the cylinder's share from 10–25% to 26–42%:

```bash
python3 scripts/tiago_bag_to_zarr.py <session>/bag data/<task>_pc.zarr --fps 10 --point-cloud calib/cameras.yaml \
  --table-mode per-camera --wrist-max-depth 0.35 --crop 0.45 -0.45 -0.35 1.10 0.55 0.20
```

### Merging and curating several sessions

`--manifest` replaces the bag argument. It takes a YAML file that lists sessions; paths are relative to the manifest. For each session it can:
- drop episodes (`exclude`);
- cut the start of episodes (`trim_start_s`);
- correct episodes recorded with a knocked wrist camera (`wrist_fix`).

```yaml
sessions:
  - path: session_20261217_111327     # session dir (holds bag/) or a bag dir
    exclude: [24]                      # episode numbers from episodes.jsonl
    trim_start_s: {2: 2.1}             # seconds dropped from the start
    wrist_fix:
      episodes: ['1-23']
      rotvec_deg: [-0.607, 0.134, -3.010]
```

`wrist_fix.rotvec_deg` is the rotation, in the camera frame, that maps the knocked camera onto the calibrated one. The converter applies it in two places:
- **Wrist images:** warped by `K R K^-1`.
- **Wrist depth:** back-projected with `T_ee_wrist @ R`.

It needs the calibration file, from `--point-cloud` or `--calibration`. The rotation is fitted by aligning the gripper's silhouette in the knocked episodes with the good ones.

`--workers N` converts episodes in parallel. Set `OMP_NUM_THREADS=1` so numpy doesn't oversubscribe the CPU.

The zarr attributes record the source session, episode number, trim and fix of every episode (`episode_sources`), plus the manifest itself.

```bash
OMP_NUM_THREADS=1 python3 scripts/tiago_bag_to_zarr.py --manifest ~/tiago_data/maniflow_data/lid_press/manifest.yaml \
    ~/tiago_data/maniflow_data/lid_press/maniflow_20261217_curated.zarr --workers 8 \
    --point-cloud calib/cameras.yaml --table-mode per-camera --wrist-max-depth 0.35 --crop 0.45 -0.45 -0.35 1.10 0.55 0.20
```
