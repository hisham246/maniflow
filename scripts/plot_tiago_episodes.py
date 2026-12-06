"""Plot episodes of a TIAGo zarr made by tiago_bag_to_zarr.py.

Each figure shows the scene and wrist cameras at the current step, above the
measured (/recording/ee_pose) and desired (desired_pose) end-effector
trajectories: x, y, z and roll, pitch, yaw, with a cursor at the current step.

Modes:
    interactive (default)  slider; left/right arrows step, space plays/pauses
    --video DIR            one mp4 per episode (needs ffmpeg), at the dataset fps
    --png DIR              one still per episode, cameras at --step (default: middle)

Examples:
    python scripts/plot_tiago_episodes.py data/tiago_pro.zarr
    python scripts/plot_tiago_episodes.py data/tiago_pro.zarr --episodes 1 3 --video out/
    python scripts/plot_tiago_episodes.py data/tiago_pro_30hz.zarr --png out/

Requires: zarr (v2), numpy, matplotlib.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import zarr

MEASURED_COLOR = '#257de0'  # categorical slot 1 (blue)
DESIRED_COLOR = '#f47230'   # categorical slot 2 (orange)
TEXT_SECONDARY = '#6b6b6b'
GRID_COLOR = '#e4e4e4'


def quat_to_rpy(q):
    """(N, 4) quaternion xyzw -> (N, 3) roll, pitch, yaw (fixed-axis XYZ), radians."""
    x, y, z, w = q.T
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.stack([roll, pitch, yaw], -1)


def unwrapped_rpy_pair(q_meas, q_des):
    """Unwrap both angle series and put desired on the same 2*pi branch as measured."""
    a = np.unwrap(quat_to_rpy(q_meas), axis=0)
    b = np.unwrap(quat_to_rpy(q_des), axis=0)
    b -= 2 * np.pi * np.round((b[0] - a[0]) / (2 * np.pi))
    return np.degrees(a), np.degrees(b)


class EpisodeData:
    def __init__(self, root, ep_idx):
        ends = root['meta/episode_ends'][:]
        start = 0 if ep_idx == 0 else int(ends[ep_idx - 1])
        end = int(ends[ep_idx])
        d = root['data']
        self.head = d['head_camera'][start:end]
        self.wrist = d['wrist_camera'][start:end] if 'wrist_camera' in d else None
        ee = d['ee_pose'][start:end].astype(np.float64)
        des = d['desired_pose'][start:end].astype(np.float64)
        self.t = d['timestamp'][start:end] if 'timestamp' in d else np.arange(end - start)
        self.pos_meas, self.pos_des = ee[:, :3], des[:, :3]
        self.rpy_meas, self.rpy_des = unwrapped_rpy_pair(ee[:, 3:], des[:, 3:])
        self.n = end - start


def style_axis(ax):
    ax.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#bdbdbd')
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)


def build_figure(ep, title):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(13, 9.5))
    gs = fig.add_gridspec(4, 2, height_ratios=[2.2, 1, 1, 1], hspace=0.45, wspace=0.18,
                          left=0.07, right=0.98, top=0.92, bottom=0.10)
    fig.suptitle(title, fontsize=13, x=0.07, ha='left')

    ax_head = fig.add_subplot(gs[0, 0])
    ax_wrist = fig.add_subplot(gs[0, 1])
    im_head = ax_head.imshow(ep.head[0].transpose(1, 2, 0))
    ax_head.set_title('Scene camera', fontsize=10, loc='left')
    if ep.wrist is not None:
        im_wrist = ax_wrist.imshow(ep.wrist[0].transpose(1, 2, 0))
        ax_wrist.set_title('Wrist camera', fontsize=10, loc='left')
    else:
        im_wrist = None
    for ax in (ax_head, ax_wrist):
        ax.set_xticks([]), ax.set_yticks([])

    panels = [('x', 'm', ep.pos_meas[:, 0], ep.pos_des[:, 0]),
              ('roll', 'deg', ep.rpy_meas[:, 0], ep.rpy_des[:, 0]),
              ('y', 'm', ep.pos_meas[:, 1], ep.pos_des[:, 1]),
              ('pitch', 'deg', ep.rpy_meas[:, 1], ep.rpy_des[:, 1]),
              ('z', 'm', ep.pos_meas[:, 2], ep.pos_des[:, 2]),
              ('yaw', 'deg', ep.rpy_meas[:, 2], ep.rpy_des[:, 2])]
    cursors, plot_axes = [], []
    for i, (name, unit, meas, des) in enumerate(panels):
        row, col = 1 + i // 2, i % 2
        ax = fig.add_subplot(gs[row, col], sharex=plot_axes[0] if plot_axes else None)
        style_axis(ax)
        ax.plot(ep.t, meas, color=MEASURED_COLOR, linewidth=2, label='measured (ee_pose)')
        ax.plot(ep.t, des, color=DESIRED_COLOR, linewidth=2, linestyle=(0, (5, 2)),
                label='desired (desired_pose)')
        ax.set_ylabel(f'{name} [{unit}]', fontsize=9, color=TEXT_SECONDARY)
        if row == 3:
            ax.set_xlabel('time [s]', fontsize=9, color=TEXT_SECONDARY)
        else:
            ax.tick_params(labelbottom=False)
        cursors.append(ax.axvline(ep.t[0], color='#3a3a3a', linewidth=1))
        plot_axes.append(ax)
    plot_axes[0].set_xlim(ep.t[0], ep.t[-1])

    handles, labels = plot_axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.005))
    step_text = fig.text(0.98, 0.955, '', ha='right', fontsize=9, color=TEXT_SECONDARY)

    def show(k):
        im_head.set_data(ep.head[k].transpose(1, 2, 0))
        if im_wrist is not None:
            im_wrist.set_data(ep.wrist[k].transpose(1, 2, 0))
        for c in cursors:
            c.set_xdata([ep.t[k], ep.t[k]])
        err = np.linalg.norm(ep.pos_des[k] - ep.pos_meas[k]) * 100
        step_text.set_text(f'step {k + 1}/{ep.n}   t = {ep.t[k]:.2f} s   '
                           f'|desired - measured| = {err:.1f} cm')
        return [im_head, step_text, *cursors] + ([im_wrist] if im_wrist is not None else [])

    return fig, show


def run_interactive(root, episodes, fps):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider

    state = {'ep_pos': 0}

    def open_episode(pos):
        ep_idx = episodes[pos]
        ep = EpisodeData(root, ep_idx)
        fig, show = build_figure(ep, f'Episode {ep_idx + 1}  ({pos + 1} of {len(episodes)} shown)'
                                     '   — arrows: step, space: play, n/p: next/prev episode')
        fig.subplots_adjust(bottom=0.14)
        s_ax = fig.add_axes([0.07, 0.045, 0.91, 0.02])
        slider = Slider(s_ax, 'step', 0, ep.n - 1, valinit=0, valstep=1, color=MEASURED_COLOR)
        slider.on_changed(lambda v: (show(int(v)), fig.canvas.draw_idle()))
        timer = fig.canvas.new_timer(interval=int(1000 / fps))

        def tick():
            k = int(slider.val) + 1
            if k >= ep.n:
                timer.stop()
                return
            slider.set_val(k)
        timer.add_callback(tick)
        playing = {'on': False}

        def on_key(e):
            k = int(slider.val)
            if e.key == 'right':
                slider.set_val(min(k + 1, ep.n - 1))
            elif e.key == 'left':
                slider.set_val(max(k - 1, 0))
            elif e.key == ' ':
                playing['on'] = not playing['on']
                if playing['on']:
                    if k >= ep.n - 1:
                        slider.set_val(0)
                    timer.start()
                else:
                    timer.stop()
            elif e.key in ('n', 'p'):
                new = state['ep_pos'] + (1 if e.key == 'n' else -1)
                if 0 <= new < len(episodes):
                    timer.stop()
                    plt.close(fig)
                    state['ep_pos'] = new
                    open_episode(new)
        fig.canvas.mpl_connect('key_press_event', on_key)
        fig._keep = (slider, timer)  # keep widgets alive
        show(0)
        fig.show()

    open_episode(0)
    plt.show()


def pick_codec():
    """libx264 if this ffmpeg has it, else mpeg4 (always built in)."""
    import subprocess
    from matplotlib import rcParams
    try:
        encoders = subprocess.run([rcParams['animation.ffmpeg_path'], '-hide_banner', '-encoders'],
                                  capture_output=True, text=True).stdout
    except OSError:
        raise SystemExit('--video needs ffmpeg on PATH')
    if ' libx264 ' in encoders:
        return dict(codec='libx264', extra_args=['-pix_fmt', 'yuv420p', '-crf', '20'])
    return dict(codec='mpeg4', extra_args=['-pix_fmt', 'yuv420p', '-q:v', '3'])


def save_video(root, ep_idx, out_dir, fps):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter

    ep = EpisodeData(root, ep_idx)
    fig, show = build_figure(ep, f'Episode {ep_idx + 1}')
    path = out_dir / f'episode_{ep_idx + 1:03d}.mp4'
    writer = FFMpegWriter(fps=fps, **pick_codec())
    with writer.saving(fig, str(path), dpi=100):
        for k in range(ep.n):
            show(k)
            writer.grab_frame()
    plt.close(fig)
    print(f'wrote {path} ({ep.n} frames)')


def save_png(root, ep_idx, out_dir, step):
    import matplotlib.pyplot as plt

    ep = EpisodeData(root, ep_idx)
    fig, show = build_figure(ep, f'Episode {ep_idx + 1}')
    k = ep.n // 2 if step is None else min(max(step, 0), ep.n - 1)
    show(k)
    path = out_dir / f'episode_{ep_idx + 1:03d}.png'
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f'wrote {path} (cameras at step {k + 1})')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('zarr_path', type=Path)
    ap.add_argument('--episodes', type=int, nargs='*',
                    help='1-based episode numbers in the zarr (default: all)')
    ap.add_argument('--video', type=Path, metavar='DIR', help='write one mp4 per episode here')
    ap.add_argument('--png', type=Path, metavar='DIR', help='write one png per episode here')
    ap.add_argument('--step', type=int, help='0-based step shown in --png stills (default: middle)')
    ap.add_argument('--fps', type=float, help='playback rate (default: the dataset fps)')
    args = ap.parse_args()

    root = zarr.open(str(args.zarr_path), 'r')
    n_eps = len(root['meta/episode_ends'])
    if args.episodes:
        bad = [e for e in args.episodes if not 1 <= e <= n_eps]
        if bad:
            raise SystemExit(f'episodes {bad} out of range 1..{n_eps}')
        episodes = [e - 1 for e in args.episodes]
    else:
        episodes = list(range(n_eps))
    fps = args.fps or float(root.attrs.get('fps', 10.0))

    if args.video or args.png:
        matplotlib.use('Agg')
        for out in (args.video, args.png):
            if out:
                out.mkdir(parents=True, exist_ok=True)
        for e in episodes:
            if args.png:
                save_png(root, e, args.png, args.step)
            if args.video:
                save_video(root, e, args.video, fps)
    else:
        run_interactive(root, episodes, fps)


if __name__ == '__main__':
    main()
