#!/usr/bin/env python3
"""Open-loop offline evaluation of a TIAGo ManiFlow checkpoint (2D or 3D) on recorded demos.

For every sample (obs window -> action chunk) it predicts the chunk with the EMA policy and compares it with the
recorded desired-pose chunk. Actions are EE poses: xyz (m) + rot6d (first two rows of R), so errors are reported
as position error (mm) and rotation geodesic error (deg). A "hold the current pose" baseline (every action =
the last observed measured pose) is reported alongside as a reference point.

Run inside the training container (paths in the checkpoint's config point at /data):
  $MANIFLOW_PYTHON scripts/eval_offline_tiago.py <ckpt> [--train-samples 1000] [--batch 32] [--steps 10]
"""
import argparse
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# resolve the checkpoint path before changing to the training cwd (relative paths in configs)
sys.argv = [os.path.abspath(a) if a.endswith('.ckpt') else a for a in sys.argv]
os.chdir(ROOT / 'maniflow' / 'workspace')

import dill  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import hydra  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

OmegaConf.register_new_resolver("eval", eval, replace=True)


def rot6d_to_matrix(r):
    a, b = r[..., 0:3], r[..., 3:6]
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - (a * b).sum(-1, keepdims=True) * a
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([a, b, np.cross(a, b)], axis=-2)  # rows


def pose_errors(pred, gt):
    """pred, gt: (..., 9) -> position error (mm), rotation error (deg)."""
    pos = np.linalg.norm(pred[..., :3] - gt[..., :3], axis=-1) * 1000.0
    Rp, Rg = rot6d_to_matrix(pred[..., 3:9]), rot6d_to_matrix(gt[..., 3:9])
    tr = np.einsum('...ij,...ij->...', Rp, Rg)  # trace(Rp Rg^T)
    rot = np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))
    return pos, rot


@torch.no_grad()
def evaluate(policy, dataset, n_obs_steps, batch, workers, device):
    loader = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=workers)
    P, G, H = [], [], []
    for b in loader:
        obs = {k: v.to(device) for k, v in b['obs'].items()}
        pred = policy.predict_action(obs)['action_pred'].cpu().numpy()
        gt = b['action'].numpy()
        hold = np.repeat(b['obs']['agent_pos'][:, n_obs_steps - 1:n_obs_steps].numpy(), gt.shape[1], axis=1)
        P.append(pred), G.append(gt), H.append(hold)
    return np.concatenate(P), np.concatenate(G), np.concatenate(H)


def report(name, pred, gt, hold, n_obs_steps, n_action_steps):
    # the steps the robot would execute: from the current obs step onwards
    # (clipped to the horizon, like predict_action: horizon 16, To 2 -> 15 steps)
    s = slice(n_obs_steps - 1, min(n_obs_steps - 1 + n_action_steps, pred.shape[1]))
    pos, rot = pose_errors(pred[:, s], gt[:, s])
    hpos, hrot = pose_errors(hold[:, s], gt[:, s])
    print(f"\n== {name}: {len(pred)} samples, executed chunk indices {s.start}..{s.stop - 1} ({s.stop - s.start} steps)")
    print(f"  policy   pos mm  mean {pos.mean():6.1f}  median {np.median(pos):6.1f}  p90 {np.percentile(pos, 90):6.1f}"
          f" | rot deg mean {rot.mean():5.2f}  p90 {np.percentile(rot, 90):5.2f}")
    print(f"  hold     pos mm  mean {hpos.mean():6.1f}  median {np.median(hpos):6.1f}  p90 {np.percentile(hpos, 90):6.1f}"
          f" | rot deg mean {hrot.mean():5.2f}  p90 {np.percentile(hrot, 90):5.2f}")
    k = pos.shape[1]
    idx = sorted(set([0, k // 4, k // 2, k - 1]))
    print("  policy pos mm by chunk step: " + "  ".join(f"t+{i}:{pos[:, i].mean():.1f}" for i in idx))
    return pos.mean(), rot.mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('ckpt')
    ap.add_argument('--train-samples', type=int, default=1000, help='random training samples to also evaluate')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--steps', type=int, default=None, help='inference steps (default: config value)')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    payload = torch.load(open(args.ckpt, 'rb'), pickle_module=dill, map_location='cpu', weights_only=False)
    cfg = payload['cfg']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    policy = hydra.utils.instantiate(cfg.policy)
    key = 'ema_model' if cfg.training.use_ema and 'ema_model' in payload['state_dicts'] else 'model'
    policy.load_state_dict(payload['state_dicts'][key])
    policy.to(device).eval()
    if args.steps is not None:
        policy.num_inference_steps = args.steps
    epoch = dill.loads(payload['pickles']['epoch']) if 'epoch' in payload.get('pickles', {}) else '?'
    print(f"checkpoint {args.ckpt}\n  task {cfg.robotwin_task.name}, epoch {epoch}, weights {key}, "
          f"inference steps {policy.num_inference_steps}")

    dataset = hydra.utils.instantiate(cfg.robotwin_task.dataset)
    val = dataset.get_validation_dataset()
    To, Ta = cfg.n_obs_steps, cfg.n_action_steps

    res = evaluate(policy, val, To, args.batch, args.workers, device)
    report('validation episodes (held out)', *res, To, Ta)
    if args.train_samples > 0:
        idx = np.random.default_rng(args.seed).choice(len(dataset), min(args.train_samples, len(dataset)), replace=False)
        res = evaluate(policy, Subset(dataset, np.sort(idx)), To, args.batch, args.workers, device)
        report(f'training samples (random {len(idx)})', *res, To, Ta)


if __name__ == '__main__':
    main()
