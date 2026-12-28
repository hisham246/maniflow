"""ManiFlow-CaMI: Contact-Aware Mutual Information objectives on top of the unchanged ManiFlow image policy.

Port of Force2Act's algorithms/maniflow/cami (cami.py = V2, cami_v3.py = V3; themselves ports of robomimic's
maniflow_cami_v2 / v3), reduced to the three variants trained here (config group maniflow/config/cami):

    v2         physics branch + symmetric action branch, key = [action, |f|, contact], force-profile negative weights
    v3_camiF   v2 with key_drop_actions: the key sees only the future [|f|, contact], so the loss cannot be solved by
               matching the actions
    v3_camiC   camiF + cond_query (the query also gets the executed action chunk) + neg_action_kernel (negatives with a
               similar motion count more); similarity compares chunks RELATIVE to the current pose

    L = L_flow + L_ct  +  w_nce L_nce + w_mag L_mag + w_viol L_viol  (physics)  +  w_sym L_sym  (action)

Force and contact are used only in these losses: they never reach the policy, and inference is plain ManiFlow. The
heads live outside the policy (the workspace saves them under state_dicts['cami']), so `model` / `ema_model` in a
checkpoint are plain ManiFlow state dicts and cfg.policy rebuilds them as for the baseline.

Time alignment: window index i is the same time step for obs frames, state, action, force and contact; the current step
is To - 1. The policy sees frames 0..To-1; frames To..K-1 are future frames that only feed the physics branch.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def build_mlp(input_dim, hidden_dims, output_dim):
    layers, d = [], input_dim
    for h in hidden_dims:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, output_dim))
    return nn.Sequential(*layers)


class SnippetEncoder(nn.Module):
    """LSTM over a snippet [B, H, d_in] -> projection [B, d] (unnormalized)."""

    def __init__(self, input_dim, hidden_dim, num_layers, proj_hidden_dims, out_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True)
        self.proj = build_mlp(hidden_dim, list(proj_hidden_dims), out_dim)

    def forward(self, snippet):
        _, (h_n, _) = self.lstm(snippet)
        return self.proj(h_n[-1])


class ActionCondQuery(nn.Module):
    """[obs token, emb(executed action chunk)] -> query."""

    def __init__(self, obs_dim, act_dim, act_emb_dim, hidden_dims, out_dim):
        super().__init__()
        self.act_emb = build_mlp(act_dim, [128], act_emb_dim)
        self.proj = build_mlp(obs_dim + act_emb_dim, list(hidden_dims), out_dim)

    def forward(self, obs_flat, act_flat):
        return self.proj(torch.cat([obs_flat, self.act_emb(act_flat)], dim=-1))


# ---------------------------------------------------------------------------- contrastive helpers
def per_anchor_nce(logits, neg_mask, log_w=None):
    """logits [N, N] (row = anchor, diagonal = positive) -> InfoNCE per anchor [N]; log_w = log weights of negatives."""
    pos = logits.diagonal()
    neg = logits if log_w is None else logits + log_w
    neg = neg.masked_fill(~neg_mask, float("-inf"))
    return torch.logsumexp(torch.cat([pos.unsqueeze(1), neg], dim=1), dim=1) - pos


def masked_mean(x, mask):
    return x[mask].mean() if bool(mask.any()) else x.sum() * 0.0


@torch.no_grad()
def retrieval(logits, neg_mask, mask):
    if not bool(mask.any()):
        return torch.zeros((), device=logits.device)
    max_neg = logits.masked_fill(~neg_mask, float("-inf")).max(dim=1).values
    return (logits.diagonal() > max_neg).float()[mask].mean()


@torch.no_grad()
def profile_log_weights(profile, neg_mask, tau_factor, eps=1e-6):
    """Future force profiles [B, H] -> (log W [B, B], mean W): W = 1 - exp(-D / tau), D = mean Huber distance, tau =
    tau_factor * median D. Look-alike futures (probably false negatives) count less."""
    diff = profile.unsqueeze(1) - profile.unsqueeze(0)
    D = F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction="none", beta=1.0).mean(-1)
    W = 1.0 - torch.exp(-D / (tau_factor * D[neg_mask].median().clamp_min(eps)))
    return torch.log(W.clamp_min(eps)), W[neg_mask].mean()


class _Cond(nn.Module):
    """Stands in for the policy's obs encoder while its own compute_loss runs, returning features already computed."""

    def __init__(self, cond):
        super().__init__()
        self.cond = cond

    def forward(self, _):
        return self.cond


# ---------------------------------------------------------------------------- the algorithm
class ManiFlowCaMI(nn.Module):
    """The CaMI heads and the training loss. `policy` is always passed in, never owned."""

    def __init__(self, cfg, policy):
        super().__init__()
        self.cfg = cfg
        lcp, act = cfg.lcp, cfg.action
        To, Tp, Da = policy.n_obs_steps, policy.horizon, policy.action_dim
        self.K, self.H = int(lcp.num_frames), int(act.executed_steps)
        if not max(2, To) <= self.K <= Tp:
            raise ValueError(f"cami.lcp.num_frames must lie in [max(2, n_obs_steps), horizon={Tp}], got {self.K}")
        if To - 1 + self.H > Tp:
            raise ValueError(f"cami.action.executed_steps={self.H} does not fit in the horizon {Tp}")
        if cfg.precision not in ("fp32", "bf16"):
            raise ValueError(f"cami.precision must be fp32 or bf16, got {cfg.precision!r}")
        if act.action_distance not in ("relative", "absolute"):
            raise ValueError(f"cami.action.action_distance must be relative or absolute, got {act.action_distance!r}")
        if act.cond_query and not act.key_drop_actions:
            raise ValueError("cami.action.cond_query needs key_drop_actions (else the key and the query share the actions)")
        if act.neg_action_kernel > 0 and not act.cond_query:
            raise ValueError("cami.action.neg_action_kernel has no effect without cond_query")

        cond_dim, d = policy.obs_feature_dim, int(act.contrastive_dim)
        self.gap_encoder = build_mlp(cond_dim // To, list(lcp.gap_hidden_dims), 1)
        self.impulse_encoder = build_mlp(1, list(lcp.impulse_hidden_dims), 1)
        self.state_proj = (ActionCondQuery(cond_dim, self.H * Da, 64, act.state_proj_hidden_dims, d) if act.cond_query
                           else build_mlp(cond_dim, list(act.state_proj_hidden_dims), d))
        self.action_encoder = SnippetEncoder(2 if act.key_drop_actions else Da + 2, int(act.snippet_hidden_dim),
                                             int(act.snippet_num_layers), act.key_proj_hidden_dims, d)
        self.diag_step = 0

    def clip_grad(self):
        """Clip each head on its own; the policy is not clipped, as in the baseline."""
        for head in self.children():
            nn.utils.clip_grad_norm_(head.parameters(), float(self.cfg.head_grad_clip))

    # ---- one encoder pass over K frames
    def encode_frames(self, policy, obs):
        """-> (features [B, K, D], conditioning [B, To * D]). The preprocessing and the layout of the conditioning are
        those of TimmObsEncoder.forward. Activations are recomputed in backward (exact: GroupNorm, no dropout)."""
        enc, chunk = policy.obs_encoder, int(self.cfg.encoder_chunk)
        streams = []
        for key in enc.rgb_keys:
            img = obs[key][:, :self.K]
            B, T = img.shape[:2]
            img = img.reshape(B * T, *img.shape[2:]).float() / 255.0                     # uint8 from the dataset
            if img.shape[1:] != enc.key_shape_map[key]:
                img = F.interpolate(img, size=enc.key_shape_map[key][1:], mode="bilinear", align_corners=False)
            img = enc.key_transform_map[key](img)
            net = enc.key_model_map[key]
            if chunk > 0 and torch.is_grad_enabled():
                feat = torch.cat([checkpoint(net, c, use_reentrant=False) for c in img.split(chunk)], dim=0)
            else:
                feat = net(img)
            streams.append(enc.aggregate_feature(feat).reshape(B, T, -1))
        for key in enc.low_dim_keys:
            x = policy.normalizer[key].normalize(obs[key][:, :self.K])
            streams.append(x.reshape(*x.shape[:2], -1))
        cond = torch.cat([s[:, :policy.n_obs_steps].flatten(1) for s in streams], dim=-1)
        return torch.cat(streams, dim=-1), cond

    def policy_loss(self, policy, batch, cond, ema_model):
        """The policy's own flow + consistency loss, on the features of the shared encoder pass."""
        encoder = policy.obs_encoder
        policy.obs_encoder = _Cond(cond)
        try:
            return policy.compute_loss({"obs": {"agent_pos": batch["obs"]["agent_pos"]}, "action": batch["action"]},
                                       ema_model)
        finally:
            policy.obs_encoder = encoder

    def scaled_force(self, force):
        """[B, T, >= 3] N -> [B, T, 1] |f_xyz| / force_scale, clipped."""
        lcp = self.cfg.lcp
        return (force.float()[..., :3].norm(dim=-1, keepdim=True) / lcp.force_scale).clamp(max=lcp.force_clip)

    # ---- physics branch (C-CaNCE): force at frame j <-> predicted gap at frame j + 1
    def physics_losses(self, feats, batch):
        lcp, K, B = self.cfg.lcp, self.K, feats.shape[0]
        phi = lcp.phi_max * torch.sigmoid(self.gap_encoder(feats))
        f_in = self.scaled_force(batch["force"][:, :K])
        lam = F.softplus(self.impulse_encoder(f_in))
        lam_a, phi_p = lam[:, :-1].reshape(-1, 1), phi[:, 1:].reshape(-1, 1)
        contact = batch["contact_label"][:, :K - 1].reshape(-1) > 0.5
        seq = torch.arange(B, device=feats.device).repeat_interleave(K - 1)

        E = lam_a @ phi_p.T
        logits = -E / lcp.beta
        # negatives: another sequence in the opposite contact regime; anchors: contact steps
        neg_mask = (seq[:, None] != seq[None]) & (contact[:, None] != contact[None])
        anchor = neg_mask.any(dim=1) & contact
        nce = masked_mean(per_anchor_nce(logits, neg_mask), anchor)
        mag = F.mse_loss(lam_a.squeeze(-1), f_in[:, :-1].reshape(-1))
        viol = masked_mean(E.diagonal(), contact)
        total = lcp.loss_weight * nce + lcp.w_mag * mag + lcp.w_viol * viol
        with torch.no_grad():
            logs = {"cami_nce": nce, "cami_mag": mag, "cami_viol": viol,
                    "cami_retr_contact": retrieval(logits, neg_mask, anchor),
                    "cami_anchor_frac": anchor.float().mean(),
                    "cami_phi_contact": masked_mean(phi_p.squeeze(-1), contact),
                    "cami_phi_free": masked_mean(phi_p.squeeze(-1), ~contact),
                    "cami_lambda_contact": masked_mean(lam_a.squeeze(-1), contact),
                    "cami_lambda_free": masked_mean(lam_a.squeeze(-1), ~contact)}
        return total, logs

    # ---- action branch (CLIP-style): observation query <-> key from the executed chunk
    def action_loss(self, policy, cond, batch, nactions):
        a, B = self.cfg.action, nactions.shape[0]
        now = policy.n_obs_steps - 1
        s = slice(now, now + self.H)
        tau = nactions[:, s]
        f_prof = self.scaled_force(batch["force"][:, s])
        profile = torch.cat([f_prof, (batch["contact_label"][:, s] > 0.5).float().unsqueeze(-1)], dim=-1)
        key_in = profile if a.key_drop_actions else torch.cat([tau, profile], dim=-1)
        query = (lambda c: self.state_proj(c, tau.flatten(1))) if a.cond_query else self.state_proj
        z = F.normalize(query(cond), dim=-1)
        q = F.normalize(self.action_encoder(key_in), dim=-1)

        neg_mask = ~torch.eye(B, dtype=torch.bool, device=nactions.device)
        valid = neg_mask.any(dim=1)
        log_w, w_mean = profile_log_weights(f_prof.squeeze(-1), neg_mask, float(a.neg_weight_tau))
        logs = {"cami_act_neg_w": w_mean}
        if a.cond_query:
            with torch.no_grad():
                # The actions are absolute poses, so as they are "similar" means the same place. Relative to the current
                # pose (scaled like an action) it means the same motion. The query still gets the absolute chunk.
                motion = tau
                if a.action_distance == "relative":
                    motion = tau - policy.normalizer["action"].normalize(batch["obs"]["agent_pos"][:, now:now + 1].float())
                motion = motion.flatten(1)
                D = torch.cdist(motion, motion).pow(2) / motion.shape[1]
                nearest = D.masked_fill(~neg_mask, float("inf")).topk(min(int(a.hard_k), B - 1), dim=1, largest=False)
                hard = torch.zeros_like(neg_mask).scatter_(1, nearest.indices, True) & neg_mask
                if a.neg_action_kernel > 0:
                    k = torch.exp(-D / (float(a.neg_action_kernel) * D[neg_mask].median().clamp_min(1e-8))) * neg_mask
                    k = k / k.sum(1, keepdim=True).clamp_min(1e-12) * neg_mask.sum(1, keepdim=True)      # row mean 1
                    log_w = log_w + torch.log(k.clamp_min(1e-6))
                    logs["cami_act_kw_hard"] = k[hard].mean()

        S = (z @ q.T) / a.temperature
        loss = 0.5 * (masked_mean(per_anchor_nce(S, neg_mask, log_w), valid)
                      + masked_mean(per_anchor_nce(S.T, neg_mask, log_w.T), valid))
        with torch.no_grad():
            logs.update({"cami_act_sym": loss, "cami_act_retr_state": retrieval(S, neg_mask, valid),
                         "cami_act_retr_key": retrieval(S.T, neg_mask, valid),
                         "cami_act_std_z": z.std(dim=0).mean(), "cami_act_std_q": q.std(dim=0).mean()})
            if a.cond_query:
                logs["cami_act_retr_hard"] = retrieval(S, hard, hard.any(dim=1))
                # observations of another sample: if this stays high, the actions alone solve the task
                z_sh = F.normalize(query(cond[torch.randperm(B, device=cond.device)]), dim=-1)
                logs["cami_act_retr_shuffle"] = retrieval((z_sh @ q.T) / a.temperature, neg_mask, valid)
        return a.loss_weight_sym * loss, logs

    @torch.no_grad()
    def diagnostics(self, policy, nactions, cond):
        """cami_swap_<group>: relative change of the predicted velocity when that group of the conditioning comes from
        another sample (how much the policy uses the images / the pose)."""
        self.diag_step += 1
        every = int(self.cfg.cond_diag_every)
        if every <= 0 or self.diag_step % every:
            return {}
        net, enc = policy.model, policy.obs_encoder
        low = policy.n_obs_steps * sum(int(torch.tensor(enc.key_shape_map[k]).prod()) for k in enc.low_dim_keys)
        target = policy.get_flow_velocity(nactions)
        perm = torch.randperm(cond.shape[0], device=cond.device)
        velocity = lambda c: net(sample=target["x_t"], timestep=target["t"].view(-1), target_t=target["target_t"],
                                 vis_cond=c.unsqueeze(1)).float().flatten(1)
        was_training = net.training
        net.eval()
        try:
            ref, out = velocity(cond), {}
            for name, g in (("rgb", slice(0, cond.shape[1] - low)), ("proprio", slice(cond.shape[1] - low, None))):
                other = cond.clone()
                other[:, g] = cond[perm][:, g]
                out[f"cami_swap_{name}"] = ((velocity(other) - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-8)).mean()
        finally:
            net.train(was_training)
        return out

    def compute_loss(self, policy, batch, ema_model):
        """batch: obs {cameras [B, K, 3, H, W] uint8, agent_pos [B, Tp, 9]}, action [B, Tp, 9], force [B, Tp, 3],
        contact_label [B, Tp]. -> (loss, logs); logs['bc_loss'] is the plain ManiFlow loss."""
        device = batch["action"].device
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=self.cfg.precision == "bf16"):
            feats, cond = self.encode_frames(policy, batch["obs"])
            loss, logs = self.policy_loss(policy, batch, cond, ema_model)
        nactions = policy.normalizer["action"].normalize(batch["action"])
        phys, phys_logs = self.physics_losses(feats.float(), batch)                     # the heads stay in fp32
        act, act_logs = self.action_loss(policy, cond.float(), batch, nactions)
        total = loss + phys + act
        extra = {**phys_logs, **act_logs}
        if self.training and torch.is_grad_enabled():
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=self.cfg.precision == "bf16"):
                extra.update(self.diagnostics(policy, nactions, cond.detach()))
        logs.update({k: float(v) for k, v in extra.items()})
        logs["cami_total"] = float(total)
        return total, logs
