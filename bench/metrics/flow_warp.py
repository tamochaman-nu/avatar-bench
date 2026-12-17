"""C2. Optical-flow warp consistency on the orbit split (flow_warp).

Pairs (t, t-k) for k in {short_step, long_step}: frame s = t-k is warped into
frame t and compared with I_t on the valid mask.

Flow: torchvision raft_large (C_T_SKHT_V2), inputs replicate-padded to a
multiple of 8. flow_source=stylized computes it on the method's frames,
flow_source=content on the reference renders (method-independent).

warp_mode=softmax_splat (default): forward softmax splatting (Niklaus & Liu
2020) of I_s with F_{s->t}: every source pixel is splatted bilinearly to its 4
target neighbors with weight exp(beta * Z), Z = -mean_c |I_s - backwarp(I_t,
F_{s->t})|; valid where the summed weight > weight_eps and alpha_t >= thr.
warp_mode=backward: I_s sampled at p + F_{t->s}(p), with a forward-backward
consistency occlusion mask (Sundaram et al. 2010)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from bench.io.cameras import angle_between_axes_deg
from bench.io.dataset import REFERENCE, Subject
from bench.metrics.base import Metric, register
from bench.metrics.quality import lpips_masked, rmse


def get_raft(ctx):
    def factory():
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
        w = Raft_Large_Weights.C_T_SKHT_V2
        return raft_large(weights=w, progress=False).to(ctx.device).eval(), w.transforms()
    return ctx.model("raft_large", factory)


@torch.no_grad()
def compute_flow(ctx, img1: torch.Tensor, img2: torch.Tensor, iters: int = 12) -> torch.Tensor:
    """(3, H, W) [0, 1] pair -> (2, H, W) flow from img1 to img2 (pixels, (dx, dy))."""
    model, tf = get_raft(ctx)
    H, W = img1.shape[-2:]
    ph, pw = (-H) % 8, (-W) % 8
    a = F.pad(img1.unsqueeze(0), (0, pw, 0, ph), mode="replicate")
    b = F.pad(img2.unsqueeze(0), (0, pw, 0, ph), mode="replicate")
    a, b = tf(a.to(ctx.device), b.to(ctx.device))
    flow = model(a, b, num_flow_updates=iters)[-1][0]
    return flow[:, :H, :W]


def backwarp(img: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Samples img (C, H, W) at p + flow(p) (bilinear, border padding)."""
    C, H, W = img.shape
    v, u = torch.meshgrid(torch.arange(H, device=img.device, dtype=img.dtype),
                          torch.arange(W, device=img.device, dtype=img.dtype), indexing="ij")
    x = u + flow[0]
    y = v + flow[1]
    grid = torch.stack([(2 * x + 1) / W - 1, (2 * y + 1) / H - 1], dim=-1).unsqueeze(0)
    return F.grid_sample(img.unsqueeze(0), grid, mode="bilinear", padding_mode="border",
                         align_corners=False)[0]


def softmax_splat(img: torch.Tensor, flow: torch.Tensor, logw: torch.Tensor
                  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward-warps img (C, H, W) by flow (2, H, W) with per-pixel log-weights
    logw (H, W) via bilinear splatting to the 4 neighbors. Returns
    (normalized warp (C, H, W), summed weight (H, W))."""
    C, H, W = img.shape
    dev, dt = img.device, img.dtype
    v, u = torch.meshgrid(torch.arange(H, device=dev, dtype=dt), torch.arange(W, device=dev, dtype=dt),
                          indexing="ij")
    x = (u + flow[0]).reshape(-1)
    y = (v + flow[1]).reshape(-1)
    # Subtract the max for numerical range; it cancels in the normalization.
    w = torch.exp(logw - logw.max()).reshape(-1)
    src = img.reshape(C, -1)
    x0, y0 = torch.floor(x), torch.floor(y)
    num = torch.zeros(C, H * W, device=dev, dtype=dt)
    den = torch.zeros(H * W, device=dev, dtype=dt)
    for dx in (0, 1):
        for dy in (0, 1):
            xi, yi = x0 + dx, y0 + dy
            bw = (1 - (x - xi).abs()) * (1 - (y - yi).abs()) * w
            ok = (xi >= 0) & (xi <= W - 1) & (yi >= 0) & (yi <= H - 1) & (bw > 0)
            idx = (yi[ok] * W + xi[ok]).long()
            # index_put_ with accumulate has a deterministic CUDA kernel (scatter_add_ does not).
            den.index_put_((idx,), bw[ok], accumulate=True)
            for c in range(C):
                num[c].index_put_((idx,), src[c, ok] * bw[ok], accumulate=True)
    out = num / den.clamp_min(1e-12)
    # Undo the max-subtraction so den is the plain sum of exp(beta * Z) * bilinear.
    den = den * torch.exp(logw.max())
    return out.view(C, H, W), den.view(H, W)


def flow_warp_pair(ctx, I_s, I_t, flow_s, flow_t, alpha_t, c: dict):
    """Warps frame s into frame t. flow_s / flow_t: the images flow is computed
    on (stylized or content). Returns (warped (3, H, W), valid mask (H, W))."""
    valid = alpha_t >= c["alpha_threshold"] if alpha_t is not None else torch.ones_like(I_t[0], dtype=torch.bool)
    if c["warp_mode"] == "softmax_splat":
        F_st = compute_flow(ctx, flow_s, flow_t, c["raft_iters"])
        Z = -(I_s - backwarp(I_t, F_st)).abs().mean(0)
        warped, wsum = softmax_splat(I_s, F_st, c["beta"] * Z)
        return warped, valid & (wsum > c["weight_eps"])
    if c["warp_mode"] == "backward":
        F_ts = compute_flow(ctx, flow_t, flow_s, c["raft_iters"])
        F_st = compute_flow(ctx, flow_s, flow_t, c["raft_iters"])
        F_st_at = backwarp(F_st, F_ts)
        diff = ((F_ts + F_st_at) ** 2).sum(0)
        mag = (F_ts ** 2).sum(0) + (F_st_at ** 2).sum(0)
        consistent = diff < 0.01 * mag + 0.5
        return backwarp(I_s, F_ts), valid & consistent
    raise ValueError(f"unknown warp_mode {c['warp_mode']!r}")


@register
class FlowWarp(Metric):
    name = "flow_warp"
    table = "per_pair"
    values = ("rmse", "lpips")
    identity_baseline = True

    def applicable(self, subject: Subject, method: str) -> bool:
        return subject.has_kind(method, "renders", "orbit")

    def compute(self, subject: Subject, method: str) -> list[dict]:
        dev = self.ctx.device
        c = self.c
        cams, order = subject.cameras("orbit")
        have = set(subject.list_cams(method, "orbit"))
        if c["flow_source"] == "content":
            have &= set(subject.list_cams(REFERENCE, "orbit"))
        elif c["flow_source"] != "stylized":
            raise ValueError(f"unknown flow_source {c['flow_source']!r}")
        ids = [o for o in order if o in have]
        rows = []
        for rng, k in (("short", c["short_step"]), ("long", c["long_step"])):
            for idx in range(k, len(ids)):
                t, s = ids[idx], ids[idx - k]
                I_t = subject.image(method, "orbit", t).to(dev)
                I_s = subject.image(method, "orbit", s).to(dev)
                if c["flow_source"] == "content":
                    fs = subject.image(REFERENCE, "orbit", s).to(dev)
                    ft = subject.image(REFERENCE, "orbit", t).to(dev)
                else:
                    fs, ft = I_s, I_t
                alpha_t = subject.alpha_for(method, "orbit", t).to(dev) \
                    if subject.has(method, "alpha", "orbit", t) or subject.has(REFERENCE, "alpha", "orbit", t) else None
                warped, M = flow_warp_pair(self.ctx, I_s, I_t, fs, ft, alpha_t, c)
                row = {"split": "orbit", "view_i": t, "view_j": s, "range": rng,
                       "angle_deg": angle_between_axes_deg(cams[t], cams[s]),
                       "valid_ratio": float(M.float().mean())}
                if M.any():
                    row.update(rmse=rmse(I_t, warped, M),
                               lpips=lpips_masked(I_t, warped, M, c["lpips_mask"], dev), excluded=False)
                else:
                    row.update(rmse=float("nan"), lpips=float("nan"), excluded=True)
                rows.append(row)
        return rows
