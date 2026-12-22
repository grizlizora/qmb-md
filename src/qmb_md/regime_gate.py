"""Smooth C1 multi-prototype ImmuneRegimeGate ported from causal-sheaf (FP64)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from qmb_md import PUZZLE_REGISTRY

__all__ = ["ImmuneRegimeGate"]


def _sq_dists(x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    return (x.unsqueeze(-2) - p).pow(2).sum(dim=-1)


def _adaptive_coreset(x: torch.Tensor, other: torch.Tensor, max_cap: int, tol: float = 0.15) -> torch.Tensor:  # noqa: E501
    xf = x.detach().to(torch.float64).reshape(-1, x.size(-1))
    n = int(xf.size(0))
    if n <= 16: return xf  # noqa: E701
    oth = other.detach().to(device=xf.device, dtype=torch.float64).reshape(-1, xf.size(-1))
    if oth.size(0) > 256:
        oth = oth[torch.linspace(0, oth.size(0) - 1, 256, device=xf.device).round().long()]
    d_other = _sq_dists(xf, oth).min(dim=-1).values
    first = int(torch.argmin(d_other).item())
    chosen, min_d2 = [first], _sq_dists(xf, xf[first : first + 1]).squeeze(-1)
    cap = min(max(1, int(max_cap)), n)
    while len(chosen) < cap:
        rel = min_d2 / (min_d2 + d_other + 1e-12)
        nxt = int(torch.argmax(rel).item())
        if float(rel[nxt].item()) <= float(tol): break  # noqa: E701
        chosen.append(nxt)
        min_d2 = torch.minimum(min_d2, _sq_dists(xf, xf[nxt : nxt + 1]).squeeze(-1))
    return xf[torch.tensor(chosen, device=xf.device, dtype=torch.long)]


def _loo_self_dist(p: torch.Tensor) -> torch.Tensor:
    if p.size(0) <= 1: return torch.zeros(p.size(0), device=p.device, dtype=torch.float64)  # noqa: E701,E501
    d = _sq_dists(p, p); d.fill_diagonal_(float("inf"))  # noqa: E702
    return d.min(dim=-1).values


def _loo_ratios(ap: torch.Tensor, sp_: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    da_s, da_o = _loo_self_dist(ap), _sq_dists(ap, sp_).min(dim=-1).values
    ds_s, ds_o = _loo_self_dist(sp_), _sq_dists(sp_, ap).min(dim=-1).values
    return da_s / (da_s + da_o + 1e-12), ds_o / (ds_o + ds_s + 1e-12)


def _robust_loc_scale(v: torch.Tensor) -> tuple[float, float]:
    med = float(torch.median(v).item())
    return med, 1.4826 * float(torch.median((v - med).abs()).item())


@PUZZLE_REGISTRY.register("quantum_bio_hybrids", "immune_regime_gate")
class ImmuneRegimeGate(nn.Module):
    """C1 smoothstep multi-prototype boundary gate guaranteeing alpha(a_i) == 0 on anchors."""

    active: torch.Tensor; n_anc: torch.Tensor; n_sup: torch.Tensor  # noqa: E702
    anc_proto: torch.Tensor; sup_proto: torch.Tensor  # noqa: E702
    tau_self: torch.Tensor; delta_tau: torch.Tensor  # noqa: E702

    def __init__(self, d_in: int, max_protos: int = 256, novelty_tol: float = 0.15) -> None:
        super().__init__()
        self.d_in, self.max_protos, self.novelty_tol = max(1, int(d_in)), max(1, int(max_protos)), float(novelty_tol)  # noqa: E501
        self.register_buffer("active", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("n_anc", torch.tensor(0, dtype=torch.int64))
        self.register_buffer("n_sup", torch.tensor(0, dtype=torch.int64))
        self.register_buffer("anc_proto", torch.zeros((1, self.d_in), dtype=torch.float64))
        self.register_buffer("sup_proto", torch.zeros((1, self.d_in), dtype=torch.float64))
        self.register_buffer("tau_self", torch.tensor(0.0, dtype=torch.float64))
        self.register_buffer("delta_tau", torch.tensor(1.0, dtype=torch.float64))

    def reset(self) -> bool:
        self.active.fill_(False); self.n_anc.zero_(); self.n_sup.zero_()  # noqa: E702
        self.tau_self.zero_(); self.delta_tau.fill_(1.0)  # noqa: E702
        return False

    def snapshot(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().clone() for k, v in self.named_buffers()}

    def restore(self, snap: Mapping[str, torch.Tensor]) -> None:
        dev = self.active.device
        for k in ("anc_proto", "sup_proto"):
            if k in snap: self.register_buffer(k, snap[k].detach().clone().to(device=dev))  # noqa: E701
        for k in ("active", "n_anc", "n_sup", "tau_self", "delta_tau"):
            if k in snap: getattr(self, k).copy_(snap[k].to(device=dev))  # noqa: E701

    def _load_from_state_dict(self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any) -> None:  # noqa: E501
        for k in ("anc_proto", "sup_proto"):
            key = prefix + k
            if key in state_dict and state_dict[key].shape != getattr(self, k).shape:
                self.register_buffer(k, torch.empty_like(state_dict[key], device=self.active.device, dtype=torch.float64))  # noqa: E501
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def fit_self_boundary(self, anchor_x: torch.Tensor, support_x: torch.Tensor) -> bool:
        dev = self.active.device
        ax = anchor_x.detach().to(device=dev, dtype=torch.float64).reshape(-1, self.d_in)
        sx = support_x.detach().to(device=dev, dtype=torch.float64).reshape(-1, self.d_in)
        if ax.size(0) == 0 or sx.size(0) == 0: return self.reset()  # noqa: E701
        ap = _adaptive_coreset(ax, sx, self.max_protos, self.novelty_tol)
        sp_ = _adaptive_coreset(sx, ax, self.max_protos, self.novelty_tol)
        r_a, r_s = _loo_ratios(ap, sp_)
        mu_a, sig_a = _robust_loc_scale(r_a); mu_s, _ = _robust_loc_scale(r_s)  # noqa: E702
        if mu_s <= mu_a + 0.05: return self.reset()  # noqa: E701
        d_aa, d_as = _sq_dists(ax, ap).min(dim=-1).values, _sq_dists(ax, sp_).min(dim=-1).values
        tau_safe = max(mu_a + max(2.0 * sig_a, 0.25 * (mu_s - mu_a)), float((d_aa / (d_aa + d_as + 1e-12)).max().item()) + 1e-9)  # noqa: E501
        if mu_s <= tau_safe + 1e-4: return self.reset()  # noqa: E701
        self.register_buffer("anc_proto", ap); self.register_buffer("sup_proto", sp_)  # noqa: E702
        self.n_anc.fill_(int(ap.size(0))); self.n_sup.fill_(int(sp_.size(0)))  # noqa: E702
        self.tau_self.fill_(tau_safe); self.delta_tau.fill_(max(mu_s - tau_safe, 1e-4))  # noqa: E702
        self.active.fill_(True); return True  # noqa: E702

    def alpha(self, x: torch.Tensor) -> torch.Tensor:
        if not bool(self.active.item()): return x.new_ones(x.shape[:-1] + (1,))  # noqa: E701
        xf = x.to(dtype=torch.float64)
        ap = self.anc_proto[: int(self.n_anc.item())].to(device=xf.device, dtype=torch.float64)
        sp_ = self.sup_proto[: int(self.n_sup.item())].to(device=xf.device, dtype=torch.float64)
        d_a, d_s = _sq_dists(xf, ap).min(dim=-1).values, _sq_dists(xf, sp_).min(dim=-1).values
        r = d_a / (d_a + d_s + 1e-12)
        u = torch.clamp((r - self.tau_self.to(xf)) / self.delta_tau.to(xf).clamp_min(1e-12), 0.0, 1.0)  # noqa: E501
        return (u * u * (3.0 - 2.0 * u)).unsqueeze(-1).to(dtype=x.dtype)
