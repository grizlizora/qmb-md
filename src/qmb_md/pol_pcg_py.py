"""Matrix-free PyTorch Jacobi-PCG solver for coupled SQE + Thole + 3D PME-FFT."""

from __future__ import annotations

import math

import torch

from qmb_md.pme_fft import PMEBasis
from qmb_md.topology import MolecularTopology


def pcg_pol_torch(
    n: int, topo: MolecularTopology, bw: torch.Tensor, eta: torch.Tensor, inv_a: torch.Tensor,
    sw: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, je: torch.Tensor, ce: torch.Tensor,
    ct: torch.Tensor, disp: torch.Tensor, pme: PMEBasis | None, kappa: float, ke: float,
    rhs: torch.Tensor, max_iters: int, tol: float,
    *, x0: torch.Tensor | None = None,
    onsager_r_rel: torch.Tensor | None = None, onsager_k: float = 0.0,
) -> tuple[torch.Tensor, int]:
    """Device-agnostic O(N log N) matrix-free Jacobi-PCG with warm-start x0 & optional SCRF."""
    ne, dev, dt = int(topo.bonds.shape[0]), rhs.device, rhs.dtype
    bu, bv = (topo.bonds[:, 0], topo.bonds[:, 1]) if ne > 0 else (src[:0], src[:0])
    eta_d = (eta + onsager_r_rel.diagonal()) if (onsager_r_rel is not None and onsager_k < 0.0) else eta  # noqa: E501
    dp = (bw * bw * (eta_d[bu] + eta_d[bv]) + kappa).clamp_min(1e-6) if ne > 0 else rhs[:0]
    inv_d = torch.cat([1.0 / dp, (1.0 / (ke * inv_a).clamp_min(1e-6)).repeat_interleave(3)])
    has_e = src.numel() > 0
    ced = ce.unsqueeze(-1) * disp if has_e else disp
    ctd = ct.unsqueeze(-1) * disp if has_e else disp
    ce_u, sw_u, ia_u = ce.unsqueeze(-1), sw.unsqueeze(-1), inv_a.unsqueeze(-1)
    qp = torch.empty(n, device=dev, dtype=dt)
    phi_m = torch.empty(n, device=dev, dtype=dt)
    e_t = torch.empty((n, 3), device=dev, dtype=dt)

    def _mv(x: torch.Tensor) -> torch.Tensor:
        xp, xv = x[:ne], x[ne:].reshape(n, 3)
        qp.zero_()
        if ne > 0:
            fx = bw * xp
            qp.index_add_(0, bu, fx)
            qp.index_add_(0, bv, -fx)
        mu = sw_u * xv
        jq = eta * qp + (pme.apply_j(qp) if pme is not None else 0.0)
        phi_m.zero_()
        e_t.zero_()
        if has_e:
            jq.index_add_(0, src, je * qp[dst]).index_add_(0, dst, je * qp[src])
            mu_s, mu_d = mu[src], mu[dst]
            md_s, md_d = (disp * mu_s).sum(dim=-1), (disp * mu_d).sum(dim=-1)
            phi_m.index_add_(0, src, -ce * md_d).index_add_(0, dst, ce * md_s)
            e_t.index_add_(0, src, md_d.unsqueeze(-1) * ctd - qp[dst].unsqueeze(-1) * ced - ce_u * mu_d)  # noqa: E501
            e_t.index_add_(0, dst, md_s.unsqueeze(-1) * ctd + qp[src].unsqueeze(-1) * ced - ce_u * mu_s)  # noqa: E501
        if onsager_r_rel is not None:
            if onsager_k > 0.0:
                ef_rf = onsager_k * (qp.unsqueeze(-1) * onsager_r_rel + mu).sum(dim=0)
                jq = jq - ke * (onsager_r_rel @ ef_rf)
                e_t.add_(ef_rf)
            elif onsager_k < 0.0:
                jq = jq + onsager_r_rel @ qp
        pu, pv = jq[bu] + ke * phi_m[bu], jq[bv] + ke * phi_m[bv]
        op = bw * (pu - pv) + kappa * xp if ne > 0 else xp
        return torch.cat([op, (ke * (ia_u * xv - sw_u * e_t)).reshape(-1)])

    if x0 is not None and x0.shape == rhs.shape:
        x = x0.to(device=dev, dtype=dt).clone()
        r = rhs - _mv(x)
    else:
        x, r = torch.zeros_like(rhs), rhs.clone()
    p, rz = r * inv_d, (r * r * inv_d).sum()
    tol2 = (tol * tol) * float((rhs * rhs).sum().clamp_min(1.0).item())
    iters = 0
    for it in range(max_iters):
        if float((r * r).sum().item()) <= tol2:
            break
        ap = _mv(p)
        pap = float((p * ap).sum().item())
        if not math.isfinite(pap) or pap <= 1e-30:
            raise RuntimeError("non-SPD breakdown in matrix-free PCG")
        alpha = float(rz.item()) / pap
        x.add_(p, alpha=alpha)
        r.add_(ap, alpha=-alpha)
        z = r * inv_d
        rz_n = (r * z).sum()
        p.mul_(float(rz_n / rz.clamp_min(1e-30))).add_(z)
        rz = rz_n
        iters = it + 1
    return x, iters
