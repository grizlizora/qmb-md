"""Overlap-save FIR frequency-shaped adQTB-r thermostat with UV cutoff & Hann qFDT."""

from __future__ import annotations

import math

import torch

from qmb_md import PUZZLE_REGISTRY
from qmb_md.contracts import AMU_TO_EV_FS2_ANG2, HBAR_EV_FS, KB_EV_PER_K, AtomState, check_finite
from qmb_md.integrators import ForceFn


def theta_quantum_ev(omega_inv_fs: torch.Tensor, temperature_k: float) -> torch.Tensor:
    """Exact QTB quantum thermal energy theta(w,T) = (hbar*w/2) coth(hbar*w/(2 k_B T)) [eV]."""
    kbt = max(1e-9, KB_EV_PER_K * float(temperature_k))
    x = (HBAR_EV_FS * omega_inv_fs.abs()) / kbt
    small = x < 1e-4
    x_safe = torch.where(small, torch.ones_like(x), x)
    ratio = torch.where(small, 1.0 + x * x / 12.0, 0.5 * x_safe / torch.tanh(0.5 * x_safe))
    return kbt * ratio


@PUZZLE_REGISTRY.register("integrators", "adqtb_r_block_fft")
class AdQTBRThermostat:
    """Stationary overlap-save FIR adQTB-r: UV-tapered theta(w,T), Hann qFDT & freeze."""

    def __init__(
        self, n_atoms: int, dt_fs: float, *, n_seg: int = 64,
        temperature_k: float = 300.0, gamma0_inv_fs: float = 0.005,
        adapt_rate: float = 0.15, seed: int = 42,
        omega_cut_inv_fs: float = 1.35, omega_width_inv_fs: float = 0.15,
        device: torch.device | None = None,
    ) -> None:
        if n_seg < 8 or (n_seg % 2) != 0: raise ValueError(f"n_seg must be even >= 8, got {n_seg}")  # noqa: E501,E701
        self.n_atoms, self.dt_fs, self.n_seg, self.temperature_k = int(n_atoms), float(dt_fs), int(n_seg), float(temperature_k)  # noqa: E501
        self.gamma0_inv_fs, self.adapt_rate = max(1e-6, float(gamma0_inv_fs)), max(0.0, float(adapt_rate))  # noqa: E501
        self.device = torch.device("cpu") if device is None else device
        self._gen = torch.Generator(device="cpu").manual_seed(seed)
        self._n_fft = max(1024, max(1, (1024 + self.n_seg - 1) // self.n_seg) * self.n_seg)
        self._m_ker = min(256, self._n_fft // 4); self._hop = self._n_fft - self._m_ker  # noqa: E702
        self._om_fft = (2.0 * math.pi * torch.fft.rfftfreq(self._n_fft, d=self.dt_fs)).to(device=self.device, dtype=torch.float64)  # noqa: E501
        self.omega_grid = (2.0 * math.pi * torch.fft.rfftfreq(self.n_seg, d=self.dt_fs)).to(device=self.device, dtype=torch.float64)  # noqa: E501
        oc, ow = float(omega_cut_inv_fs), max(1e-3, float(omega_width_inv_fs))
        uv_f, uv_s = torch.sigmoid((oc - self._om_fft) / ow), torch.sigmoid((oc - self.omega_grid) / ow)  # noqa: E501
        hw_f = 0.5 * self._om_fft * self.dt_fs
        sinc_f = torch.where(hw_f.abs() < 1e-6, torch.ones_like(hw_f), torch.sin(hw_f) / hw_f.clamp_min(1e-6))  # noqa: E501
        self._theta_fft = theta_quantum_ev(self._om_fft, self.temperature_k) * uv_f / (sinc_f * sinc_f).clamp_min(0.25)  # noqa: E501
        self.theta_grid = theta_quantum_ev(self.omega_grid, self.temperature_k) * uv_s
        kbt = max(1e-9, KB_EV_PER_K * self.temperature_k)
        excess = float(torch.trapezoid(self.gamma0_inv_fs * (self._theta_fft - kbt).clamp_min(0.0) / (self._om_fft ** 2 + self.gamma0_inv_fs ** 2), self._om_fft).item()) * (2.0 / (math.pi * kbt))  # noqa: E501
        self._dc_scale = math.sqrt(max(0.5, 1.0 - excess))
        self._ker_win = torch.hann_window(self._m_ker, periodic=False, device=self.device, dtype=torch.float64)  # noqa: E501
        hann = torch.hann_window(self.n_seg, periodic=True, device=self.device, dtype=torch.float64)
        self._hann = (hann / torch.sqrt((hann * hann).mean().clamp_min(1e-12)))[:, None, None]
        self.gamma_r = torch.full_like(self.omega_grid, self.gamma0_inv_fs)
        self.frozen, self.blocks_completed, self._pos_in_block = False, 0, self.n_seg
        self._r_block: torch.Tensor | None = None; self._w_prev: torch.Tensor | None = None  # noqa: E702
        self._buf = torch.empty((0, self.n_atoms, 3), device=self.device, dtype=torch.float64)
        self._v_hist = torch.zeros((self.n_seg, self.n_atoms, 3), device=self.device, dtype=torch.float64)  # noqa: E501
        self._m_last: torch.Tensor | None = None

    def freeze(self) -> None: self.frozen = True
    def unfreeze(self) -> None: self.frozen = False

    def _fir_transfer(self) -> torch.Tensor:
        idx = torch.searchsorted(self.omega_grid, self._om_fft).clamp(1, self.omega_grid.numel() - 1)  # noqa: E501
        w0, w1 = self.omega_grid[idx - 1], self.omega_grid[idx]
        t = ((self._om_fft - w0) / (w1 - w0).clamp_min(1e-12)).clamp(0.0, 1.0)
        g_fft = (1.0 - t) * self.gamma_r[idx - 1] + t * self.gamma_r[idx]
        spec = torch.sqrt((2.0 * g_fft * self._theta_fft / self.dt_fs).clamp_min(0.0))
        h_win = torch.roll(torch.fft.irfft(spec, n=self._n_fft), shifts=self._m_ker // 2, dims=0)[: self._m_ker] * self._ker_win  # noqa: E501
        h_win = h_win + ((spec[0] * self._dc_scale - h_win.sum()) / self._ker_win.sum()) * self._ker_win  # noqa: E501
        h_pad = torch.zeros(self._n_fft, device=self.device, dtype=torch.float64); h_pad[: self._m_ker] = h_win  # noqa: E501,E702
        out: torch.Tensor = torch.fft.rfft(h_pad); return out  # noqa: E702

    def _gen_fir_chunk(self, masses_amu: torch.Tensor) -> torch.Tensor:
        m_eff = masses_amu.to(device=self.device, dtype=torch.float64) * AMU_TO_EV_FS2_ANG2
        if self._w_prev is None: self._w_prev = torch.randn((self._m_ker, self.n_atoms, 3), generator=self._gen, dtype=torch.float64).to(self.device)  # noqa: E501,E701
        w_new = torch.randn((self._hop, self.n_atoms, 3), generator=self._gen, dtype=torch.float64).to(self.device)  # noqa: E501
        w_blk = torch.cat([self._w_prev, w_new], dim=0); self._w_prev = w_blk[-self._m_ker :]  # noqa: E702
        y = torch.fft.irfft(torch.fft.rfft(w_blk, dim=0) * self._fir_transfer()[:, None, None], n=self._n_fft, dim=0)[self._m_ker :]  # noqa: E501
        return check_finite(y * torch.sqrt(m_eff)[None, :, None], "adqtb_r_noise")

    def _synthesize_block(self, masses_amu: torch.Tensor) -> torch.Tensor:
        while self._buf.shape[0] < self.n_seg: self._buf = torch.cat([self._buf, self._gen_fir_chunk(masses_amu)], dim=0)  # noqa: E501,E701
        out = self._buf[: self.n_seg].clone(); self._buf = self._buf[self.n_seg :]  # noqa: E702
        return out

    def _adapt_gamma_r(self) -> None:
        if self.frozen or self._r_block is None or self._m_last is None: return  # noqa: E701
        m_eff = self._m_last.to(device=self.device, dtype=torch.float64) * AMU_TO_EV_FS2_ANG2
        v_fft, r_fft = torch.fft.rfft(self._v_hist * self._hann, dim=0), torch.fft.rfft(self._r_block * self._hann, dim=0)  # noqa: E501
        scale = self.dt_fs / float(self.n_seg)
        c_vv, c_vf = scale * (v_fft.real ** 2 + v_fft.imag ** 2), scale * (v_fft.real * r_fft.real + v_fft.imag * r_fft.imag)  # noqa: E501
        g_dt = self.gamma0_inv_fs * self.dt_fs
        g_disc = (2.0 / self.dt_fs) * math.tanh(0.5 * g_dt) if g_dt > 1e-6 else self.gamma0_inv_fs
        r_scale = (1.0 - math.exp(-g_dt)) / g_dt if g_dt > 1e-6 else 1.0
        resid = (m_eff[None, :, None] * g_disc * c_vv - r_scale * c_vf).mean(dim=(1, 2))
        delta = (self.theta_grid > 1e-4).to(torch.float64) * self.adapt_rate * self.gamma0_inv_fs * resid / self.theta_grid.clamp_min(1e-4)  # noqa: E501
        delta[0] = 0.0
        self.gamma_r = (self.gamma_r - delta).clamp(min=0.5 * self.gamma0_inv_fs, max=3.0 * self.gamma0_inv_fs)  # noqa: E501
        self.gamma_r[0] = self.gamma0_inv_fs

    def step(
        self, state: AtomState, velocities: torch.Tensor, force_fn: ForceFn,
        *, f_in: torch.Tensor | None = None,
    ) -> tuple[AtomState, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance 1 BAOAB-adQTB-r step reusing f_in (1 force evaluation/step)."""
        st = state.to_fp64_safe(); masses = st.resolved_masses()  # noqa: E702
        m_eff = (masses * AMU_TO_EV_FS2_ANG2).unsqueeze(-1)
        if self._pos_in_block >= self.n_seg:
            if self._r_block is not None: self._adapt_gamma_r(); self.blocks_completed += 1  # noqa: E501,E701,E702
            self._r_block = self._synthesize_block(masses); self._pos_in_block = 0  # noqa: E702
        self._m_last = masses.detach(); assert self._r_block is not None  # noqa: E702
        r_now, dt = self._r_block[self._pos_in_block], self.dt_fs
        f0 = force_fn(st)[1] if f_in is None else f_in
        v = velocities.to(device=st.positions.device, dtype=torch.float64)
        v_pre = v + 0.5 * dt * (f0 / m_eff); s_mid = st.with_positions(st.positions + 0.5 * dt * v_pre)  # noqa: E501,E702
        c1 = math.exp(-self.gamma0_inv_fs * dt)
        c_r = (1.0 - c1) / self.gamma0_inv_fs if self.gamma0_inv_fs * dt > 1e-6 else dt
        v_post = c1 * v_pre + c_r * (r_now / m_eff)
        self._v_hist[self._pos_in_block] = 0.5 * (v_pre.detach() + v_post.detach()); self._pos_in_block += 1  # noqa: E501,E702
        s_new = s_mid.with_positions(s_mid.positions + 0.5 * dt * v_post); e_pot, f1 = force_fn(s_new)  # noqa: E501,E702
        return s_new, check_finite(v_post + 0.5 * dt * (f1 / m_eff), "adqtb_r_v"), f1, e_pot

    def noise_power_spectrum(self, masses_amu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (omega_grid, mean_PSD) evaluated on a full n_fft synthesized stream."""
        while self._buf.shape[0] < self._n_fft:
            self._buf = torch.cat([self._buf, self._gen_fir_chunk(masses_amu)], dim=0)
        blk = self._buf[: self._n_fft].clone(); self._buf = self._buf[self._n_fft :]  # noqa: E702
        w = torch.hann_window(self._n_fft, periodic=True, device=self.device, dtype=torch.float64)
        r_fft = torch.fft.rfft(blk * (w / torch.sqrt((w * w).mean().clamp_min(1e-12)))[:, None, None], dim=0)  # noqa: E501
        psd = (r_fft.real ** 2 + r_fft.imag ** 2).mean(dim=(1, 2)) / float(self._n_fft)
        return self.omega_grid, psd[:: (self._n_fft // self.n_seg)]
