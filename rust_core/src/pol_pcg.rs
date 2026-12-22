//! Matrix-free O(N*z + N log N) undirected Jacobi-PCG for SQE + Thole + PME + SCRF Onsager.

pub struct PolMatvecData<'a> {
    pub n: usize, pub n_e: usize, pub bond_u: &'a [u32], pub bond_v: &'a [u32],
    pub bond_w: &'a [f64], pub eta: &'a [f64], pub inv_alpha: &'a [f64], pub s_w: &'a [f64],
    pub src_e: &'a [u32], pub dst_e: &'a [u32], pub j_edge: &'a [f64],
    pub c_e: &'a [f64], pub c_t: &'a [f64], pub disp: &'a [f64],
    pub ons_r: &'a [f64], pub ons_k: f64, pub kappa_sqe: f64, pub ke: f64, pub j_self: f64,
}

struct PolScratch { qp: Vec<f64>, mu: Vec<f64>, jq: Vec<f64>, phi: Vec<f64>, ef: Vec<f64> }

fn apply_pol_hess<F: FnMut(&[f64], &mut [f64]) -> Result<(), &'static str>>(
    d: &PolMatvecData<'_>, x: &[f64], out: &mut [f64], w: &mut PolScratch, pme_cb: &mut F,
) -> Result<(), &'static str> {
    let (n, ne) = (d.n, d.n_e);
    let (xp, xv) = (&x[..ne], &x[ne..]);
    w.qp.fill(0.0); w.phi.fill(0.0); w.ef.fill(0.0);
    for e in 0..ne {
        let f = d.bond_w[e] * xp[e];
        w.qp[d.bond_u[e] as usize] += f; w.qp[d.bond_v[e] as usize] -= f;
    }
    for i in 0..n {
        let s = d.s_w[i];
        w.mu[3 * i] = s * xv[3 * i]; w.mu[3 * i + 1] = s * xv[3 * i + 1]; w.mu[3 * i + 2] = s * xv[3 * i + 2];
        w.jq[i] = (d.eta[i] - d.j_self) * w.qp[i];
    }
    if ne > 0 { pme_cb(&w.qp, &mut w.jq)?; }
    for k in 0..d.src_e.len() {
        let (i, j) = (d.src_e[k] as usize, d.dst_e[k] as usize);
        let je = d.j_edge[k];
        w.jq[i] += je * w.qp[j]; w.jq[j] += je * w.qp[i];
        let (ce, ct) = (d.c_e[k], d.c_t[k]);
        if ce != 0.0 || ct != 0.0 {
            let (dx, dy, dz) = (d.disp[3 * k], d.disp[3 * k + 1], d.disp[3 * k + 2]);
            let (mxi, myi, mzi) = (w.mu[3 * i], w.mu[3 * i + 1], w.mu[3 * i + 2]);
            let (mxj, myj, mzj) = (w.mu[3 * j], w.mu[3 * j + 1], w.mu[3 * j + 2]);
            let (mdi, mdj) = (dx * mxi + dy * myi + dz * mzi, dx * mxj + dy * myj + dz * mzj);
            w.phi[i] -= ce * mdj; w.phi[j] += ce * mdi;
            let (cqi, cqj, cti, ctj) = (ce * w.qp[i], ce * w.qp[j], ct * mdi, ct * mdj);
            w.ef[3 * i] += (ctj - cqj) * dx - ce * mxj; w.ef[3 * i + 1] += (ctj - cqj) * dy - ce * myj; w.ef[3 * i + 2] += (ctj - cqj) * dz - ce * mzj;
            w.ef[3 * j] += (cti + cqi) * dx - ce * mxi; w.ef[3 * j + 1] += (cti + cqi) * dy - ce * myi; w.ef[3 * j + 2] += (cti + cqi) * dz - ce * mzi;
        }
    }
    if d.ons_k > 0.0 {
        let (mut mx, mut my, mut mz) = (0.0, 0.0, 0.0);
        for i in 0..n {
            let q = w.qp[i];
            mx += q * d.ons_r[3 * i] + w.mu[3 * i]; my += q * d.ons_r[3 * i + 1] + w.mu[3 * i + 1]; mz += q * d.ons_r[3 * i + 2] + w.mu[3 * i + 2];
        }
        let (ex, ey, ez) = (d.ons_k * mx, d.ons_k * my, d.ons_k * mz);
        for i in 0..n {
            w.jq[i] -= d.ke * (d.ons_r[3 * i] * ex + d.ons_r[3 * i + 1] * ey + d.ons_r[3 * i + 2] * ez);
            w.ef[3 * i] += ex; w.ef[3 * i + 1] += ey; w.ef[3 * i + 2] += ez;
        }
    }
    for e in 0..ne {
        let (u, v) = (d.bond_u[e] as usize, d.bond_v[e] as usize);
        out[e] = d.bond_w[e] * ((w.jq[u] + d.ke * w.phi[u]) - (w.jq[v] + d.ke * w.phi[v])) + d.kappa_sqe * xp[e];
    }
    for i in 0..n {
        let (ia, sw) = (d.inv_alpha[i], d.s_w[i]);
        for c in 0..3 { let idx = 3 * i + c; out[ne + idx] = d.ke * (ia * xv[idx] - sw * w.ef[idx]); }
    }
    Ok(())
}

/// Solve coupled SQE + Thole + optional PME callback, SCRF Onsager & x0 warm-start via PCG.
pub fn pcg_pol_matrix_free_with_pme<F: FnMut(&[f64], &mut [f64]) -> Result<(), &'static str>>(
    d: &PolMatvecData<'_>, rhs: &[f64], x0: Option<&[f64]>, max_iters: usize, tol: f64, mut pme_cb: F,
) -> Result<(Vec<f64>, usize), &'static str> {
    let (dim, ne_c) = (d.n_e + 3 * d.n, d.src_e.len());
    if d.n == 0 || rhs.len() != dim || d.eta.len() != d.n || d.inv_alpha.len() != d.n || d.s_w.len() != d.n { return Err("invalid polarization dimensions"); }
    if d.bond_u.len() != d.n_e || d.bond_v.len() != d.n_e || d.bond_w.len() != d.n_e
        || d.dst_e.len() != ne_c || d.j_edge.len() != ne_c || d.c_e.len() != ne_c || d.c_t.len() != ne_c
        || d.disp.len() != 3 * ne_c || (d.ons_k > 0.0 && d.ons_r.len() != 3 * d.n) { return Err("slice length mismatch in polarization graph"); }
    if d.bond_u.iter().chain(d.bond_v).chain(d.src_e).chain(d.dst_e).any(|&k| k as usize >= d.n) { return Err("atom index out of bounds"); }
    if rhs.iter().any(|v| !v.is_finite()) { return Err("non-finite entry in polarization rhs"); }
    let mut inv_d = Vec::with_capacity(dim);
    for e in 0..d.n_e { inv_d.push(1.0 / (d.bond_w[e] * d.bond_w[e] * (d.eta[d.bond_u[e] as usize] + d.eta[d.bond_v[e] as usize]) + d.kappa_sqe).max(1e-6)); }
    for i in 0..d.n { let iv = 1.0 / (d.ke * d.inv_alpha[i]).max(1e-6); inv_d.extend_from_slice(&[iv, iv, iv]); }
    let (mut x, mut r, mut ap) = (vec![0.0; dim], rhs.to_vec(), vec![0.0; dim]);
    let mut sc = PolScratch { qp: vec![0.0; d.n], mu: vec![0.0; 3 * d.n], jq: vec![0.0; d.n], phi: vec![0.0; d.n], ef: vec![0.0; 3 * d.n] };
    if let Some(init) = x0 {
        if init.len() != dim || init.iter().any(|v| !v.is_finite()) { return Err("invalid warm-start x0"); }
        x.copy_from_slice(init);
        apply_pol_hess(d, &x, &mut ap, &mut sc, &mut pme_cb)?;
        for i in 0..dim { r[i] -= ap[i]; }
    }
    let mut z: Vec<f64> = (0..dim).map(|i| r[i] * inv_d[i]).collect();
    let (mut p, mut rz) = (z.clone(), r.iter().zip(z.iter()).map(|(a, b)| a * b).sum::<f64>());
    let tol2 = tol * tol * rhs.iter().map(|v| v * v).sum::<f64>().max(1.0);
    let mut iters = 0usize;
    for it in 0..max_iters {
        if rz.abs() < 1e-30 || r.iter().map(|v| v * v).sum::<f64>() <= tol2 { break; }
        apply_pol_hess(d, &p, &mut ap, &mut sc, &mut pme_cb)?;
        let pap: f64 = p.iter().zip(ap.iter()).map(|(a, b)| a * b).sum();
        if !pap.is_finite() || pap <= 1e-30 { return Err("non-SPD breakdown in matrix-free PCG"); }
        let (alpha, mut rz_new) = (rz / pap, 0.0);
        for i in 0..dim { x[i] += alpha * p[i]; r[i] -= alpha * ap[i]; z[i] = r[i] * inv_d[i]; rz_new += r[i] * z[i]; }
        if rz.abs() < 1e-30 { break; }
        let beta = rz_new / rz;
        for i in 0..dim { p[i] = z[i] + beta * p[i]; }
        rz = rz_new; iters = it + 1;
    }
    Ok((x, iters))
}

pub fn pcg_pol_matrix_free(d: &PolMatvecData<'_>, rhs: &[f64], max_iters: usize, tol: f64) -> Result<(Vec<f64>, usize), &'static str> {
    pcg_pol_matrix_free_with_pme(d, rhs, None, max_iters, tol, |_, _| Ok(()))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matrix_free_pcg_converges_and_warm_starts() {
        let d = PolMatvecData {
            n: 2, n_e: 1, bond_u: &[0], bond_v: &[1], bond_w: &[1.0], eta: &[13.0, 14.0],
            inv_alpha: &[1.2, 2.0], s_w: &[1.0, 1.0], src_e: &[0], dst_e: &[1],
            j_edge: &[2.0], c_e: &[0.0], c_t: &[0.0], disp: &[1.0, 0.0, 0.0],
            ons_r: &[], ons_k: 0.0, kappa_sqe: 10.0, ke: 14.4, j_self: 0.0,
        };
        let rhs = [3.3, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0];
        let (x, it) = pcg_pol_matrix_free(&d, &rhs, 32, 1e-12).unwrap();
        assert!(it > 0 && (x[0] - 3.3 / 33.0).abs() < 1e-11);
        let (_, it_w) = pcg_pol_matrix_free_with_pme(&d, &rhs, Some(&x), 32, 1e-12, |_, _| Ok(())).unwrap();
        assert_eq!(it_w, 0);
        let bad = PolMatvecData { disp: &[1.0, 0.0], ..d };
        assert!(pcg_pol_matrix_free(&bad, &rhs, 8, 1e-12).is_err());
    }
}
