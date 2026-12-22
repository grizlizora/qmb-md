//! Bounds-checked symmetric-edge sparse PCG Laplacian solvers.

/// Symmetric-edge Sparse PCG Laplacian solver for QEq charge equilibration.
pub fn pcg_sym_laplacian(
    n: usize, edges_u: &[u32], edges_v: &[u32], weights: &[f64],
    rhs: &[f64], max_iters: usize, tol: f64,
) -> Result<(Vec<f64>, usize), &'static str> {
    if n == 0 || rhs.len() != n { return Err("rhs length must equal n > 0"); }
    if edges_u.len() != edges_v.len() || edges_u.len() != weights.len() {
        return Err("edge slice lengths mismatch");
    }
    let mut diag = vec![1e-6f64; n];
    for (eid, (&u, &v)) in edges_u.iter().zip(edges_v.iter()).enumerate() {
        let (ui, vi, w) = (u as usize, v as usize, weights[eid]);
        if ui >= n || vi >= n || !w.is_finite() || w < 0.0 { return Err("invalid edge or weight"); }
        diag[ui] += w;
        diag[vi] += w;
    }
    let matvec = |x: &[f64], out: &mut [f64]| {
        for i in 0..n { out[i] = 1e-6 * x[i]; }
        for (eid, (&u, &v)) in edges_u.iter().zip(edges_v.iter()).enumerate() {
            let (ui, vi) = (u as usize, v as usize);
            let flow = weights[eid] * (x[ui] - x[vi]);
            out[ui] += flow;
            out[vi] -= flow;
        }
    };
    let (mut x, mut r, mut ap) = (vec![0.0; n], rhs.to_vec(), vec![0.0; n]);
    let mut z: Vec<f64> = (0..n).map(|i| r[i] / diag[i]).collect();
    let mut p = z.clone();
    let mut rz: f64 = r.iter().zip(z.iter()).map(|(a, b)| a * b).sum();
    let tol2 = tol * tol * rhs.iter().map(|v| v * v).sum::<f64>().max(1.0);
    let mut iters_done = 0usize;
    for it in 0..max_iters {
        if rz.abs() < 1e-30 || r.iter().map(|v| v * v).sum::<f64>() <= tol2 { break; }
        matvec(&p, &mut ap);
        let pap: f64 = p.iter().zip(ap.iter()).map(|(a, b)| a * b).sum();
        if !pap.is_finite() || pap <= 1e-30 { return Err("non-SPD breakdown in Laplacian PCG"); }
        let (alpha, mut rz_new) = (rz / pap, 0.0);
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            z[i] = r[i] / diag[i];
            rz_new += r[i] * z[i];
        }
        if rz.abs() < 1e-30 { break; }
        let beta = rz_new / rz;
        for i in 0..n { p[i] = z[i] + beta * p[i]; }
        rz = rz_new;
        iters_done = it + 1;
    }
    Ok((x, iters_done))
}

/// Jacobi-PCG solver for dense SPD matrix A x = b (used for SQE/QEq & Thole dipoles).
pub fn pcg_dense_spd(
    a_flat: &[f64], rhs: &[f64], max_iters: usize, tol: f64,
) -> Result<(Vec<f64>, usize), &'static str> {
    let n = rhs.len();
    if n == 0 || a_flat.len() != n * n { return Err("a_flat must have length n*n with n > 0"); }
    if rhs.iter().any(|v| !v.is_finite()) || a_flat.iter().any(|v| !v.is_finite()) {
        return Err("non-finite entry in SPD system");
    }
    let mut inv_d = Vec::with_capacity(n);
    for i in 0..n {
        let d = a_flat[i * n + i];
        if d <= 1e-15 { return Err("non-positive diagonal in SPD matrix"); }
        inv_d.push(1.0 / d);
    }
    let (mut x, mut r, mut ap) = (vec![0.0; n], rhs.to_vec(), vec![0.0; n]);
    let mut z: Vec<f64> = (0..n).map(|i| r[i] * inv_d[i]).collect();
    let mut p = z.clone();
    let mut rz: f64 = r.iter().zip(z.iter()).map(|(a, b)| a * b).sum();
    let tol2 = tol * tol * rhs.iter().map(|v| v * v).sum::<f64>().max(1.0);
    let mut iters_done = 0usize;
    for it in 0..max_iters {
        if rz.abs() < 1e-30 || r.iter().map(|v| v * v).sum::<f64>() <= tol2 { break; }
        for i in 0..n {
            let row = &a_flat[i * n..(i + 1) * n];
            ap[i] = row.iter().zip(p.iter()).map(|(a, b)| a * b).sum();
        }
        let pap: f64 = p.iter().zip(ap.iter()).map(|(a, b)| a * b).sum();
        if !pap.is_finite() || pap <= 1e-30 { return Err("non-SPD breakdown in dense PCG"); }
        let (alpha, mut rz_new) = (rz / pap, 0.0);
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            z[i] = r[i] * inv_d[i];
            rz_new += r[i] * z[i];
        }
        if rz.abs() < 1e-30 { break; }
        let beta = rz_new / rz;
        for i in 0..n { p[i] = z[i] + beta * p[i]; }
        rz = rz_new;
        iters_done = it + 1;
    }
    Ok((x, iters_done))
}

/// Charge-conserving QEq solve: min_q [chi.q + 0.5 q^T A q] s.t. sum(q) == q_tot via Schur PCG.
pub fn pcg_qeq_solve(
    a_flat: &[f64], chi: &[f64], q_tot: f64, max_iters: usize, tol: f64,
) -> Result<(Vec<f64>, usize), &'static str> {
    if !q_tot.is_finite() { return Err("q_tot must be finite"); }
    let n = chi.len();
    let neg_chi: Vec<f64> = chi.iter().map(|&c| -c).collect();
    let ones = vec![1.0; n];
    let (y, it1) = pcg_dense_spd(a_flat, &neg_chi, max_iters, tol)?;
    let (w, it2) = pcg_dense_spd(a_flat, &ones, max_iters, tol)?;
    let sum_w: f64 = w.iter().sum();
    if sum_w.abs() <= 1e-15 { return Err("degenerate QEq Schur complement"); }
    let lam = (q_tot - y.iter().sum::<f64>()) / sum_w;
    let mut q: Vec<f64> = (0..n).map(|i| y[i] + lam * w[i]).collect();
    let corr = (q_tot - q.iter().sum::<f64>()) / (n.max(1) as f64);
    for qi in &mut q { *qi += corr; }
    Ok((q, it1 + it2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qeq_schur_pcg_and_validation() {
        let a = vec![12.0, 2.0, 2.0, 2.0, 14.0, 1.5, 2.0, 1.5, 14.0];
        let chi = vec![8.7, 4.5, 4.5];
        let (q, _) = pcg_qeq_solve(&a, &chi, 0.0, 64, 1e-13).unwrap();
        assert!(q.iter().sum::<f64>().abs() < 1e-12);
        assert!(pcg_dense_spd(&[-1.0], &[1.0], 10, 1e-10).is_err());
        assert!(pcg_qeq_solve(&a[..4], &chi, 0.0, 10, 1e-10).is_err());
    }
}
