//! Pure-std Rust numerical guards: IEEE-754 erfc, Blue norm, Neumaier dot, SDD & EP3 collapse.

use std::f64::consts::PI;

const TWO_OVER_SQRT_PI: f64 = 1.1283791670955126;

/// Full IEEE-754 precision erfc(x) (< 1e-14): Maclaurin for |x| < 2.2, Lentz CF for |x| >= 2.2.
pub fn erfc_exact(x: f64) -> f64 {
    if !x.is_finite() { return if x.is_nan() { f64::NAN } else if x > 0.0 { 0.0 } else { 2.0 }; }
    if x == 0.0 { return 1.0; }
    if x < 0.0 { return 2.0 - erfc_exact(-x); }
    if x >= 27.3 { return 0.0; }
    let e = (-x * x).exp();
    if x < 2.2 {
        let (two_x2, mut term, mut sum) = (2.0 * x * x, x, x);
        for k in 1..=40 {
            term *= two_x2 / (2 * k + 1) as f64;
            sum += term;
            if term <= 1e-17 * sum { break; }
        }
        1.0 - TWO_OVER_SQRT_PI * e * sum
    } else {
        let (mut f, mut c, mut d) = (x, x, 0.0f64);
        for k in 1..=80 {
            let ak = 0.5 * k as f64;
            d = x + ak * d; if d.abs() < 1e-30 { d = 1e-30; } d = 1.0 / d;
            c = x + ak / c; if c.abs() < 1e-30 { c = 1e-30; }
            let delta = c * d; f *= delta;
            if (delta - 1.0).abs() < 1e-16 { break; }
        }
        e / (PI.sqrt() * f)
    }
}

#[inline(always)]
fn neumaier_step(s: &mut f64, c: &mut f64, x: f64) {
    let t = *s + x;
    *c += if s.abs() >= x.abs() { (*s - t) + x } else { (x - t) + *s };
    *s = t;
}

fn reduce4_neumaier(s: [f64; 4], c: [f64; 4]) -> f64 {
    let (mut acc, mut comp) = (0.0f64, 0.0f64);
    for k in 0..4 { neumaier_step(&mut acc, &mut comp, s[k]); neumaier_step(&mut acc, &mut comp, c[k]); }
    acc + comp
}

/// Overflow/underflow-safe L2 norm (1e-200 .. 1e200) using max scaling + 4-lane Neumaier sum.
pub fn blue_l2_norm(xs: &[f64]) -> f64 {
    if xs.is_empty() { return 0.0; }
    let mut m = 0.0f64;
    for &v in xs { if v.is_nan() { return f64::NAN; } m = m.max(v.abs()); }
    if !m.is_finite() || m == 0.0 { return m; }
    let (mut s, mut c, inv_m) = ([0.0f64; 4], [0.0f64; 4], 1.0 / m);
    for (i, &v) in xs.iter().enumerate() {
        let lane = i & 3;
        neumaier_step(&mut s[lane], &mut c[lane], (v * inv_m) * (v * inv_m));
    }
    m * reduce4_neumaier(s, c).max(0.0).sqrt()
}

/// 4-lane unrolled compensated FP64 dot product (Neumaier summation).
pub fn pairwise_dot_neumaier(a: &[f64], b: &[f64]) -> f64 {
    let (mut s, mut c) = ([0.0f64; 4], [0.0f64; 4]);
    for i in 0..a.len().min(b.len()) {
        let lane = i & 3;
        neumaier_step(&mut s[lane], &mut c[lane], a[i] * b[i]);
    }
    reduce4_neumaier(s, c)
}

/// Zero-rounding power-of-2 diagonal scaling 2^{-floor(log2(m_i))}.
pub fn pow2_diag_scale(row_amax: &[f64]) -> Vec<f64> {
    row_amax.iter().map(|&m| if !m.is_finite() || m <= 0.0 { 1.0 } else { 2.0f64.powi(-(m.log2().floor() as i32).clamp(-1022, 1022)) }).collect()
}

/// O(N) Weyl-Anderson Scaled Diagonal Dominance lower eigenbound min_i (d_i - r_i / w_i).
pub fn sdd_lower_eigenbound(diag: &[f64], off_abs_sum: &[f64], weights: &[f64]) -> f64 {
    if diag.is_empty() || diag.len() != off_abs_sum.len() || diag.len() != weights.len() { return f64::NAN; }
    let mut lo = f64::INFINITY;
    for i in 0..diag.len() {
        let (d, r, w) = (diag[i], off_abs_sum[i], weights[i]);
        if !d.is_finite() || !r.is_finite() || !w.is_finite() || w <= 0.0 || r < 0.0 { return f64::NAN; }
        lo = lo.min(d - r / w);
    }
    lo
}

/// 3-scalar EP2/EP3 Gram collapse ratio |det(G)| / max((tr(G)/3)^3, 1e-30) in [0, 1].
pub fn ep3_gram_collapse_ratio(v0: [f64; 3], v1: [f64; 3], v2: [f64; 3]) -> f64 {
    let norm3 = |v: [f64; 3]| -> Option<[f64; 3]> {
        let m = v[0].abs().max(v[1].abs()).max(v[2].abs());
        if !m.is_finite() || m <= 1e-30 { None } else { Some([v[0] / m, v[1] / m, v[2] / m]) }
    };
    let us = match (norm3(v0), norm3(v1), norm3(v2)) { (Some(a), Some(b), Some(c)) => [a, b, c], _ => return 0.0 };
    let mut g = [[0.0f64; 3]; 3];
    for a in 0..3 { for b in 0..3 { g[a][b] = us[a][0] * us[b][0] + us[a][1] * us[b][1] + us[a][2] * us[b][2]; } }
    let det = g[0][0] * (g[1][1] * g[2][2] - g[1][2] * g[2][1])
        - g[0][1] * (g[1][0] * g[2][2] - g[1][2] * g[2][0])
        + g[0][2] * (g[1][0] * g[2][1] - g[1][1] * g[2][0]);
    let tr3 = (g[0][0] + g[1][1] + g[2][2]) / 3.0;
    (det.abs() / (tr3 * tr3 * tr3).max(1e-30)).clamp(0.0, 1.0)
}

/// Fail-closed finiteness validator for FFI float slices.
pub fn validate_finite_f64(xs: &[f64], label: &str) -> Result<(), String> {
    if xs.iter().any(|x| !x.is_finite()) { Err(format!("non-finite value in {label}")) } else { Ok(()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn guards_precision_and_extremes() {
        assert!((erfc_exact(0.0) - 1.0).abs() < 1e-15 && (erfc_exact(1.0) - 0.15729920705028513).abs() < 1e-14);
        assert!((erfc_exact(2.5) - 0.0004069520174449589).abs() < 1e-14 && (erfc_exact(-1.5) - 1.9661051464753108).abs() < 1e-14);
        assert!(((blue_l2_norm(&[3e200, 4e200]) / 5e200) - 1.0).abs() < 1e-14);
        assert!(((blue_l2_norm(&[3e-200, 4e-200]) / 5e-200) - 1.0).abs() < 1e-14);
        assert!((pairwise_dot_neumaier(&[1e16, 1.0, -1e16, 2.0], &[1.0, 1.0, 1.0, 1.0]) - 3.0).abs() < 1e-12);
        assert_eq!(pow2_diag_scale(&[3.0, 0.25, 0.0]), vec![0.5, 4.0, 1.0]);
        assert!(sdd_lower_eigenbound(&[5.0, 4.0], &[1.0, 1.0], &[1.0, 1.0]) > 2.9 && sdd_lower_eigenbound(&[1.0, 1.0], &[3.0, 3.0], &[1.0, 1.0]) < 0.0);
        assert!(ep3_gram_collapse_ratio([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]) < 1e-10);
        assert!(ep3_gram_collapse_ratio([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]) > 0.99);
        assert!(validate_finite_f64(&[1.0, f64::NAN], "x").is_err());
    }
}
