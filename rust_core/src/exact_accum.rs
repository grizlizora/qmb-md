//! QARZITE P1 halfEvenDiv 64/128-bit fixed-point force & charge accumulators (0.0 drift).

/// Exact round-half-to-even integer division in 128-bit signed arithmetic (overflow-safe).
pub fn half_even_div(num: i128, den: i128) -> Result<i128, &'static str> {
    if den <= 0 {
        return Err("denominator must be > 0");
    }
    if num == i128::MIN && den == 1 {
        return Ok(i128::MIN);
    }
    let neg = num < 0;
    let abs_n = num.unsigned_abs();
    let abs_d = den as u128;
    let q = abs_n / abs_d;
    let r = abs_n % abs_d;
    let half = abs_d / 2;
    let odd_d = (abs_d & 1) == 1;
    let round_up = if odd_d { r > half } else { r > half || (r == half && (q & 1) == 1) };
    let mag = if round_up { q.checked_add(1).ok_or("i128 overflow")? } else { q };
    if neg {
        if mag == (i128::MAX as u128) + 1 { Ok(i128::MIN) } else { Ok(-(mag as i128)) }
    } else if mag <= i128::MAX as u128 {
        Ok(mag as i128)
    } else {
        Err("i128 positive overflow")
    }
}

/// Quantize a finite float into fixed-point i128 units using exact half-even rounding.
pub fn to_fixed_i128(val: f64, scale: i128) -> Result<i128, &'static str> {
    if !val.is_finite() { return Err("non-finite value in fixed-point accumulator"); }
    if scale <= 0 { return Err("scale must be > 0"); }
    let scaled = val * (scale as f64);
    if !scaled.is_finite() || scaled.abs() >= 1e30 { return Err("fixed-point overflow"); }
    let floor_v = scaled.floor();
    let frac = scaled - floor_v;
    let base = floor_v as i128;
    Ok(if frac > 0.5 || (frac == 0.5 && (base & 1) != 0) { base + 1 } else { base })
}

/// Accumulate pairwise forces into exact 128-bit Newton-3rd-law buffer (0.0 COM drift).
pub fn accumulate_pair_forces_exact(
    n_atoms: usize, pairs_u: &[u32], pairs_v: &[u32], pair_forces: &[f64], scale: i128,
) -> Result<(Vec<f64>, [i128; 3]), &'static str> {
    if scale <= 0 { return Err("scale must be > 0"); }
    if pairs_u.len() != pairs_v.len() || pair_forces.len() != pairs_u.len() * 3 {
        return Err("pair_u, pair_v, and pair_forces length mismatch");
    }
    let mut acc = vec![0i128; n_atoms * 3];
    for (idx, (&u, &v)) in pairs_u.iter().zip(pairs_v.iter()).enumerate() {
        let (ui, vi) = (u as usize, v as usize);
        if ui >= n_atoms || vi >= n_atoms { return Err("pair atom index out of bounds"); }
        for c in 0..3 {
            let fq = to_fixed_i128(pair_forces[3 * idx + c], scale)?;
            acc[3 * ui + c] = acc[3 * ui + c].checked_add(fq).ok_or("force accumulator overflow")?;
            acc[3 * vi + c] = acc[3 * vi + c].checked_sub(fq).ok_or("force accumulator overflow")?;
        }
    }
    let (mut net, mut out, inv_s) = ([0i128; 3], vec![0.0f64; n_atoms * 3], 1.0 / (scale as f64));
    for i in 0..n_atoms {
        for c in 0..3 {
            let v = acc[3 * i + c];
            net[c] += v;
            out[3 * i + c] = (v as f64) * inv_s;
        }
    }
    Ok((out, net))
}

/// Reconcile atomic fluctuating charges in exact 128-bit units so sum(q_i) == Q_tot.
pub fn reconcile_charges_exact(
    charges: &[f64], q_tot: f64, scale: i128,
) -> Result<(Vec<f64>, i128), &'static str> {
    if scale <= 0 { return Err("scale must be > 0"); }
    let n = charges.len();
    if n == 0 { return Ok((Vec::new(), 0)); }
    let target = to_fixed_i128(q_tot, scale)?;
    let mut q_int = Vec::with_capacity(n);
    for &q in charges { q_int.push(to_fixed_i128(q, scale)?); }
    let per_atom = half_even_div(target - q_int.iter().copied().sum::<i128>(), n as i128)?;
    for q in &mut q_int { *q += per_atom; }
    let residual = target - q_int.iter().copied().sum::<i128>();
    let step = if residual >= 0 { 1i128 } else { -1i128 };
    for k in 0..(residual.unsigned_abs() as usize) { q_int[k % n] += step; }
    let final_err = target - q_int.iter().copied().sum::<i128>();
    let inv_s = 1.0 / (scale as f64);
    Ok((q_int.iter().map(|&q| (q as f64) * inv_s).collect(), final_err))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_even_and_guards() {
        assert_eq!(half_even_div(5, 2).unwrap(), 2);
        assert_eq!(half_even_div(7, 2).unwrap(), 4);
        assert_eq!(half_even_div(i128::MIN, 1).unwrap(), i128::MIN);
        assert!(half_even_div(1, 0).is_err());
        assert!(to_fixed_i128(f64::NAN, 1000).is_err());
        assert!(accumulate_pair_forces_exact(2, &[0], &[5], &[1.0, 0.0, 0.0], 1000).is_err());
    }

    #[test]
    fn newton_third_law_and_charge_zero_drift() {
        let (f, net) = accumulate_pair_forces_exact(
            3, &[0, 1, 2], &[1, 2, 0], &[1.2, -0.5, 0.25, -0.7, 0.3, -0.1, 0.4, 0.2, 0.8], 1_000_000_000,
        ).unwrap();
        assert_eq!(net, [0, 0, 0]);
        assert!((f[0] + f[3] + f[6]).abs() < 1e-15);
        let (q, err) = reconcile_charges_exact(&[-0.834, 0.417, 0.4171], 0.0, 1_000_000_000_000).unwrap();
        assert_eq!(err, 0);
        assert!(q.iter().sum::<f64>().abs() < 1e-15);
    }
}
