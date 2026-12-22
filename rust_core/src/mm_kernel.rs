//! Zero-alloc flat linked-cell ClassicalBioMM nonbonded energy + deterministic parallel forces.

use crate::cell_grid::{mic_disp, CellGrid};
use crate::math_guards::{erfc_exact, validate_finite_f64};

const KE_EV_ANG: f64 = 14.39964547842567;
const TWO_OVER_SQRT_PI: f64 = 1.1283791670955126;
const PAR_EDGE_THRESHOLD: usize = 4096;
const FP_FORCE_SCALE: f64 = 1.0e9;

#[inline(always)]
fn eval_pair(
    i: usize, ju: usize, d: [f64; 3], d2: f64, inv_rc: f64,
    q: &[f64], sp: &[u32], all_w3: bool, w_mask: &[u8], bio_sig: &[f64], bio_eps: &[f64],
) -> (f64, [f64; 3]) {
    let r = (d2 + 1e-18).sqrt(); let inv_r = 1.0 / r;
    let t = (r * inv_rc).min(1.0); let t2 = t * t; let om = 1.0 - t;
    let fc = 1.0 - t2 * t * (10.0 - 15.0 * t + 6.0 * t2);
    let dfc = -30.0 * t2 * om * om * inv_rc;
    let ar = 0.95 * r;
    let (erf_ar, exp_ar) = (1.0 - erfc_exact(ar), (-ar * ar).exp());
    let cq = KE_EV_ANG * q[i] * q[ju];
    let mut u = cq * erf_ar * inv_r;
    let mut du = cq * ((0.95 * TWO_OVER_SQRT_PI) * exp_ar - erf_ar * inv_r) * inv_r;
    if all_w3 || (w_mask[i] != 0 && w_mask[ju] != 0) {
        if sp[i] == 8 && sp[ju] == 8 {
            let rsc2 = d2 + 0.36; let sr2 = 9.9225 / rsc2; let sr6 = sr2 * sr2 * sr2;
            u += 0.0264 * (sr6 * sr6 - sr6);
            du += -0.1584 * sr6 * (2.0 * sr6 - 1.0) * r / rsc2;
        }
    } else {
        let rsc2 = d2 + 0.36; let suv = 0.5 * (bio_sig[i] + bio_sig[ju]);
        let e4 = 4.0 * (bio_eps[i] * bio_eps[ju]).sqrt();
        let sr2 = (suv * suv) / rsc2; let sr6 = sr2 * sr2 * sr2;
        u += e4 * (sr6 * sr6 - sr6);
        du += -6.0 * e4 * sr6 * (2.0 * sr6 - 1.0) * r / rsc2;
    }
    let f_sc = (dfc * u + fc * du) * inv_r;
    (fc * u, [f_sc * d[0], f_sc * d[1], f_sc * d[2]])
}

/// Compute exact ClassicalBioMM nonbonded (LJ + erf(0.95*r)/r Coulomb) energy & forces.
#[allow(clippy::too_many_arguments)]
pub fn classical_mm_nonbonded(
    pos: &[f64], cell_flat: Option<&[f64]>, pbc: [bool; 3], r_cut: f64,
    q: &[f64], sp: &[u32], mol_ids: &[u32], all_w3: bool,
    w_mask: &[u8], bio_sig: &[f64], bio_eps: &[f64],
) -> Result<(f64, Vec<f64>), &'static str> {
    if pos.len() % 3 != 0 { return Err("positions length must be a multiple of 3"); }
    if !r_cut.is_finite() || r_cut < 0.0 { return Err("r_cut must be finite and >= 0"); }
    validate_finite_f64(pos, "positions").map_err(|_| "non-finite position detected")?;
    let n = pos.len() / 3;
    if q.len() != n || sp.len() != n || mol_ids.len() != n { return Err("q/sp/mol_ids length mismatch"); }
    validate_finite_f64(q, "charges").map_err(|_| "non-finite charge detected")?;
    if !all_w3 {
        if w_mask.len() != n || bio_sig.len() != n || bio_eps.len() != n { return Err("bio LJ slice length mismatch"); }
        validate_finite_f64(bio_sig, "bio_sig").map_err(|_| "non-finite bio LJ param")?;
        validate_finite_f64(bio_eps, "bio_eps").map_err(|_| "non-finite bio LJ param")?;
    }
    if n == 0 { return Ok((0.0, Vec::new())); }
    let (rc2, inv_rc) = (r_cut * r_cut, 1.0 / r_cut.max(1e-6));
    let g = CellGrid::build(pos, cell_flat, pbc, r_cut, 0.5)?;
    let (nx_d, ny, nz) = (g.dims[0], g.dims[1], g.dims[2]);
    let mut edges: Vec<(u32, u32, [f64; 3], f64)> = Vec::with_capacity(n * 16);
    for i in 0..n {
        let ([bx, by, bz], ri, mi) = (g.bins[i], [pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]], mol_ids[i]);
        for &(dx, dy, dz, need_gt) in &g.rels {
            let nx_i = bx as isize + dx;
            let nx = if g.wrap[0] { nx_i.rem_euclid(nx_d as isize) as usize } else if nx_i >= 0 && (nx_i as usize) < nx_d { nx_i as usize } else { continue };
            let ny_i = by as isize + dy;
            let n_y = if g.wrap[1] { ny_i.rem_euclid(ny as isize) as usize } else if ny_i >= 0 && (ny_i as usize) < ny { ny_i as usize } else { continue };
            let nz_i = bz as isize + dz;
            let n_z = if g.wrap[2] { nz_i.rem_euclid(nz as isize) as usize } else if nz_i >= 0 && (nz_i as usize) < nz { nz_i as usize } else { continue };
            let mut j = g.head[(nx * ny + n_y) * nz + n_z];
            while j >= 0 {
                let ju = j as usize;
                if (!need_gt || ju > i) && mol_ids[ju] != mi {
                    let rj = [pos[3 * ju], pos[3 * ju + 1], pos[3 * ju + 2]];
                    let d = if g.use_pbc { mic_disp(ri, rj, &g.c, &g.ic, pbc, g.ortho) } else { [rj[0] - ri[0], rj[1] - ri[1], rj[2] - ri[2]] };
                    let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if d2 <= rc2 { edges.push((i as u32, ju as u32, d, d2)); }
                }
                j = g.next[ju];
            }
        }
    }
    if edges.len() < PAR_EDGE_THRESHOLD {
        let (mut forces, mut e_tot) = (vec![0.0f64; n * 3], 0.0f64);
        for &(iu, ju, d, d2) in &edges {
            let (i, j) = (iu as usize, ju as usize);
            let (e_p, gf) = eval_pair(i, j, d, d2, inv_rc, q, sp, all_w3, w_mask, bio_sig, bio_eps);
            e_tot += e_p;
            forces[3 * i] += gf[0]; forces[3 * i + 1] += gf[1]; forces[3 * i + 2] += gf[2];
            forces[3 * j] -= gf[0]; forces[3 * j + 1] -= gf[1]; forces[3 * j + 2] -= gf[2];
        }
        return Ok((e_tot, forces));
    }
    let n_threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1).min(8);
    let chunk_sz = edges.len().div_ceil(n_threads);
    let partials: Vec<(f64, Vec<[i128; 3]>)> = std::thread::scope(|s| {
        let handles: Vec<_> = edges.chunks(chunk_sz).map(|chunk| {
            s.spawn(move || {
                let (mut f_loc, mut e_loc) = (vec![[0i128; 3]; n], 0.0f64);
                for &(iu, ju, d, d2) in chunk {
                    let (i, j) = (iu as usize, ju as usize);
                    let (e_p, gf) = eval_pair(i, j, d, d2, inv_rc, q, sp, all_w3, w_mask, bio_sig, bio_eps);
                    e_loc += e_p;
                    for c in 0..3 {
                        let qf = (gf[c] * FP_FORCE_SCALE).round() as i128;
                        f_loc[i][c] += qf; f_loc[j][c] -= qf;
                    }
                }
                (e_loc, f_loc)
            })
        }).collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (mut e_tot, mut f_acc) = (0.0f64, vec![[0i128; 3]; n]);
    for (e_loc, f_loc) in partials {
        e_tot += e_loc;
        for k in 0..n { for c in 0..3 { f_acc[k][c] += f_loc[k][c]; } }
    }
    let inv_sc = 1.0 / FP_FORCE_SCALE;
    let mut forces = vec![0.0f64; n * 3];
    for k in 0..n { for c in 0..3 { forces[3 * k + c] = (f_acc[k][c] as f64) * inv_sc; } }
    Ok((e_tot, forces))
}
