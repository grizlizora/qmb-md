//! PyO3 entry point exposing QMB-MD deterministic Rust hot-loop kernels.

pub mod cell_grid; pub mod cow_arena; pub mod exact_accum;
pub mod math_guards; pub mod mm_kernel;
pub mod pbc_neighbors; pub mod pcg_qeq; pub mod pol_pcg;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes};

fn u32_bytes<'py>(py: Python<'py>, v: &[u32]) -> Bound<'py, PyBytes> { PyBytes::new(py, unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }) }
fn f64_bytes<'py>(py: Python<'py>, v: &[f64]) -> Bound<'py, PyBytes> { PyBytes::new(py, unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8) }) }

#[pyfunction]
fn py_build_pbc_neighbors<'py>(py: Python<'py>, pos: &[u8], cell: Option<&[u8]>, pbc: (bool, bool, bool), r_cut: f64) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let pos_v = bytes_to_f64(pos)?;
    let cell_v = match cell { Some(c) => Some(bytes_to_f64(c)?), None => None };
    let out = pbc_neighbors::build_pbc_neighbors(&pos_v, cell_v.as_deref(), [pbc.0, pbc.1, pbc.2], r_cut).map_err(PyValueError::new_err)?;
    Ok((u32_bytes(py, &out.indptr), u32_bytes(py, &out.indices), f64_bytes(py, &out.disp), f64_bytes(py, &out.distances)))
}

#[pyfunction]
fn py_half_even_div(num: i128, den: i128) -> PyResult<i128> { exact_accum::half_even_div(num, den).map_err(PyValueError::new_err) }
#[pyfunction]
fn py_accumulate_pair_forces(n_atoms: usize, pairs_u: Vec<u32>, pairs_v: Vec<u32>, pair_forces: Vec<f64>, scale: i128) -> PyResult<(Vec<f64>, (i128, i128, i128))> {
    let (f, net) = exact_accum::accumulate_pair_forces_exact(n_atoms, &pairs_u, &pairs_v, &pair_forces, scale).map_err(PyValueError::new_err)?;
    Ok((f, (net[0], net[1], net[2])))
}
#[pyfunction]
fn py_reconcile_charges(charges: Vec<f64>, q_tot: f64, scale: i128) -> PyResult<(Vec<f64>, i128)> { exact_accum::reconcile_charges_exact(&charges, q_tot, scale).map_err(PyValueError::new_err) }
#[pyfunction]
fn py_pcg_sym_laplacian(n: usize, edges_u: Vec<u32>, edges_v: Vec<u32>, weights: Vec<f64>, rhs: Vec<f64>, max_iters: usize, tol: f64) -> PyResult<(Vec<f64>, usize)> {
    pcg_qeq::pcg_sym_laplacian(n, &edges_u, &edges_v, &weights, &rhs, max_iters, tol).map_err(PyValueError::new_err)
}
#[pyfunction]
fn py_pcg_dense_spd(a_flat: Vec<f64>, rhs: Vec<f64>, max_iters: usize, tol: f64) -> PyResult<(Vec<f64>, usize)> { pcg_qeq::pcg_dense_spd(&a_flat, &rhs, max_iters, tol).map_err(PyValueError::new_err) }
#[pyfunction]
fn py_pcg_qeq_solve(a_flat: Vec<f64>, chi: Vec<f64>, q_tot: f64, max_iters: usize, tol: f64) -> PyResult<(Vec<f64>, usize)> { pcg_qeq::pcg_qeq_solve(&a_flat, &chi, q_tot, max_iters, tol).map_err(PyValueError::new_err) }

fn bytes_to_f64(b: &[u8]) -> PyResult<Vec<f64>> {
    if b.len() % 8 != 0 { return Err(PyValueError::new_err("f64 byte buffer len % 8 != 0")); }
    Ok(b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect())
}
fn bytes_to_u32(b: &[u8]) -> PyResult<Vec<u32>> {
    if b.len() % 4 != 0 { return Err(PyValueError::new_err("u32 byte buffer len % 4 != 0")); }
    Ok(b.chunks_exact(4).map(|c| u32::from_ne_bytes(c.try_into().unwrap())).collect())
}

#[pyfunction]
#[pyo3(signature = (n, bu, bv, bw, eta, inv_a, sw, se, de, je, ce, ct, dp, ons_r, ons_k, kappa_sqe, ke, j_self, rhs, max_iters, tol, pme_cb=None, pme_q=None, pme_out=None, x0=None))]
#[allow(clippy::too_many_arguments)]
fn py_pcg_pol_matrix_free<'py>(
    py: Python<'py>, n: usize, bu: &[u8], bv: &[u8], bw: &[u8], eta: &[u8], inv_a: &[u8], sw: &[u8],
    se: &[u8], de: &[u8], je: &[u8], ce: &[u8], ct: &[u8], dp: &[u8], ons_r: &[u8], ons_k: f64,
    kappa_sqe: f64, ke: f64, j_self: f64, rhs: &[u8], max_iters: usize, tol: f64,
    pme_cb: Option<&Bound<'py, PyAny>>, pme_q: Option<&Bound<'py, PyByteArray>>, pme_out: Option<&Bound<'py, PyByteArray>>,
    x0: Option<&[u8]>,
) -> PyResult<(Bound<'py, PyBytes>, usize)> {
    let (bond_u, bond_v, src_e, dst_e) = (bytes_to_u32(bu)?, bytes_to_u32(bv)?, bytes_to_u32(se)?, bytes_to_u32(de)?);
    let (bond_w, eta_v, inv_av, sw_v) = (bytes_to_f64(bw)?, bytes_to_f64(eta)?, bytes_to_f64(inv_a)?, bytes_to_f64(sw)?);
    let (j_e, c_e, c_t, disp) = (bytes_to_f64(je)?, bytes_to_f64(ce)?, bytes_to_f64(ct)?, bytes_to_f64(dp)?);
    let (ons_rv, rhs_v) = (bytes_to_f64(ons_r)?, bytes_to_f64(rhs)?);
    let x0_v = match x0 { Some(b) => Some(bytes_to_f64(b)?), None => None };
    let data = pol_pcg::PolMatvecData {
        n, n_e: bond_u.len(), bond_u: &bond_u, bond_v: &bond_v, bond_w: &bond_w, eta: &eta_v,
        inv_alpha: &inv_av, s_w: &sw_v, src_e: &src_e, dst_e: &dst_e, j_edge: &j_e, c_e: &c_e,
        c_t: &c_t, disp: &disp, ons_r: &ons_rv, ons_k, kappa_sqe, ke, j_self,
    };
    if pme_q.is_some() != pme_out.is_some() { return Err(PyValueError::new_err("pme_q and pme_out mismatch")); }
    let mut raw: Vec<u8> = if pme_cb.is_some() && (pme_q.is_none() || pme_out.is_none()) { vec![0u8; n * 8] } else { Vec::new() };
    let (sol, iters) = pol_pcg::pcg_pol_matrix_free_with_pme(&data, &rhs_v, x0_v.as_deref(), max_iters, tol, |qp, jq| {
        if let Some(cb) = pme_cb {
            if let (Some(qb), Some(ob)) = (pme_q, pme_out) {
                if qb.len() != n * 8 || ob.len() != n * 8 { return Err("pme bytearray length mismatch"); }
                unsafe {
                    let dst = qb.as_bytes_mut();
                    for (i, &v) in qp.iter().enumerate() { dst[8 * i..8 * (i + 1)].copy_from_slice(&v.to_ne_bytes()); }
                }
                cb.call0().map_err(|_| "pme callback failed")?;
                let src = unsafe { ob.as_bytes() };
                for (i, ch) in src.chunks_exact(8).enumerate() { jq[i] += f64::from_ne_bytes(ch.try_into().unwrap()); }
            } else {
                for (i, &v) in qp.iter().enumerate() { raw[8 * i..8 * (i + 1)].copy_from_slice(&v.to_ne_bytes()); }
                let res = cb.call1((PyBytes::new(py, &raw),)).map_err(|_| "pme cb err")?;
                let out: &[u8] = res.extract().map_err(|_| "pme callback must return bytes")?;
                if out.len() != n * 8 { return Err("pme callback bytes length mismatch"); }
                for (i, ch) in out.chunks_exact(8).enumerate() { jq[i] += f64::from_ne_bytes(ch.try_into().unwrap()); }
            }
        }
        Ok(())
    }).map_err(PyValueError::new_err)?;
    Ok((f64_bytes(py, &sol), iters))
}

#[pyclass]
struct PyCoWPhaseArena { inner: cow_arena::CoWPhaseArena }
#[pymethods]
impl PyCoWPhaseArena {
    #[new] fn new(n_atoms: usize) -> Self { Self { inner: cow_arena::CoWPhaseArena::new(n_atoms) } }
    fn stage_point_b(&mut self, pos: Vec<f64>, vel: Vec<f64>) -> PyResult<()> { self.inner.stage_point_b(&pos, &vel).map_err(PyValueError::new_err) }
    fn commit_point_b(&mut self, step: u64, energy: f64) -> PyResult<u64> { self.inner.commit_point_b(step, energy).map_err(PyValueError::new_err) }
    fn rollback_to_point_a(&mut self) -> PyResult<(Vec<f64>, Vec<f64>, u64, f64)> { self.inner.rollback_to_point_a().map_err(PyValueError::new_err) }
    fn checksum_a(&self) -> u64 { self.inner.checksum_a() }
    fn rollbacks(&self) -> u64 { self.inner.rollbacks() }
}
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn py_classical_mm_nonbonded<'py>(
    py: Python<'py>, pos: &[u8], cell: Option<&[u8]>, pbc: (bool, bool, bool), r_cut: f64,
    q: &[u8], sp: &[u8], mol_ids: &[u8], all_w3: bool, w_mask: &[u8], bio_sig: &[u8], bio_eps: &[u8],
) -> PyResult<(f64, Bound<'py, PyBytes>)> {
    let (pos_v, q_v, sp_v, mol_v, sig_v, eps_v) = (bytes_to_f64(pos)?, bytes_to_f64(q)?, bytes_to_u32(sp)?, bytes_to_u32(mol_ids)?, bytes_to_f64(bio_sig)?, bytes_to_f64(bio_eps)?);
    let cell_v = match cell { Some(c) => Some(bytes_to_f64(c)?), None => None };
    let (e, f) = mm_kernel::classical_mm_nonbonded(&pos_v, cell_v.as_deref(), [pbc.0, pbc.1, pbc.2], r_cut, &q_v, &sp_v, &mol_v, all_w3, w_mask, &sig_v, &eps_v).map_err(PyValueError::new_err)?;
    Ok((e, f64_bytes(py, &f)))
}
#[pyfunction]
fn rust_erfc_exact(x: f64) -> f64 { math_guards::erfc_exact(x) }
#[pyfunction]
fn rust_sdd_lower_eigenbound(diag: Vec<f64>, off_abs_sum: Vec<f64>, weights: Vec<f64>) -> f64 { math_guards::sdd_lower_eigenbound(&diag, &off_abs_sum, &weights) }
#[pyfunction]
fn rust_ep3_collapse_ratio(v0: [f64; 3], v1: [f64; 3], v2: [f64; 3]) -> f64 { math_guards::ep3_gram_collapse_ratio(v0, v1, v2) }
#[pymodule]
fn _rust_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_build_pbc_neighbors, m)?)?; m.add_function(wrap_pyfunction!(py_classical_mm_nonbonded, m)?)?;
    m.add_function(wrap_pyfunction!(py_half_even_div, m)?)?; m.add_function(wrap_pyfunction!(py_accumulate_pair_forces, m)?)?;
    m.add_function(wrap_pyfunction!(py_reconcile_charges, m)?)?; m.add_function(wrap_pyfunction!(py_pcg_sym_laplacian, m)?)?;
    m.add_function(wrap_pyfunction!(py_pcg_dense_spd, m)?)?; m.add_function(wrap_pyfunction!(py_pcg_qeq_solve, m)?)?;
    m.add_function(wrap_pyfunction!(py_pcg_pol_matrix_free, m)?)?; m.add_class::<PyCoWPhaseArena>()?;
    m.add_function(wrap_pyfunction!(rust_erfc_exact, m)?)?; m.add_function(wrap_pyfunction!(rust_sdd_lower_eigenbound, m)?)?; m.add_function(wrap_pyfunction!(rust_ep3_collapse_ratio, m)?)?;
    Ok(())
}
