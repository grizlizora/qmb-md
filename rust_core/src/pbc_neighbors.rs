//! O(N) flat 3D linked-cell triclinic PBC & open-boundary CSR neighbor list (zero HashMap).

use crate::cell_grid::{mic_disp, CellGrid};

pub struct CsrNeighbors {
    pub indptr: Vec<u32>,
    pub indices: Vec<u32>,
    pub disp: Vec<f64>,
    pub distances: Vec<f64>,
}

/// Build validated O(N) deterministic CSR neighbor list via flat 3D linked-cell arrays.
pub fn build_pbc_neighbors(
    pos: &[f64], cell_flat: Option<&[f64]>, pbc: [bool; 3], r_cut: f64,
) -> Result<CsrNeighbors, &'static str> {
    if pos.len() % 3 != 0 { return Err("positions length must be a multiple of 3"); }
    if !r_cut.is_finite() || r_cut < 0.0 { return Err("r_cut must be finite and >= 0"); }
    if pos.iter().any(|x| !x.is_finite()) { return Err("non-finite position detected"); }
    let (n, rc2) = (pos.len() / 3, r_cut * r_cut);
    if n == 0 { return Ok(CsrNeighbors { indptr: vec![0], indices: Vec::new(), disp: Vec::new(), distances: Vec::new() }); }
    let g = CellGrid::build(pos, cell_flat, pbc, r_cut, 1.0)?;
    let (nx_d, ny, nz) = (g.dims[0], g.dims[1], g.dims[2]);
    let mut deg = vec![0u32; n];
    let mut pairs: Vec<(u32, u32, [f64; 3], f64)> = Vec::with_capacity(n * 24);
    for i in 0..n {
        let ([bx, by, bz], ri) = (g.bins[i], [pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]]);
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
                if !need_gt || ju > i {
                    let rj = [pos[3 * ju], pos[3 * ju + 1], pos[3 * ju + 2]];
                    let d = if g.use_pbc { mic_disp(ri, rj, &g.c, &g.ic, pbc, g.ortho) } else { [rj[0] - ri[0], rj[1] - ri[1], rj[2] - ri[2]] };
                    let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if d2 <= rc2 {
                        deg[i] += 1; deg[ju] += 1;
                        pairs.push((i as u32, ju as u32, d, d2.sqrt()));
                    }
                }
                j = g.next[ju];
            }
        }
    }
    let (mut indptr, mut acc) = (Vec::with_capacity(n + 1), 0u32);
    indptr.push(0);
    for &d in &deg { acc += d; indptr.push(acc); }
    let m = acc as usize;
    let (mut cur, mut indices, mut disp, mut distances) = (indptr[..n].to_vec(), vec![0u32; m], vec![0.0f64; m * 3], vec![0.0f64; m]);
    for &(i, j, d, dist) in &pairs {
        let pi = cur[i as usize] as usize; cur[i as usize] += 1;
        indices[pi] = j; distances[pi] = dist;
        disp[3 * pi] = d[0]; disp[3 * pi + 1] = d[1]; disp[3 * pi + 2] = d[2];
        let pj = cur[j as usize] as usize; cur[j as usize] += 1;
        indices[pj] = i; distances[pj] = dist;
        disp[3 * pj] = -d[0]; disp[3 * pj + 1] = -d[1]; disp[3 * pj + 2] = -d[2];
    }
    let mut row: Vec<(u32, [f64; 3], f64)> = Vec::new();
    for i in 0..n {
        let (s, e) = (indptr[i] as usize, indptr[i + 1] as usize);
        if e - s <= 1 || indices[s..e].windows(2).all(|w| w[0] < w[1]) { continue; }
        row.clear();
        for k in s..e { row.push((indices[k], [disp[3 * k], disp[3 * k + 1], disp[3 * k + 2]], distances[k])); }
        row.sort_unstable_by_key(|x| x.0);
        for (o, (j, d, dist)) in row.iter().enumerate() {
            let k = s + o; indices[k] = *j; distances[k] = *dist;
            disp[3 * k] = d[0]; disp[3 * k + 1] = d[1]; disp[3 * k + 2] = d[2];
        }
    }
    Ok(CsrNeighbors { indptr, indices, disp, distances })
}
