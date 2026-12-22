//! Shared O(N) flat 3D linked-cell grid builder for PBC & open-boundary spatial kernels.

pub(crate) struct CellGrid {
    pub dims: [usize; 3],
    pub wrap: [bool; 3],
    pub use_pbc: bool,
    pub ortho: bool,
    pub c: [[f64; 3]; 3],
    pub ic: [[f64; 3]; 3],
    pub bins: Vec<[usize; 3]>,
    pub head: Vec<i32>,
    pub next: Vec<i32>,
    pub rels: Vec<(isize, isize, isize, bool)>,
}

pub(crate) fn invert_3x3(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let (c00, c01, c02) = (
        m[1][1] * m[2][2] - m[1][2] * m[2][1],
        -(m[1][0] * m[2][2] - m[1][2] * m[2][0]),
        m[1][0] * m[2][1] - m[1][1] * m[2][0],
    );
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !det.is_finite() || det.abs() < 1e-12 { return None; }
    let id = 1.0 / det;
    let (c10, c11, c12) = (-(m[0][1] * m[2][2] - m[0][2] * m[2][1]), m[0][0] * m[2][2] - m[0][2] * m[2][0], -(m[0][0] * m[2][1] - m[0][1] * m[2][0]));
    let (c20, c21, c22) = (m[0][1] * m[1][2] - m[0][2] * m[1][1], -(m[0][0] * m[1][2] - m[0][2] * m[1][0]), m[0][0] * m[1][1] - m[0][1] * m[1][0]);
    Some([[c00 * id, c10 * id, c20 * id], [c01 * id, c11 * id, c21 * id], [c02 * id, c12 * id, c22 * id]])
}

#[inline(always)]
pub(crate) fn matvec_row(v: [f64; 3], m: &[[f64; 3]; 3]) -> [f64; 3] {
    [
        v[0] * m[0][0] + v[1] * m[1][0] + v[2] * m[2][0],
        v[0] * m[0][1] + v[1] * m[1][1] + v[2] * m[2][1],
        v[0] * m[0][2] + v[1] * m[1][2] + v[2] * m[2][2],
    ]
}

#[inline(always)]
pub(crate) fn mic_disp(ri: [f64; 3], rj: [f64; 3], c: &[[f64; 3]; 3], ic: &[[f64; 3]; 3], pbc: [bool; 3], ortho: bool) -> [f64; 3] {
    let d = [rj[0] - ri[0], rj[1] - ri[1], rj[2] - ri[2]];
    if ortho {
        return [
            if pbc[0] { d[0] - (d[0] * ic[0][0]).round() * c[0][0] } else { d[0] },
            if pbc[1] { d[1] - (d[1] * ic[1][1]).round() * c[1][1] } else { d[1] },
            if pbc[2] { d[2] - (d[2] * ic[2][2]).round() * c[2][2] } else { d[2] },
        ];
    }
    let f = matvec_row(d, ic);
    let sh = [if pbc[0] { f[0].round() } else { 0.0 }, if pbc[1] { f[1].round() } else { 0.0 }, if pbc[2] { f[2].round() } else { 0.0 }];
    let corr = matvec_row(sh, c);
    [d[0] - corr[0], d[1] - corr[1], d[2] - corr[2]]
}

fn axis_offsets(sten: isize, dim: usize, wrap: bool) -> Vec<isize> {
    if wrap && (2 * sten + 1) as usize >= dim { (0..dim as isize).collect() } else { (-sten..=sten).collect() }
}

impl CellGrid {
    pub(crate) fn build(
        pos: &[f64], cell_flat: Option<&[f64]>, pbc: [bool; 3], r_cut: f64, sub_scale: f64,
    ) -> Result<Self, &'static str> {
        let n = pos.len() / 3;
        let sub_h = (r_cut * sub_scale).max(1e-6);
        let use_pbc = cell_flat.is_some() && (pbc[0] || pbc[1] || pbc[2]);
        let (c, ic, ortho) = if let Some(cf) = cell_flat.filter(|_| use_pbc) {
            if cf.len() != 9 || cf.iter().any(|x| !x.is_finite()) { return Err("cell must have 9 finite entries"); }
            let cm = [[cf[0], cf[1], cf[2]], [cf[3], cf[4], cf[5]], [cf[6], cf[7], cf[8]]];
            let icm = invert_3x3(&cm).ok_or("singular lattice cell matrix")?;
            let o = cm[0][1].abs() + cm[0][2].abs() + cm[1][0].abs() + cm[1][2].abs() + cm[2][0].abs() + cm[2][1].abs() < 1e-12;
            (cm, icm, o)
        } else { ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], true) };

        let (mut dims, mut sten, mut wrap) = ([1usize; 3], [1isize; 3], if use_pbc { pbc } else { [false; 3] });
        let mut bins = vec![[0usize; 3]; n];
        if use_pbc {
            let (mut inv_l, mut raw_f) = ([1.0f64; 3], Vec::with_capacity(n));
            let (mut f_min, mut f_max) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
            for i in 0..n {
                let f = if ortho { [pos[3 * i] * ic[0][0], pos[3 * i + 1] * ic[1][1], pos[3 * i + 2] * ic[2][2]] }
                    else { matvec_row([pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]], &ic) };
                for m in 0..3 { if !pbc[m] { if f[m] < f_min[m] { f_min[m] = f[m]; } if f[m] > f_max[m] { f_max[m] = f[m]; } } }
                raw_f.push(f);
            }
            for m in 0..3 {
                inv_l[m] = (ic[0][m] * ic[0][m] + ic[1][m] * ic[1][m] + ic[2][m] * ic[2][m]).sqrt();
                if pbc[m] {
                    let cells = (1.0 / (sub_h * inv_l[m])).floor().clamp(1.0, 64.0) as usize;
                    dims[m] = cells; sten[m] = ((r_cut * inv_l[m] * cells as f64).ceil() as isize).min((cells / 2) as isize);
                } else {
                    let d = ((f_max[m] - f_min[m]) / (inv_l[m] * sub_h)).floor().max(0.0) as usize + 1;
                    if d > 64 { dims[m] = 64; wrap[m] = true; } else { dims[m] = d; }
                    sten[m] = ((r_cut / sub_h).ceil() as isize).min(dims[m] as isize);
                }
            }
            for (i, f) in raw_f.iter().enumerate() {
                for m in 0..3 { bins[i][m] = if pbc[m] { ((f[m].rem_euclid(1.0) * dims[m] as f64).floor() as usize).min(dims[m] - 1) } else { (((f[m] - f_min[m]) / (inv_l[m] * sub_h)).floor() as isize).rem_euclid(dims[m] as isize) as usize }; }
            }
        } else {
            let (mut mn, mut mx, inv_h) = ([pos[0], pos[1], pos[2]], [pos[0], pos[1], pos[2]], 1.0 / sub_h);
            for i in 1..n { for m in 0..3 { let v = pos[3 * i + m]; if v < mn[m] { mn[m] = v; } if v > mx[m] { mx[m] = v; } } }
            let st_o = (r_cut / sub_h).ceil() as isize;
            for m in 0..3 {
                let d = ((mx[m] - mn[m]) * inv_h).floor() as usize + 1;
                if d > 64 { dims[m] = 64; wrap[m] = true; } else { dims[m] = d; }
                sten[m] = st_o.min(dims[m] as isize);
            }
            for i in 0..n { for m in 0..3 { bins[i][m] = (((pos[3 * i + m] - mn[m]) * inv_h).floor() as isize).rem_euclid(dims[m] as isize) as usize; } }
        }
        let (ny, nz) = (dims[1], dims[2]);
        let (mut head, mut next) = (vec![-1i32; dims[0] * ny * nz], vec![-1i32; n]);
        for i in 0..n { let b = bins[i]; let cid = (b[0] * ny + b[1]) * nz + b[2]; next[i] = head[cid]; head[cid] = i as i32; }
        let (ox, oy, oz) = (axis_offsets(sten[0], dims[0], wrap[0]), axis_offsets(sten[1], ny, wrap[1]), axis_offsets(sten[2], nz, wrap[2]));
        let half_ok = (0..3).all(|m| !wrap[m] || ((2 * sten[m] + 1) as usize) < dims[m]);
        let mut rels: Vec<(isize, isize, isize, bool)> = Vec::with_capacity(ox.len() * oy.len() * oz.len());
        for &dx in &ox { for &dy in &oy { for &dz in &oz {
            let sc = dx == 0 && dy == 0 && dz == 0;
            if half_ok && !sc && (dx < 0 || (dx == 0 && (dy < 0 || (dy == 0 && dz < 0)))) { continue; }
            rels.push((dx, dy, dz, sc || !half_ok));
        }}}
        Ok(Self { dims, wrap, use_pbc, ortho, c, ic, bins, head, next, rels })
    }
}
