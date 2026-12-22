//! Zero-alloc double-buffered CoW phase-space arena with staged-state guard.

pub struct CoWPhaseArena {
    point_a_pos: Vec<f64>,
    point_a_vel: Vec<f64>,
    point_b_pos: Vec<f64>,
    point_b_vel: Vec<f64>,
    step_a: u64,
    energy_a: f64,
    rollbacks: u64,
    staged: bool,
    has_committed: bool,
}

fn fnv1a_f64_slice(data: &[f64]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in data {
        for b in x.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

impl CoWPhaseArena {
    pub fn new(n_atoms: usize) -> Self {
        let len = n_atoms * 3;
        Self {
            point_a_pos: vec![0.0; len],
            point_a_vel: vec![0.0; len],
            point_b_pos: vec![0.0; len],
            point_b_vel: vec![0.0; len],
            step_a: 0,
            energy_a: 0.0,
            rollbacks: 0,
            staged: false,
            has_committed: false,
        }
    }

    pub fn stage_point_b(&mut self, pos: &[f64], vel: &[f64]) -> Result<(), &'static str> {
        if pos.len() != self.point_b_pos.len() || vel.len() != self.point_b_vel.len() {
            return Err("phase-space slice length mismatch");
        }
        if pos.iter().any(|x| !x.is_finite()) || vel.iter().any(|x| !x.is_finite()) {
            return Err("non-finite phase-space value rejected");
        }
        self.point_b_pos.copy_from_slice(pos);
        self.point_b_vel.copy_from_slice(vel);
        self.staged = true;
        Ok(())
    }

    pub fn commit_point_b(&mut self, step: u64, energy: f64) -> Result<u64, &'static str> {
        if !self.staged {
            return Err("cannot commit without a fresh stage_point_b call");
        }
        if !energy.is_finite() {
            return Err("non-finite energy rejected");
        }
        std::mem::swap(&mut self.point_a_pos, &mut self.point_b_pos);
        std::mem::swap(&mut self.point_a_vel, &mut self.point_b_vel);
        self.step_a = step;
        self.energy_a = energy;
        self.staged = false;
        self.has_committed = true;
        Ok(self.checksum_a())
    }

    pub fn rollback_to_point_a(&mut self) -> Result<(Vec<f64>, Vec<f64>, u64, f64), &'static str> {
        if !self.has_committed {
            return Err("no Point-A snapshot committed");
        }
        self.rollbacks += 1;
        self.staged = false;
        self.point_b_pos.copy_from_slice(&self.point_a_pos);
        self.point_b_vel.copy_from_slice(&self.point_a_vel);
        Ok((self.point_a_pos.clone(), self.point_a_vel.clone(), self.step_a, self.energy_a))
    }

    pub fn checksum_a(&self) -> u64 {
        fnv1a_f64_slice(&self.point_a_pos) ^ fnv1a_f64_slice(&self.point_a_vel).rotate_left(17)
    }

    pub fn rollbacks(&self) -> u64 {
        self.rollbacks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staged_guard_and_deterministic_rollback() {
        let mut arena = CoWPhaseArena::new(2);
        assert!(arena.commit_point_b(1, 0.0).is_err());
        assert!(arena.rollback_to_point_a().is_err());
        let p0 = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let v0 = [0.01, 0.0, 0.0, -0.01, 0.0, 0.0];
        arena.stage_point_b(&p0, &v0).unwrap();
        let h0 = arena.commit_point_b(10, -0.5).unwrap();
        assert!(arena.commit_point_b(11, -0.4).is_err()); // double commit blocked!
        assert!(arena.stage_point_b(&[f64::NAN, 0.0, 0.0, 1.0, 0.0, 0.0], &v0).is_err());
        let (pr, vr, step, e) = arena.rollback_to_point_a().unwrap();
        assert_eq!((pr, vr, step, e, arena.checksum_a(), arena.rollbacks()), (p0.to_vec(), v0.to_vec(), 10, -0.5, h0, 1));
    }
}
