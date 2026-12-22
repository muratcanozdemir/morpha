//! `FastGrayReconstruction`: Vincent's hybrid reconstruction of one channel.
//!
//! Follows the Python step for step, so that even ties such as -0.0 and 0.0
//! come out with the same bits.

use std::collections::VecDeque;

/// Neighbour offsets, the causal ones of a raster scan and the rest.
const BEFORE: [(isize, isize); 4] = [(-1, 0), (0, -1), (-1, -1), (1, -1)];
const AFTER: [(isize, isize); 4] = [(1, 0), (0, 1), (1, 1), (-1, 1)];
/// The order in which a queued pixel visits its neighbours.
const AROUND: [(isize, isize); 8] = [
    (-1, 0),
    (0, -1),
    (1, 0),
    (0, 1),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
];

struct Grid {
    xdim: usize,
    ydim: usize,
}

impl Grid {
    fn neighbour(&self, p: usize, (dx, dy): (isize, isize)) -> Option<usize> {
        let x = (p % self.xdim).checked_add_signed(dx)?;
        let y = (p / self.xdim).checked_add_signed(dy)?;
        (x < self.xdim && y < self.ydim).then(|| x + self.xdim * y)
    }
}

/// `marker` and `mask` hold `xdim * ydim` values without NaN, index
/// `x + xdim * y`. `inverse` selects reconstruction by erosion.
pub fn reconstruct(
    marker: &[f64],
    mask: &[f64],
    xdim: usize,
    ydim: usize,
    connectivity: u8,
    inverse: bool,
) -> Vec<f64> {
    let grid = Grid { xdim, ydim };
    // The 4-neighbours come first in each table.
    let half = if connectivity == 4 { 2 } else { 4 };
    // Whether `a` lies further than `b` the way values propagate.
    let beyond = |a: f64, b: f64| if inverse { a < b } else { a > b };
    // As Python's max and min (or min and max): the first argument on a tie.
    let spread = |a: f64, b: f64| if beyond(b, a) { b } else { a };
    let limit = |a: f64, m: f64| if beyond(a, m) { m } else { a };

    let mut out = marker.to_vec();
    let scan = |out: &mut [f64], p: usize, offsets: &[(isize, isize)]| {
        let mut value = out[p];
        for &offset in offsets {
            if let Some(q) = grid.neighbour(p, offset) {
                value = spread(value, out[q]);
            }
        }
        out[p] = limit(value, mask[p]);
    };

    for p in 0..out.len() {
        scan(&mut out, p, &BEFORE[..half]);
    }
    let mut fifo = VecDeque::new();
    for p in (0..out.len()).rev() {
        scan(&mut out, p, &AFTER[..half]);
        let value = out[p];
        let pending = AFTER[..half].iter().any(|&offset| {
            grid.neighbour(p, offset)
                .is_some_and(|q| beyond(value, out[q]) && beyond(mask[q], out[q]))
        });
        if pending {
            fifo.push_back(p);
        }
    }

    while let Some(p) = fifo.pop_front() {
        let value = out[p];
        for &offset in &AROUND[..2 * half] {
            let Some(q) = grid.neighbour(p, offset) else {
                continue;
            };
            if beyond(value, out[q]) && mask[q] != out[q] {
                out[q] = limit(value, mask[q]);
                fifo.push_back(q);
            }
        }
    }
    out
}
