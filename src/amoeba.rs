//! `ComputeSEs._computeAmoeba` for every pixel: Dijkstra's shortest paths
//! with a step cost of `1 + weight * |p - q|`, as far as `size`. The costs are
//! sums of doubles in the same order as in Python, so the masks are the same
//! bit for bit.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, TryReserveError};

const N: [(i64, i64); 8] = [
    (1, 0),
    (0, 1),
    (-1, 0),
    (0, -1),
    (1, 1),
    (-1, -1),
    (-1, 1),
    (1, -1),
];

/// The side length `FlatSE.square(s)` produces: at least 3, and odd.
pub fn se_side(s: i64) -> i64 {
    let mut side = s;
    if side < 3 {
        side = 3;
    }
    if side % 2 == 0 {
        side += 1;
    }
    side
}

/// `size` is at least 1 and `weight` finite and not negative.
pub fn masks(
    pix: &[i64],
    xdim: usize,
    ydim: usize,
    size: i64,
    weight: f64,
) -> Result<Vec<u8>, TryReserveError> {
    let n = xdim * ydim;
    let side = se_side(size * 2 + 1);
    let ss = (side * side) as usize;
    let (xd, yd) = (xdim as i64, ydim as i64);
    let limit = size as f64;

    // Too large a request is an error to report, not a reason to abort.
    let mut out = Vec::new();
    out.try_reserve_exact(n * ss)?;
    out.resize(n * ss, 0u8);
    let mut cost = vec![f64::INFINITY; n];
    let mut reached: Vec<usize> = Vec::new();
    // Costs are not negative, so their bits sort as their values do.
    let mut queue: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();

    for start in 0..n {
        let (rx, ry) = ((start % xdim) as i64, (start / xdim) as i64);
        let se = &mut out[start * ss..(start + 1) * ss];
        cost[start] = 0.0;
        reached.push(start);
        queue.push(Reverse((0, start)));

        while let Some(Reverse((bits, i))) = queue.pop() {
            let d = f64::from_bits(bits);
            if d > cost[i] {
                continue;
            }
            let (x, y) = ((i % xdim) as i64, (i / xdim) as i64);
            // Every step costs at least 1, so the offsets are within `size`.
            se[((size + x - rx) + side * (size + y - ry)) as usize] = 1;
            for (dx, dy) in N {
                let (nx, ny) = (x + dx, y + dy);
                if 0 <= nx && nx < xd && 0 <= ny && ny < yd {
                    let j = (nx + xd * ny) as usize;
                    let total = d + (1.0 + weight * pix[i].abs_diff(pix[j]) as f64);
                    if total <= limit && total < cost[j] {
                        if cost[j] == f64::INFINITY {
                            reached.push(j);
                        }
                        cost[j] = total;
                        queue.push(Reverse((total.to_bits(), j)));
                    }
                }
            }
        }

        for &i in &reached {
            cost[i] = f64::INFINITY;
        }
        reached.clear();
    }
    Ok(out)
}
