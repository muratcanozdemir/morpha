//! `Watershed`: Vincent-Soille immersion on one channel.
//!
//! The queue order decides the labels and lines, so this follows the Python
//! step for step.

use std::collections::VecDeque;

const WSHED: i32 = 0;
const INIT: i32 = -3;
const MASK: i32 = -2;
const INQUEUE: i32 = -1;

/// The in-image pixels of the 3x3 window around `p`, row by row, `p` included.
/// With `connectivity` 4 the diagonals are left out.
fn window(p: usize, xdim: usize, ydim: usize, connectivity: u8) -> impl Iterator<Item = usize> {
    let (x, y) = (p % xdim, p / xdim);
    (y.saturating_sub(1)..(y + 2).min(ydim)).flat_map(move |v| {
        (x.saturating_sub(1)..(x + 2).min(xdim))
            .filter(move |&u| connectivity == 8 || u == x || v == y)
            .map(move |u| u + xdim * v)
    })
}

/// `levels` holds one byte per pixel, index `x + xdim * y`.
pub fn watershed(levels: &[u8], xdim: usize, ydim: usize, connectivity: u8) -> Vec<i32> {
    let mut out = vec![INIT; xdim * ydim];
    // Pixels of each level, scanned column by column.
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); 256];
    for x in 0..xdim {
        for y in 0..ydim {
            let p = x + xdim * y;
            buckets[levels[p] as usize].push(p);
        }
    }

    let mut fifo = VecDeque::new();
    let mut label = 0;
    let mut flag = false;
    for bucket in &buckets {
        for &p in bucket {
            out[p] = MASK;
            if window(p, xdim, ydim, connectivity).any(|q| q != p && out[q] >= 0) {
                out[p] = INQUEUE;
                fifo.push_back(p);
            }
        }

        while let Some(p) = fifo.pop_front() {
            for q in window(p, xdim, ydim, connectivity) {
                if q != p && out[q] > 0 {
                    if out[p] == INQUEUE || (out[p] == WSHED && flag) {
                        out[p] = out[q];
                    } else if out[p] > 0 && out[p] != out[q] {
                        out[p] = WSHED;
                        flag = false;
                    }
                } else if out[q] == WSHED && out[p] == INQUEUE {
                    out[p] = WSHED;
                    flag = true;
                } else if out[q] == MASK {
                    out[q] = INQUEUE;
                    fifo.push_back(q);
                }
            }
        }

        for &start in bucket {
            if out[start] != MASK {
                continue;
            }
            label += 1;
            out[start] = label;
            fifo.push_back(start);
            while let Some(p) = fifo.pop_front() {
                for q in window(p, xdim, ydim, connectivity) {
                    if q != p && out[q] == MASK {
                        out[q] = label;
                        fifo.push_back(q);
                    }
                }
            }
        }
    }
    out
}
