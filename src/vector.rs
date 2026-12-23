//! The neighbourhood maximum and minimum of `MDilation` and `MErosion` under
//! the built-in lexicographic and norm orderings.

use std::cmp::Ordering;

#[derive(Clone, Copy)]
pub enum Order {
    Lexico,
    ReverseLexico,
    EuclideanNorm,
}

/// `Tools.cmpr`: equal within 1e-8, and NaN counts as smaller.
fn cmpr(a: f64, b: f64) -> Ordering {
    // Infinities are equal too, though their difference is NaN.
    if a == b {
        return Ordering::Equal;
    }
    let d = a - b;
    if (-1.0e-8..=1.0e-8).contains(&d) {
        Ordering::Equal
    } else if d > 0.0 {
        Ordering::Greater
    } else {
        Ordering::Less
    }
}

fn lexico<'a>(pairs: impl Iterator<Item = (&'a f64, &'a f64)>) -> Ordering {
    pairs
        .map(|(&a, &b)| cmpr(a, b))
        .find(|o| o.is_ne())
        .unwrap_or(Ordering::Equal)
}

fn compare(order: Order, a: &[f64], b: &[f64]) -> Ordering {
    match order {
        Order::Lexico => lexico(a.iter().zip(b)),
        Order::ReverseLexico => lexico(a.iter().zip(b).rev()),
        Order::EuclideanNorm => {
            let norm = |v: &[f64]| v.iter().fold(0.0, |sum, x| sum + x * x).sqrt();
            cmpr(norm(a), norm(b)).then_with(|| lexico(a.iter().zip(b)))
        }
    }
}

/// `pixels` is indexed `c + cdim * (x + xdim * y)`. The samples of `(x, y)`
/// are at `(x + dx, y + dy)`, in the order of `offsets`; those outside the image
/// are skipped, the first of equal samples wins, and a pixel with no sample keeps
/// its value.
pub fn extremum(
    pixels: &[f64],
    (xdim, ydim, cdim): (usize, usize, usize),
    offsets: &[(i64, i64)],
    order: Order,
    maximum: bool,
) -> Vec<f64> {
    let wanted = if maximum {
        Ordering::Greater
    } else {
        Ordering::Less
    };
    // The coordinate `v + d`, if it is inside `0..dim`.
    let inside = |v: usize, d: i64, dim: usize| {
        usize::try_from((v as i64).saturating_add(d))
            .ok()
            .filter(|&w| w < dim)
    };
    let mut out = Vec::with_capacity(pixels.len());
    for y in 0..ydim {
        for x in 0..xdim {
            let at = |x: usize, y: usize| &pixels[cdim * (x + xdim * y)..][..cdim];
            let mut samples = offsets
                .iter()
                .filter_map(|&(dx, dy)| Some(at(inside(x, dx, xdim)?, inside(y, dy, ydim)?)));
            let mut best = samples.next().unwrap_or_else(|| at(x, y));
            for sample in samples {
                if compare(order, sample, best) == wanted {
                    best = sample;
                }
            }
            out.extend_from_slice(best);
        }
    }
    out
}
