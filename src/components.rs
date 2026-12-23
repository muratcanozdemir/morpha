//! Connected components by depth-first search (`ConnectedComponents` and
//! `GrayConnectedComponents`).
//!
//! The pixels are listed in the order the Python search pops them.

/// `values`: one per pixel, index `x + xdim * y`; neighbours join when their
/// values are equal, and pixels equal to `background` belong to no component.
/// `offsets` are the neighbours in the order they are tried.
///
/// Returns the pixel indices component by component, and each component's size.
pub fn components(
    values: &[i64],
    xdim: usize,
    ydim: usize,
    offsets: &[(i64, i64)],
    background: Option<i64>,
) -> (Vec<u64>, Vec<u64>) {
    let mut seen = vec![false; values.len()];
    let mut order = Vec::new();
    let mut sizes = Vec::new();
    let mut stack = Vec::new();
    for start in 0..values.len() {
        let value = values[start];
        if seen[start] || Some(value) == background {
            continue;
        }
        let first = order.len();
        seen[start] = true;
        stack.push(start);
        while let Some(p) = stack.pop() {
            order.push(p as u64);
            for &(dx, dy) in offsets {
                let x = (p % xdim) as i64 + dx;
                let y = (p / xdim) as i64 + dy;
                if x < 0 || y < 0 || x >= xdim as i64 || y >= ydim as i64 {
                    continue;
                }
                let q = x as usize + xdim * y as usize;
                if !seen[q] && values[q] == value {
                    seen[q] = true;
                    stack.push(q);
                }
            }
        }
        sizes.push((order.len() - first) as u64);
    }
    (order, sizes)
}
