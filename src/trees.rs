//! Component trees and hierarchies (`morpha.algorithms.hierarchy`).

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};

fn find(root: &mut [usize], mut n: usize) -> usize {
    while root[n] != n {
        root[n] = root[root[n]];
        n = root[n];
    }
    n
}

/// `_build.binary_tree`, with the edges already in the order they merge and
/// every end below `leaves`.
///
/// Returns the parent of each of the `2 * leaves - 1` nodes, the position of
/// the edge behind each internal node, and its two children.
pub fn binary_tree(leaves: usize, p: &[usize], q: &[usize]) -> (Vec<u64>, Vec<u64>, Vec<u64>) {
    let size = (2 * leaves).saturating_sub(1);
    let mut parent: Vec<u64> = (0..size as u64).collect();
    let mut root: Vec<usize> = (0..size).collect();
    let mut used = Vec::new();
    let mut children = Vec::new();
    let mut node = leaves;
    for (e, (&a, &b)) in p.iter().zip(q).enumerate() {
        if node == size {
            break;
        }
        let (a, b) = (find(&mut root, a), find(&mut root, b));
        if a == b {
            continue;
        }
        parent[a] = node as u64;
        parent[b] = node as u64;
        root[a] = node;
        root[b] = node;
        used.push(e as u64);
        children.push(a as u64);
        children.push(b as u64);
        node += 1;
    }
    (parent, used, children)
}

/// A finite level, ordered and hashed as Python does a float: -0.0 is 0.0.
#[derive(Clone, Copy, PartialEq)]
struct Level(f64);

impl Eq for Level {}

impl Ord for Level {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl PartialOrd for Level {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn key(level: f64) -> u64 {
    (level + 0.0).to_bits()
}

fn neighbours(n: usize, height: usize, width: usize) -> impl Iterator<Item = usize> {
    let (y, x) = (n / width, n % width);
    [
        (x > 0).then(|| n - 1),
        (x + 1 < width).then(|| n + 1),
        (y > 0).then(|| n - width),
        (y + 1 < height).then(|| n + width),
    ]
    .into_iter()
    .flatten()
}

/// `TreeOfShapes._propagate`: the order the points are visited in, and the
/// level each is visited at.
fn propagate(low: &[f64], high: &[f64], height: usize, width: usize) -> (Vec<usize>, Vec<f64>) {
    let mut level = low[0];
    let mut order = Vec::with_capacity(low.len());
    let mut flat = vec![0.0; low.len()];
    let mut seen = vec![false; low.len()];
    seen[0] = true;
    let mut queues: HashMap<u64, Vec<usize>> = HashMap::from([(key(level), vec![0])]);
    let mut above: BinaryHeap<Reverse<Level>> = BinaryHeap::new();
    let mut below: BinaryHeap<Level> = BinaryHeap::new();
    while !queues.is_empty() {
        if !queues.contains_key(&key(level)) {
            while above
                .peek()
                .is_some_and(|v| !queues.contains_key(&key(v.0.0)))
            {
                above.pop();
            }
            while below
                .peek()
                .is_some_and(|v| !queues.contains_key(&key(v.0)))
            {
                below.pop();
            }
            // The nearer of the two, the one above on a tie.
            level = match (above.peek(), below.peek()) {
                (Some(a), Some(b)) if (b.0 - level).abs() < (a.0.0 - level).abs() => b.0,
                (Some(a), _) => a.0.0,
                (None, Some(b)) => b.0,
                (None, None) => unreachable!("every queue has its level in a heap"),
            };
        }
        let Some(queue) = queues.get_mut(&key(level)) else {
            unreachable!("the level was chosen for its queue")
        };
        let Some(n) = queue.pop() else {
            unreachable!("empty queues are removed")
        };
        if queue.is_empty() {
            queues.remove(&key(level));
        }
        order.push(n);
        flat[n] = level;
        for m in neighbours(n, height, width) {
            if seen[m] {
                continue;
            }
            seen[m] = true;
            // Python's `min(max(level, low), high)`.
            let raised = if low[m] > level { low[m] } else { level };
            let at = if high[m] < raised { high[m] } else { raised };
            queues
                .entry(key(at))
                .or_insert_with(|| {
                    if at > level {
                        above.push(Reverse(Level(at)));
                    } else if at < level {
                        below.push(Level(at));
                    }
                    Vec::new()
                })
                .push(m);
        }
    }
    (order, flat)
}

/// `TreeOfShapes._shapes`: `low` and `high` bound each point of the
/// interpolated grid, `pixels` are the `ydim * xdim` pixel values and
/// `points` their places in the grid.
///
/// Returns the parent and altitude of every node of the tree.
pub fn shapes(
    low: &[f64],
    high: &[f64],
    height: usize,
    width: usize,
    pixels: &[f64],
    points: &[usize],
) -> (Vec<u64>, Vec<f64>) {
    let (order, level) = propagate(low, high, height, width);

    // Union-find in reverse order gives a parent for every grid point.
    let mut up: Vec<usize> = (0..order.len()).collect();
    let mut root = vec![usize::MAX; order.len()];
    for &n in order.iter().rev() {
        up[n] = n;
        root[n] = n;
        for m in neighbours(n, height, width) {
            if root[m] != usize::MAX {
                let r = find(&mut root, m);
                if r != n {
                    up[r] = n;
                    root[r] = n;
                }
            }
        }
    }
    for &n in &order {
        if level[up[up[n]]] == level[up[n]] {
            up[n] = up[up[n]];
        }
    }

    // A node per level component; keep those holding pixels of their own or
    // joining several kept nodes.
    let first = order[0];
    let canonical: Vec<usize> = order
        .iter()
        .copied()
        .filter(|&n| n == first || level[up[n]] != level[n])
        .collect();
    let mut number = vec![usize::MAX; order.len()];
    for (i, &n) in canonical.iter().enumerate() {
        number[n] = i;
    }
    let mut below: Vec<Vec<usize>> = vec![Vec::new(); canonical.len()];
    for (i, &n) in points.iter().enumerate() {
        let owner = if number[n] != usize::MAX { n } else { up[n] };
        below[number[owner]].push(i);
    }

    let mut parent: Vec<u64> = (0..pixels.len() as u64).collect();
    let mut altitude = pixels.to_vec();
    for (i, &n) in canonical.iter().enumerate().rev() {
        let mut children = std::mem::take(&mut below[i]);
        if children.len() > 1 || children.first().is_some_and(|&c| c < pixels.len()) {
            let node = parent.len();
            parent.push(node as u64);
            altitude.push(level[n]);
            for &child in &children {
                parent[child] = node as u64;
            }
            children = vec![node];
        }
        if n != first {
            below[number[up[n]]].append(&mut children);
        }
    }
    (parent, altitude)
}
