//! `BAreaOpening` / `BAreaClosing`: the pixels of every 8-connected
//! foreground component with fewer than `area` pixels.
//!
//! The Python flood-fills one component at a
//! time from a stack of `Point`s and clears the component in the output if
//! it is too small. Which pixels end up cleared depends only on the
//! components, not on the order they are filled in, so this computes the
//! same set with an index stack and a visited array.

const NEIGH: [(isize, isize); 8] = [
    (1, -1),
    (1, 0),
    (1, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (0, 1),
];

pub fn small_components(mask: &[u8], xdim: usize, ydim: usize, area: i64) -> Vec<u8> {
    let n = xdim * ydim;
    let mut out = vec![0u8; n];
    let mut seen = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut comp: Vec<usize> = Vec::new();

    for start in 0..n {
        if mask[start] == 0 || seen[start] {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        comp.clear();
        while let Some(p) = stack.pop() {
            comp.push(p);
            let (x, y) = ((p % xdim) as isize, (p / xdim) as isize);
            for (dx, dy) in NEIGH {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= xdim as isize || ny >= ydim as isize {
                    continue;
                }
                let q = nx as usize + xdim * ny as usize;
                if mask[q] != 0 && !seen[q] {
                    seen[q] = true;
                    stack.push(q);
                }
            }
        }
        // `size < self.area` in the Python, size being the component's
        // pixel count.
        if (comp.len() as i64) < area {
            for &p in &comp {
                out[p] = 1;
            }
        }
    }
    out
}

/// `GAreaOpening` of one channel: the highest threshold at which a pixel lies
/// in a component of at least `area` pixels, or 0.
///
/// `levels[p]` is the number of the 256 thresholds that pixel `p` reaches.
/// Pixels join a union-find forest from the highest level down; after each
/// level, the pixels of every large enough component that have no value yet
/// get the threshold of that level.
pub fn gray_opening(levels: &[u16], xdim: usize, ydim: usize, area: i64) -> Vec<u8> {
    const NONE: usize = usize::MAX;
    let n = xdim * ydim;
    let mut out = vec![0u8; n];
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); 257];
    for (p, &level) in levels.iter().enumerate().take(n) {
        buckets[usize::from(level.min(256))].push(p);
    }

    let mut parent = vec![NONE; n];
    let mut size = vec![0i64; n];
    // Each root's pixels without a value, as a linked list.
    let mut head = vec![NONE; n];
    let mut tail = vec![NONE; n];
    let mut next = vec![NONE; n];

    fn find(parent: &mut [usize], mut p: usize) -> usize {
        while parent[p] != p {
            parent[p] = parent[parent[p]];
            p = parent[p];
        }
        p
    }

    for level in (1..=256).rev() {
        for &p in &buckets[level] {
            parent[p] = p;
            size[p] = 1;
            head[p] = p;
            tail[p] = p;
            let (x, y) = ((p % xdim) as isize, (p / xdim) as isize);
            for (dx, dy) in NEIGH {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= xdim as isize || ny >= ydim as isize {
                    continue;
                }
                let q = nx as usize + xdim * ny as usize;
                if parent[q] == NONE {
                    continue;
                }
                let (a, b) = (find(&mut parent, p), find(&mut parent, q));
                if a == b {
                    continue;
                }
                let (big, small) = if size[a] >= size[b] { (a, b) } else { (b, a) };
                parent[small] = big;
                size[big] += size[small];
                if head[small] != NONE {
                    if head[big] == NONE {
                        head[big] = head[small];
                    } else {
                        next[tail[big]] = head[small];
                    }
                    tail[big] = tail[small];
                }
            }
        }
        // Only components that gained a pixel at this level can have grown.
        for &p in &buckets[level] {
            let root = find(&mut parent, p);
            if size[root] < area {
                continue;
            }
            let mut q = head[root];
            while q != NONE {
                out[q] = (level - 1) as u8;
                q = next[q];
            }
            head[root] = NONE;
        }
    }
    out
}
