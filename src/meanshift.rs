//! `MeanShift._modes`: every pixel climbs, with a flat kernel, to the mean of
//! the pixels within `spatial` pixels and `band` colour units of where it
//! stands. The sums are taken in the same order as in Python, so the modes are
//! the same bit for bit.

const ITERATIONS: usize = 100;

/// `colors` holds three values per pixel. Returns `y, x` per pixel, and the
/// mode's colour. `spatial` and `band` are positive and finite.
pub fn modes(
    colors: &[f64],
    width: usize,
    height: usize,
    spatial: f64,
    band: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = width * height;
    let reach = (spatial as usize).min(width.max(height)) + 1;
    let mut positions = Vec::with_capacity(2 * n);
    let mut modes = colors.to_vec();
    for start in 0..n {
        let mut here = [(start / width) as f64, (start % width) as f64];
        let mut color = [
            colors[3 * start],
            colors[3 * start + 1],
            colors[3 * start + 2],
        ];
        for _ in 0..ITERATIONS {
            // Means of pixel coordinates, so inside the image and not negative.
            let by = (here[0] + 0.5).floor() as usize;
            let bx = (here[1] + 0.5).floor() as usize;
            let mut count = 0.0;
            let mut place = [0.0; 2];
            let mut tone = [0.0; 3];
            for y in by.saturating_sub(reach)..(by + reach + 1).min(height) {
                let dy = y as f64 - here[0];
                for x in bx.saturating_sub(reach)..(bx + reach + 1).min(width) {
                    let dx = x as f64 - here[1];
                    if dy * dy + dx * dx > spatial * spatial {
                        continue;
                    }
                    let c = &colors[3 * (y * width + x)..][..3];
                    let d = [c[0] - color[0], c[1] - color[1], c[2] - color[2]];
                    if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > band * band {
                        continue;
                    }
                    count += 1.0;
                    place[0] += y as f64;
                    place[1] += x as f64;
                    for k in 0..3 {
                        tone[k] += c[k];
                    }
                }
            }
            // A mean of two far clusters can have nothing near it.
            if count == 0.0 {
                break;
            }
            let place = [place[0] / count, place[1] / count];
            let tone = [tone[0] / count, tone[1] / count, tone[2] / count];
            let p = [place[0] - here[0], place[1] - here[1]];
            let t = [tone[0] - color[0], tone[1] - color[1], tone[2] - color[2]];
            let mut moved = (p[0] * p[0] + p[1] * p[1]) / (spatial * spatial);
            moved += (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]) / (band * band);
            here = place;
            color = tone;
            if moved <= 1e-4 {
                break;
            }
        }
        positions.extend_from_slice(&here);
        modes[3 * start..3 * start + 3].copy_from_slice(&color);
    }
    (positions, modes)
}
