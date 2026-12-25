//! Native kernels behind `morpha._native`.
//!
//! Each kernel is a drop-in replacement for one pure-Python hot loop and
//! must return *exactly* what the Python code returns. Outside `detmath` they use only
//! integers, booleans and correctly rounded IEEE arithmetic, so the results
//! are the same bit for bit. The
//! Python code stays the reference: `morpha._accel` picks the kernel when the
//! extension is available, and `tests/test_native_parity.py` compares the
//! two on randomized inputs.
//!
//! Data crosses the boundary as `bytes` (one byte per mask pixel, or
//! little-endian integers), which numpy reads and writes without copies on
//! the Python side.

use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

mod amoeba;
mod area;
mod cm;
mod components;
mod detmath;
mod meanshift;
mod path;
mod reconstruct;
mod trees;
mod vector;
mod watershed;

fn check_len(name: &str, got: usize, want: usize) -> PyResult<()> {
    if got < want {
        return Err(PyValueError::new_err(format!(
            "{name}: expected at least {want} elements, got {got}"
        )));
    }
    Ok(())
}

/// `data` as a Python `bytes`, raising `MemoryError` where `PyBytes::new` would panic.
pub(crate) fn py_bytes<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    PyBytes::new_with(py, data.len(), |out| {
        out.copy_from_slice(data);
        Ok(())
    })
}

/// Path-opening run lengths (`BPathOpening.path_run_lengths`).
///
/// `mask`: `xdim * ydim` bytes, nonzero = foreground, index `x + xdim * y`.
/// Returns `4 * xdim * ydim` little-endian `u32`s: the SN, WE, SWNE and NWSE
/// run lengths one after another (0 on background).
#[pyfunction]
fn path_run_lengths<'py>(
    py: Python<'py>,
    mask: &[u8],
    xdim: usize,
    ydim: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let n = xdim
        .checked_mul(ydim)
        .ok_or_else(|| PyValueError::new_err("image too large"))?;
    check_len("mask", mask.len(), n)?;
    let mask = &mask[..n];
    let out = py.detach(|| path::run_lengths(mask, xdim, ydim));
    let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    py_bytes(py, &bytes)
}

/// Pixels of the 8-connected foreground components smaller than `area`
/// (`BAreaOpening`; `BAreaClosing` passes the inverted mask).
///
/// `mask`: `xdim * ydim` bytes, nonzero = foreground. Returns `xdim * ydim`
/// bytes, 1 where the pixel belongs to a component of fewer than `area`
/// pixels.
#[pyfunction]
fn small_components<'py>(
    py: Python<'py>,
    mask: &[u8],
    xdim: usize,
    ydim: usize,
    area: i64,
) -> PyResult<Bound<'py, PyBytes>> {
    let n = xdim
        .checked_mul(ydim)
        .ok_or_else(|| PyValueError::new_err("image too large"))?;
    check_len("mask", mask.len(), n)?;
    let mask = &mask[..n];
    let out = py.detach(|| area::small_components(mask, xdim, ydim, area));
    py_bytes(py, &out)
}

/// Amoeba structuring-element masks (`ComputeSEs`).
///
/// `pixels`: `xdim * ydim` little-endian `i64`s, the input's `getXYByte`
/// values. Returns `xdim * ydim` masks of `side * side` bytes each (pixel
/// order `x + xdim * y`; mask order as the `FlatSE`'s flat storage), where
/// `side` is the size `FlatSE.square(2 * size + 1)` ends up with.
#[pyfunction]
fn amoeba_masks<'py>(
    py: Python<'py>,
    pixels: &[u8],
    xdim: usize,
    ydim: usize,
    size: i64,
    weight: f64,
) -> PyResult<Bound<'py, PyBytes>> {
    let n = xdim
        .checked_mul(ydim)
        .ok_or_else(|| PyValueError::new_err("image too large"))?;
    check_len("pixels", pixels.len() / 8, n)?;
    // As many bytes as the masks take, so that a huge size is refused, not wrapped.
    size.checked_mul(2)
        .and_then(|s| s.checked_add(2))
        .and_then(|side| side.checked_mul(side))
        .filter(|&ss| {
            size >= 1
                && n.checked_mul(ss as usize)
                    .is_some_and(|t| t <= isize::MAX as usize)
        })
        .ok_or_else(|| PyValueError::new_err("size out of range"))?;
    let pix: Vec<i64> = pixels[..n * 8]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect();
    let out = py
        .detach(|| amoeba::masks(&pix, xdim, ydim, size, weight))
        .map_err(|_| PyMemoryError::new_err("not enough memory for the structuring elements"))?;
    py_bytes(py, &out)
}

fn area_of(xdim: usize, ydim: usize) -> PyResult<usize> {
    xdim.checked_mul(ydim)
        .ok_or_else(|| PyValueError::new_err("image too large"))
}

fn read_values<const N: usize, T>(
    name: &str,
    bytes: &[u8],
    n: usize,
    from: fn([u8; N]) -> T,
) -> PyResult<Vec<T>> {
    check_len(name, bytes.len() / N, n)?;
    Ok(bytes.as_chunks::<N>().0[..n]
        .iter()
        .map(|c| from(*c))
        .collect())
}

/// `FastGrayReconstruction` of one channel.
///
/// `marker`, `mask`: `xdim * ydim` little-endian `f64`s without NaN. Returns
/// as many.
#[pyfunction]
fn gray_reconstruction<'py>(
    py: Python<'py>,
    marker: &[u8],
    mask: &[u8],
    xdim: usize,
    ydim: usize,
    connectivity: u8,
    inverse: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let n = area_of(xdim, ydim)?;
    let marker = read_values("marker", marker, n, f64::from_le_bytes)?;
    let mask = read_values("mask", mask, n, f64::from_le_bytes)?;
    let out =
        py.detach(|| reconstruct::reconstruct(&marker, &mask, xdim, ydim, connectivity, inverse));
    let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    py_bytes(py, &bytes)
}

/// Connected components, see `components::components`.
///
/// `values`: `xdim * ydim` little-endian `i64`s. Returns the pixel indices and
/// the component sizes, both as little-endian `u64`s.
#[pyfunction]
fn connected_components<'py>(
    py: Python<'py>,
    values: &[u8],
    xdim: usize,
    ydim: usize,
    offsets: Vec<(i64, i64)>,
    background: Option<i64>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let n = area_of(xdim, ydim)?;
    let values = read_values("values", values, n, i64::from_le_bytes)?;
    let (order, sizes) =
        py.detach(|| components::components(&values, xdim, ydim, &offsets, background));
    let bytes = |v: Vec<u64>| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    Ok((py_bytes(py, &bytes(order))?, py_bytes(py, &bytes(sizes))?))
}

/// `GAreaOpening` of one channel.
///
/// `levels`: `xdim * ydim` little-endian `u16`s, see `area::gray_opening`.
/// Returns `xdim * ydim` bytes.
#[pyfunction]
fn gray_area_opening<'py>(
    py: Python<'py>,
    levels: &[u8],
    xdim: usize,
    ydim: usize,
    area: i64,
) -> PyResult<Bound<'py, PyBytes>> {
    let n = area_of(xdim, ydim)?;
    check_len("levels", levels.len() / 2, n)?;
    let levels: Vec<u16> = levels[..n * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect();
    let out = py.detach(|| area::gray_opening(&levels, xdim, ydim, area));
    py_bytes(py, &out)
}

/// `Watershed` of one channel.
///
/// `levels`: `xdim * ydim` bytes. Returns `xdim * ydim` little-endian `i32`
/// labels.
#[pyfunction]
fn watershed_channel<'py>(
    py: Python<'py>,
    levels: &[u8],
    xdim: usize,
    ydim: usize,
    connectivity: u8,
) -> PyResult<Bound<'py, PyBytes>> {
    let n = area_of(xdim, ydim)?;
    check_len("levels", levels.len(), n)?;
    let levels = &levels[..n];
    let out = py.detach(|| watershed::watershed(levels, xdim, ydim, connectivity));
    let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    py_bytes(py, &bytes)
}

/// Where each pixel's mean-shift climb ends (`MeanShift`).
///
/// `colors`: `3 * xdim * ydim` little-endian `f64`s. Returns the positions
/// (`y, x` per pixel) and the colours, as `f64`s.
#[pyfunction]
fn mean_shift_modes<'py>(
    py: Python<'py>,
    colors: &[u8],
    xdim: usize,
    ydim: usize,
    spatial: f64,
    band: f64,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let n = area_of(xdim, ydim)?
        .checked_mul(3)
        .ok_or_else(|| PyValueError::new_err("image too large"))?;
    check_len("colors", colors.len() / 8, n)?;
    let colors: Vec<f64> = colors[..n * 8]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    let (positions, modes) = py.detach(|| meanshift::modes(&colors, xdim, ydim, spatial, band));
    let bytes = |v: Vec<f64>| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    Ok((
        py_bytes(py, &bytes(positions))?,
        py_bytes(py, &bytes(modes))?,
    ))
}

/// The vector maximum or minimum over a flat structuring element.
///
/// `pixels`: `xdim * ydim * cdim` little-endian `f64`s. `order`: 0 lexicographic,
/// 1 reverse lexicographic, 2 Euclidean norm. Returns as many `f64`s.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn vector_extremum<'py>(
    py: Python<'py>,
    pixels: &[u8],
    xdim: usize,
    ydim: usize,
    cdim: usize,
    offsets: Vec<(i64, i64)>,
    order: u8,
    maximum: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let n = area_of(area_of(xdim, ydim)?, cdim)?;
    check_len("pixels", pixels.len() / 8, n)?;
    let order = match order {
        0 => vector::Order::Lexico,
        1 => vector::Order::ReverseLexico,
        2 => vector::Order::EuclideanNorm,
        _ => return Err(PyValueError::new_err("unknown ordering")),
    };
    let pixels: Vec<f64> = pixels[..n * 8]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    let out = py.detach(|| vector::extremum(&pixels, (xdim, ydim, cdim), &offsets, order, maximum));
    let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    py_bytes(py, &bytes)
}

/// Little-endian `i64`s that must all be indices below `bound`.
fn read_indices(name: &str, bytes: &[u8], bound: usize) -> PyResult<Vec<usize>> {
    let values = read_values(name, bytes, bytes.len() / 8, i64::from_le_bytes)?;
    values
        .into_iter()
        .map(|v| match usize::try_from(v) {
            Ok(i) if i < bound => Ok(i),
            _ => Err(PyValueError::new_err(format!("{name}: index out of range"))),
        })
        .collect()
}

fn to_bytes<const N: usize, T: Copy>(values: &[T], to: fn(T) -> [u8; N]) -> Vec<u8> {
    values.iter().flat_map(|&v| to(v)).collect()
}

/// Merging components along edges, see `trees::binary_tree`.
///
/// `p`, `q`: the edges' ends as little-endian `i64`s, in merge order. Returns
/// the parents, the edges used and the children, as little-endian `u64`s.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn binary_tree<'py>(
    py: Python<'py>,
    leaves: usize,
    p: &[u8],
    q: &[u8],
) -> PyResult<(
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
)> {
    if leaves > isize::MAX as usize / 16 {
        return Err(PyValueError::new_err("image too large"));
    }
    let p = read_indices("p", p, leaves)?;
    let q = read_indices("q", q, leaves)?;
    let (parent, used, children) = py.detach(|| trees::binary_tree(leaves, &p, &q));
    Ok((
        py_bytes(py, &to_bytes(&parent, u64::to_le_bytes))?,
        py_bytes(py, &to_bytes(&used, u64::to_le_bytes))?,
        py_bytes(py, &to_bytes(&children, u64::to_le_bytes))?,
    ))
}

/// The tree of shapes of an interpolated image, see `trees::shapes`.
///
/// `low`, `high`: `height * width` finite little-endian `f64`s; `pixels`:
/// little-endian `f64`s; `points`: as many little-endian `i64`s. Returns the
/// parents as little-endian `u64`s and the altitudes as `f64`s.
#[pyfunction]
fn tree_of_shapes<'py>(
    py: Python<'py>,
    low: &[u8],
    high: &[u8],
    height: usize,
    width: usize,
    pixels: &[u8],
    points: &[u8],
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let n = area_of(width, height)?;
    if n == 0 {
        return Err(PyValueError::new_err("empty grid"));
    }
    let low = read_values("low", low, n, f64::from_le_bytes)?;
    let high = read_values("high", high, n, f64::from_le_bytes)?;
    let pixels = read_values("pixels", pixels, pixels.len() / 8, f64::from_le_bytes)?;
    let points = read_indices("points", points, n)?;
    if points.len() != pixels.len() {
        return Err(PyValueError::new_err("one point per pixel"));
    }
    let (parent, altitude) =
        py.detach(|| trees::shapes(&low, &high, height, width, &pixels, &points));
    Ok((
        py_bytes(py, &to_bytes(&parent, u64::to_le_bytes))?,
        py_bytes(py, &to_bytes(&altitude, f64::to_le_bytes))?,
    ))
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(path_run_lengths, m)?)?;
    m.add_function(wrap_pyfunction!(small_components, m)?)?;
    m.add_function(wrap_pyfunction!(amoeba_masks, m)?)?;
    m.add_function(wrap_pyfunction!(gray_area_opening, m)?)?;
    m.add_function(wrap_pyfunction!(watershed_channel, m)?)?;
    m.add_function(wrap_pyfunction!(vector_extremum, m)?)?;
    m.add_function(wrap_pyfunction!(mean_shift_modes, m)?)?;
    m.add_function(wrap_pyfunction!(gray_reconstruction, m)?)?;
    m.add_function(wrap_pyfunction!(connected_components, m)?)?;
    m.add_function(wrap_pyfunction!(binary_tree, m)?)?;
    m.add_function(wrap_pyfunction!(tree_of_shapes, m)?)?;
    detmath::register(m)?;
    Ok(())
}
