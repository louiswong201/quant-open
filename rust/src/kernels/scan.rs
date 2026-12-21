use rayon::prelude::*;
use super::helpers::*;
use super::trait_strategy::Strategy;

/// Result of a parameter grid scan for a single strategy.
#[derive(Clone, Debug)]
pub struct ScanResult {
    pub best_idx: usize,
    pub best_score: f64,
    pub best_ret: f64,
    pub best_dd: f64,
    pub best_nt: i64,
    pub count: usize,
}

/// Generic scan: run a closure on each parameter set in parallel, return best.
fn scan_grid<F>(grid_len: usize, eval_fn: F) -> ScanResult
where
    F: Fn(usize) -> (f64, f64, i64) + Sync,
{
    if grid_len == 0 {
        return ScanResult {
            best_idx: 0, best_score: -1e18, best_ret: 0.0,
            best_dd: 0.0, best_nt: 0, count: 0,
        };
    }
    let results: Vec<(f64, f64, f64, i64)> = (0..grid_len)
        .into_par_iter()
        .map(|k| {
            let (r, d, nt) = eval_fn(k);
            (score(r, d, nt), r, d, nt)
        })
        .collect();

    let mut bi = 0;
    for k in 1..results.len() {
        if results[k].0 > results[bi].0 {
            bi = k;
        }
    }
    ScanResult {
        best_idx: bi,
        best_score: results[bi].0,
        best_ret: results[bi].1,
        best_dd: results[bi].2,
        best_nt: results[bi].3,
        count: grid_len,
    }
}

/// Scan a parameter grid for any Strategy implementation using rayon parallelism.
///
/// Each parameter set is evaluated independently via `Strategy::evaluate`
/// (the coupled kernel for built-ins). Returns the best-scoring parameter set
/// and its metrics.
pub fn scan_strategy(
    strategy: &dyn Strategy,
    param_grid: &[Vec<f64>],
    c: &[f64],
    o: &[f64],
    h: &[f64],
    l: &[f64],
    cp: &CostParams<'_>,
) -> ScanResult {
    scan_grid(param_grid.len(), |k| strategy.evaluate(c, o, h, l, &param_grid[k], cp))
}
