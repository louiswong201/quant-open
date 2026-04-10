/// Monte Carlo perturbation functions for robustness testing.
///
/// Deterministic random with seed for reproducibility.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Perturb OHLC with Gaussian noise, maintaining validity (h >= max(o,c), l <= min(o,c)).
pub fn perturb_ohlc(
    close: &[f64], open: &[f64], high: &[f64], low: &[f64],
    noise_std: f64, seed: u64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = close.len();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut c_p = vec![0.0; n];
    let mut o_p = vec![0.0; n];
    let mut h_p = vec![0.0; n];
    let mut l_p = vec![0.0; n];

    for i in 0..n {
        let nc: f64 = 1.0 + rng.gen::<f64>() * 2.0 * noise_std - noise_std; // approximate normal
        let no: f64 = 1.0 + rng.gen::<f64>() * 2.0 * noise_std - noise_std;
        c_p[i] = close[i] * nc;
        o_p[i] = open[i] * no;
        let body_hi = c_p[i].max(o_p[i]);
        let body_lo = c_p[i].min(o_p[i]);
        let uw = (high[i] - close[i].max(open[i])).max(0.0);
        let lw = (close[i].min(open[i]) - low[i]).max(0.0);
        let nw1: f64 = 1.0 + rng.gen::<f64>() * noise_std - noise_std * 0.5;
        let nw2: f64 = 1.0 + rng.gen::<f64>() * noise_std - noise_std * 0.5;
        h_p[i] = (body_hi + uw * nw1).max(body_hi);
        l_p[i] = (body_lo - lw * nw2).min(body_lo);
    }
    (c_p, o_p, h_p, l_p)
}

/// Shuffle OHLC roles within each bar (random reassignment).
pub fn shuffle_ohlc(
    close: &[f64], open: &[f64], high: &[f64], low: &[f64],
    seed: u64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = close.len();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut c_p = vec![0.0; n];
    let mut o_p = vec![0.0; n];
    let mut h_p = vec![0.0; n];
    let mut l_p = vec![0.0; n];

    for i in 0..n {
        let mut vals = [open[i], high[i], low[i], close[i]];
        // Fisher-Yates shuffle
        for j in (1..4).rev() {
            let k = rng.gen_range(0..=j);
            vals.swap(j, k);
        }
        // Enforce h = max, l = min
        let mx = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mn = vals.iter().cloned().fold(f64::INFINITY, f64::min);
        h_p[i] = mx;
        l_p[i] = mn;
        // Remaining two → o, c
        let mut ri = 0;
        let mut rem = [0.0f64; 2];
        for &v in &vals {
            if (v - mx).abs() < 1e-15 || (v - mn).abs() < 1e-15 {
                continue;
            }
            if ri < 2 {
                rem[ri] = v;
                ri += 1;
            }
        }
        // If all four are the same or only 2 distinct, fill remaining
        if ri == 0 {
            rem[0] = vals[0];
            rem[1] = vals[1];
        } else if ri == 1 {
            rem[1] = vals[3];
        }
        o_p[i] = rem[0];
        c_p[i] = rem[1];
    }
    (c_p, o_p, h_p, l_p)
}

/// Block bootstrap: resample contiguous blocks with replacement, maintaining price continuity.
pub fn block_bootstrap_ohlc(
    close: &[f64], open: &[f64], high: &[f64], low: &[f64],
    block_size: usize, seed: u64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = close.len();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut c_p = vec![0.0; n];
    let mut o_p = vec![0.0; n];
    let mut h_p = vec![0.0; n];
    let mut l_p = vec![0.0; n];

    let max_start = if n > block_size { n - block_size } else { 0 };
    let mut idx = 0;
    let mut last_c = close[0];

    while idx < n {
        let start = rng.gen_range(0..=max_start);
        let scale = if start > 0 && close[start - 1] > 0.0 {
            last_c / close[start - 1]
        } else {
            1.0
        };

        for j in 0..block_size {
            if idx >= n {
                break;
            }
            let si = (start + j).min(n - 1);
            c_p[idx] = close[si] * scale;
            o_p[idx] = open[si] * scale;
            h_p[idx] = high[si] * scale;
            l_p[idx] = low[si] * scale;
            last_c = c_p[idx];
            idx += 1;
        }
    }
    (c_p, o_p, h_p, l_p)
}

// =====================================================================
//  Multi-TF Fusion
// =====================================================================

/// Trend filter fusion: entry signal only when trend agrees.
pub fn fuse_trend_filter(trend: &[i8], entry: &[i8]) -> Vec<i8> {
    let n = trend.len();
    let mut fused = vec![0i8; n];
    for i in 0..n {
        if trend[i] > 0 && entry[i] > 0 {
            fused[i] = 1;
        } else if trend[i] < 0 && entry[i] < 0 {
            fused[i] = -1;
        }
    }
    fused
}

/// Consensus fusion: majority vote across timeframe position arrays.
pub fn fuse_consensus(arrays: &[&[i8]], threshold: f64) -> Vec<i8> {
    if arrays.is_empty() {
        return vec![];
    }
    let n = arrays[0].len();
    let k = arrays.len();
    let mut fused = vec![0i8; n];
    for i in 0..n {
        let mut longs = 0usize;
        let mut shorts = 0usize;
        for j in 0..k {
            if i < arrays[j].len() {
                if arrays[j][i] > 0 { longs += 1; }
                else if arrays[j][i] < 0 { shorts += 1; }
            }
        }
        if longs as f64 > threshold {
            fused[i] = 1;
        } else if shorts as f64 > threshold {
            fused[i] = -1;
        }
    }
    fused
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_perturb_ohlc_deterministic() {
        let c = vec![100.0, 101.0, 102.0, 101.5, 103.0];
        let o = vec![99.5, 100.5, 101.5, 102.0, 101.0];
        let h = vec![101.0, 102.0, 103.0, 102.5, 104.0];
        let l = vec![99.0, 100.0, 101.0, 101.0, 100.5];
        let (c1, o1, h1, l1) = perturb_ohlc(&c, &o, &h, &l, 0.01, 42);
        let (c2, o2, h2, l2) = perturb_ohlc(&c, &o, &h, &l, 0.01, 42);
        assert_eq!(c1, c2); // deterministic
        assert_eq!(o1, o2);
        // h >= max(o,c), l <= min(o,c)
        for i in 0..5 {
            assert!(h1[i] >= c1[i].max(o1[i]));
            assert!(l1[i] <= c1[i].min(o1[i]));
        }
    }

    #[test]
    fn test_shuffle_ohlc_preserves_range() {
        let c = vec![100.0, 105.0, 98.0];
        let o = vec![99.0, 103.0, 100.0];
        let h = vec![102.0, 106.0, 101.0];
        let l = vec![98.0, 102.0, 97.0];
        let (cp, op, hp, lp) = shuffle_ohlc(&c, &o, &h, &l, 42);
        for i in 0..3 {
            assert!(hp[i] >= cp[i].max(op[i]));
            assert!(lp[i] <= cp[i].min(op[i]));
        }
    }

    #[test]
    fn test_block_bootstrap_length() {
        let c = vec![100.0; 100];
        let o = vec![99.0; 100];
        let h = vec![101.0; 100];
        let l = vec![98.0; 100];
        let (cp, _, _, _) = block_bootstrap_ohlc(&c, &o, &h, &l, 10, 42);
        assert_eq!(cp.len(), 100);
    }

    #[test]
    fn test_fuse_trend_filter() {
        let trend = vec![1i8, 1, -1, -1, 0, 1];
        let entry = vec![1i8, -1, -1, 1, 1, 0];
        let fused = fuse_trend_filter(&trend, &entry);
        assert_eq!(fused, vec![1, 0, -1, 0, 0, 0]);
    }

    #[test]
    fn test_fuse_consensus() {
        let a1 = vec![1i8, 1, -1, 0];
        let a2 = vec![1i8, -1, -1, 1];
        let a3 = vec![1i8, 1, 0, -1];
        let arrays: Vec<&[i8]> = vec![&a1, &a2, &a3];
        let fused = fuse_consensus(&arrays, 1.5); // need > 1.5 → at least 2
        // i=0: 3 longs > 1.5 → 1; i=1: 2 longs > 1.5 → 1; i=2: 2 shorts > 1.5 → -1; i=3: balanced → 0
        assert_eq!(fused, vec![1, 1, -1, 0]);
    }
}
