/// Alpha factor kernels — Rust replacements for Numba-compiled Python factors.
///
/// 3 categories × 3 factors = 9 total:
///   Order Flow:   OFI, VPIN, Trade Imbalance
///   Volatility:   Yang-Zhang Vol, Vol-of-Vol, Vol Ratio
///   Cross-Asset:  Rolling Beta, Rolling Correlation, Lead-Lag Ratio
///
/// All functions accept slices and return Vec<f64> with NaN padding
/// for insufficient lookback, exactly matching the Python Numba kernels.

// =====================================================================
//  Order Flow Features
// =====================================================================

/// Order Flow Imbalance (OFI) — rolling sum of bar-level directional volume.
///
/// bar_ofi = volume * (2*close - high - low) / (high - low + 1e-10)
/// Then rolling sum over `window` bars.
///
/// Ref: Cont, Kukanov & Stoikov (2014)
pub fn ofi(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    window: usize,
) -> Vec<f64> {
    let n = close.len();
    let mut raw = vec![0.0f64; n];
    for i in 0..n {
        let hl = high[i] - low[i];
        if hl < 1e-10 {
            raw[i] = 0.0;
        } else {
            raw[i] = volume[i] * (2.0 * close[i] - high[i] - low[i]) / hl;
        }
    }

    let mut out = vec![f64::NAN; n];
    if n < window || window == 0 {
        return out;
    }
    let mut s = 0.0;
    for i in 0..window {
        s += raw[i];
    }
    out[window - 1] = s;
    for i in window..n {
        s += raw[i] - raw[i - window];
        out[i] = s;
    }
    out
}

/// Volume-Synchronized Probability of Informed Trading (VPIN).
///
/// Simplified bar-level approximation:
///   1. Classify each bar as buy/sell by close vs previous close
///   2. Accumulate into volume buckets; a bucket closes once it holds
///      1/n_buckets of the volume traded up to and including the current
///      bar, so the bucket size never depends on later bars
///   3. VPIN = |buy_vol - sell_vol| / total_vol per bucket
///
/// The trailing incomplete bucket is not emitted.  Must stay identical to
/// the Python fallback `quant_framework.alpha.order_flow._vpin_numba`.
///
/// Ref: Easley, Lopez de Prado & O'Hara (2012)
pub fn vpin(close: &[f64], volume: &[f64], n_buckets: usize) -> Vec<f64> {
    let n = close.len();
    let mut out = vec![f64::NAN; n];
    if n < 2 || n_buckets == 0 {
        return out;
    }

    let mut cum_vol = volume[0];
    let mut buy_vol = 0.0f64;
    let mut sell_vol = 0.0f64;
    let mut bucket_vol = 0.0f64;

    for i in 1..n {
        let v = volume[i];
        cum_vol += v;
        if close[i] >= close[i - 1] {
            buy_vol += v;
        } else {
            sell_vol += v;
        }
        bucket_vol += v;

        let bucket_size = cum_vol / n_buckets as f64;
        if bucket_size > 0.0 && bucket_vol >= bucket_size {
            let total = buy_vol + sell_vol;
            out[i] = if total > 0.0 {
                (buy_vol - sell_vol).abs() / total
            } else {
                0.0
            };
            buy_vol = 0.0;
            sell_vol = 0.0;
            bucket_vol = 0.0;
        }
    }
    out
}

/// Rolling trade imbalance: (buy_vol - sell_vol) / total_vol.
///
/// Buy/sell classification uses the tick rule:
///   close[i] > close[i-1] → buy; close[i] < close[i-1] → sell.
pub fn trade_imbalance(close: &[f64], volume: &[f64], window: usize) -> Vec<f64> {
    let n = close.len();
    let mut signed = vec![0.0f64; n];
    for i in 1..n {
        if close[i] > close[i - 1] {
            signed[i] = volume[i];
        } else if close[i] < close[i - 1] {
            signed[i] = -volume[i];
        }
        // equal → 0.0 (default)
    }

    let mut out = vec![f64::NAN; n];
    if n < window || window == 0 {
        return out;
    }

    let mut s_signed = 0.0f64;
    let mut s_total = 0.0f64;
    for i in 0..window {
        s_signed += signed[i];
        s_total += volume[i];
    }
    if s_total > 0.0 {
        out[window - 1] = s_signed / s_total;
    }
    for i in window..n {
        s_signed += signed[i] - signed[i - window];
        s_total += volume[i] - volume[i - window];
        out[i] = if s_total > 0.0 {
            s_signed / s_total
        } else {
            0.0
        };
    }
    out
}

// =====================================================================
//  Volatility Features
// =====================================================================

/// Yang-Zhang volatility estimator — most efficient OHLC estimator.
///
/// σ² = σ_overnight² + k·σ_open² + (1-k)·σ_RS²
/// where σ_RS is Rogers-Satchell and k is chosen for minimum variance.
///
/// Ref: Yang & Zhang (2000)
pub fn yang_zhang_vol(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    window: usize,
) -> Vec<f64> {
    let n = close.len();
    let mut out = vec![f64::NAN; n];
    if n < window + 1 || window == 0 {
        return out;
    }

    for i in window..n {
        let mut s_oc = 0.0f64;
        let mut s_oc2 = 0.0f64;
        let mut s_co = 0.0f64;
        let mut s_co2 = 0.0f64;
        let mut s_rs = 0.0f64;

        for j in (i + 1 - window)..=i {
            if j == 0 {
                continue;
            }
            let log_co = if close[j - 1] > 0.0 {
                (open[j] / close[j - 1]).ln()
            } else {
                0.0
            };
            let log_oc = if open[j] > 0.0 {
                (close[j] / open[j]).ln()
            } else {
                0.0
            };
            let log_ho = if open[j] > 0.0 {
                (high[j] / open[j]).ln()
            } else {
                0.0
            };
            let log_lo = if open[j] > 0.0 {
                (low[j] / open[j]).ln()
            } else {
                0.0
            };
            let log_hc = if close[j] > 0.0 {
                (high[j] / close[j]).ln()
            } else {
                0.0
            };
            let log_lc = if close[j] > 0.0 {
                (low[j] / close[j]).ln()
            } else {
                0.0
            };

            s_co += log_co;
            s_co2 += log_co * log_co;
            s_oc += log_oc;
            s_oc2 += log_oc * log_oc;
            s_rs += log_ho * log_hc + log_lo * log_lc;
        }

        let w = window as f64;
        let var_co = s_co2 / w - (s_co / w).powi(2);
        let var_oc = s_oc2 / w - (s_oc / w).powi(2);
        let var_rs = s_rs / w;

        let k = 0.34 / (1.34 + (w + 1.0) / (w - 1.0));
        let sigma2 = var_co + k * var_oc + (1.0 - k) * var_rs;
        out[i] = sigma2.max(0.0).sqrt();
    }
    out
}

/// Volatility of volatility: rolling std of rolling vol.
///
/// Captures the "convexity" of the vol process.
/// High vol-of-vol → fat-tailed return distributions → increased tail risk.
pub fn vol_of_vol(close: &[f64], vol_window: usize, vov_window: usize) -> Vec<f64> {
    let n = close.len();
    let mut out = vec![f64::NAN; n];
    if n < vol_window + vov_window || vol_window == 0 || vov_window == 0 {
        return out;
    }

    // Step 1: log returns
    let mut ret = vec![0.0f64; n];
    for i in 1..n {
        ret[i] = if close[i - 1] > 0.0 {
            (close[i] / close[i - 1]).ln()
        } else {
            0.0
        };
    }

    // Step 2: rolling vol
    let mut vol = vec![f64::NAN; n];
    for i in (vol_window - 1)..n {
        let mut s = 0.0f64;
        let mut s2 = 0.0f64;
        for j in (i + 1 - vol_window)..=i {
            s += ret[j];
            s2 += ret[j] * ret[j];
        }
        let mean = s / vol_window as f64;
        let var = s2 / vol_window as f64 - mean * mean;
        vol[i] = var.max(0.0).sqrt();
    }

    // Step 3: rolling std of vol
    let total_lookback = vol_window + vov_window - 1;
    for i in (total_lookback - 1)..n {
        let mut s = 0.0f64;
        let mut s2 = 0.0f64;
        let mut count = 0usize;
        for j in (i + 1 - vov_window)..=i {
            if !vol[j].is_nan() {
                s += vol[j];
                s2 += vol[j] * vol[j];
                count += 1;
            }
        }
        if count >= 2 {
            let mean = s / count as f64;
            let var = s2 / count as f64 - mean * mean;
            out[i] = var.max(0.0).sqrt();
        }
    }
    out
}

/// Volatility ratio: fast_vol / slow_vol.
///
/// > 1 → vol expansion (breakout regime)
/// < 1 → vol contraction (mean-reversion regime)
pub fn vol_ratio(close: &[f64], fast_window: usize, slow_window: usize) -> Vec<f64> {
    let n = close.len();
    let mut out = vec![f64::NAN; n];
    if n < slow_window + 1 || fast_window == 0 || slow_window == 0 || fast_window > slow_window {
        return out;
    }

    // Simple returns
    let mut ret = vec![0.0f64; n];
    for i in 1..n {
        ret[i] = if close[i - 1] > 0.0 {
            close[i] / close[i - 1] - 1.0
        } else {
            0.0
        };
    }

    for i in (slow_window - 1)..n {
        // Fast window
        let mut sf = 0.0f64;
        let mut sf2 = 0.0f64;
        for j in (i + 1 - fast_window)..=i {
            sf += ret[j];
            sf2 += ret[j] * ret[j];
        }
        let fm = sf / fast_window as f64;
        let fv = (sf2 / fast_window as f64 - fm * fm).max(0.0).sqrt();

        // Slow window
        let mut ss = 0.0f64;
        let mut ss2 = 0.0f64;
        for j in (i + 1 - slow_window)..=i {
            ss += ret[j];
            ss2 += ret[j] * ret[j];
        }
        let sm = ss / slow_window as f64;
        let sv = (ss2 / slow_window as f64 - sm * sm).max(0.0).sqrt();

        if sv > 1e-20 {
            out[i] = fv / sv;
        }
    }
    out
}

// =====================================================================
//  Cross-Asset Features
// =====================================================================

/// Helper: price → simple returns (first element = 0)
fn to_returns(prices: &[f64]) -> Vec<f64> {
    let n = prices.len();
    let mut ret = vec![0.0f64; n];
    for i in 1..n {
        ret[i] = if prices[i - 1] > 0.0 {
            (prices[i] - prices[i - 1]) / prices[i - 1]
        } else {
            0.0
        };
    }
    ret
}

/// Rolling OLS beta: cov(asset, bench) / var(bench).
///
/// Time-varying beta captures regime shifts (bear market beta expansion).
/// Ref: Ang & Chen (2007)
pub fn rolling_beta(
    returns_asset: &[f64],
    returns_benchmark: &[f64],
    window: usize,
) -> Vec<f64> {
    let n = returns_asset.len();
    let mut out = vec![f64::NAN; n];
    if n < window || window == 0 {
        return out;
    }

    for i in (window - 1)..n {
        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        let mut sxy = 0.0f64;
        let mut sxx = 0.0f64;
        for j in (i + 1 - window)..=i {
            let x = returns_benchmark[j];
            let y = returns_asset[j];
            sx += x;
            sy += y;
            sxy += x * y;
            sxx += x * x;
        }
        let mx = sx / window as f64;
        let var_x = sxx / window as f64 - mx * mx;
        if var_x > 1e-20 {
            let cov_xy = sxy / window as f64 - mx * (sy / window as f64);
            out[i] = cov_xy / var_x;
        }
    }
    out
}

/// Rolling beta from prices (converts to returns internally).
pub fn rolling_beta_from_prices(
    close_asset: &[f64],
    close_benchmark: &[f64],
    window: usize,
) -> Vec<f64> {
    let ret_a = to_returns(close_asset);
    let ret_b = to_returns(close_benchmark);
    rolling_beta(&ret_a, &ret_b, window)
}

/// Rolling Pearson correlation between two return series.
pub fn rolling_correlation(
    returns_a: &[f64],
    returns_b: &[f64],
    window: usize,
) -> Vec<f64> {
    let n = returns_a.len();
    let mut out = vec![f64::NAN; n];
    if n < window || window == 0 {
        return out;
    }

    for i in (window - 1)..n {
        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        let mut sxy = 0.0f64;
        let mut sxx = 0.0f64;
        let mut syy = 0.0f64;
        for j in (i + 1 - window)..=i {
            let x = returns_a[j];
            let y = returns_b[j];
            sx += x;
            sy += y;
            sxy += x * y;
            sxx += x * x;
            syy += y * y;
        }
        let mx = sx / window as f64;
        let my = sy / window as f64;
        let cov = sxy / window as f64 - mx * my;
        let vx = sxx / window as f64 - mx * mx;
        let vy = syy / window as f64 - my * my;
        let denom = (vx * vy).sqrt();
        if denom > 1e-20 {
            out[i] = cov / denom;
        }
    }
    out
}

/// Rolling correlation from prices (converts to returns internally).
pub fn rolling_correlation_from_prices(
    close_a: &[f64],
    close_b: &[f64],
    window: usize,
) -> Vec<f64> {
    let ret_a = to_returns(close_a);
    let ret_b = to_returns(close_b);
    rolling_correlation(&ret_a, &ret_b, window)
}

/// Lead-lag ratio: |corr(A[t], B[t+1])| / |corr(A[t+1], B[t])|.
///
/// Values > 1 indicate A leads B; values < 1 indicate B leads A.
/// Ref: Lo & MacKinlay (1990)
pub fn lead_lag_ratio(
    returns_a: &[f64],
    returns_b: &[f64],
    window: usize,
) -> Vec<f64> {
    let n = returns_a.len();
    let mut out = vec![f64::NAN; n];
    if n < window + 1 || window == 0 {
        return out;
    }

    for i in window..n {
        let mut s_ab_lead = 0.0f64;
        let mut s_ba_lead = 0.0f64;
        let mut count = 0usize;
        for j in (i - window)..i {
            if j + 1 < n {
                s_ab_lead += returns_a[j] * returns_b[j + 1];
                s_ba_lead += returns_b[j] * returns_a[j + 1];
                count += 1;
            }
        }
        if count > 0 && s_ba_lead.abs() > 1e-20 {
            out[i] = (s_ab_lead / s_ba_lead).abs();
        }
    }
    out
}

/// Lead-lag ratio from prices (converts to returns internally).
pub fn lead_lag_ratio_from_prices(
    close_a: &[f64],
    close_b: &[f64],
    window: usize,
) -> Vec<f64> {
    let ret_a = to_returns(close_a);
    let ret_b = to_returns(close_b);
    lead_lag_ratio(&ret_a, &ret_b, window)
}

// =====================================================================
//  Unit Tests
// =====================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f64, b: f64, tol: f64) -> bool {
        if a.is_nan() && b.is_nan() {
            return true;
        }
        (a - b).abs() < tol
    }

    #[test]
    fn test_ofi_basic() {
        // When close == midpoint of (high+low), OFI should be 0
        let h = vec![110.0, 120.0, 115.0, 125.0, 118.0];
        let l = vec![90.0, 100.0, 95.0, 105.0, 98.0];
        let c = vec![100.0, 110.0, 105.0, 115.0, 108.0]; // midpoints
        let v = vec![1000.0; 5];
        let result = ofi(&h, &l, &c, &v, 3);
        assert!(result[0].is_nan());
        assert!(result[1].is_nan());
        // midpoint → raw ≈ 0 for each bar
        assert!(result[2].abs() < 1e-6);
    }

    #[test]
    fn test_ofi_bullish() {
        // Close near high → positive OFI
        let h = vec![110.0, 120.0, 115.0];
        let l = vec![90.0, 100.0, 95.0];
        let c = vec![109.0, 119.0, 114.0]; // near highs
        let v = vec![1000.0; 3];
        let result = ofi(&h, &l, &c, &v, 3);
        assert!(result[2] > 0.0);
    }

    #[test]
    fn test_vpin_basic() {
        let c: Vec<f64> = (0..100).map(|i| 100.0 + (i as f64) * 0.1).collect();
        let v = vec![100.0; 100];
        let result = vpin(&c, &v, 10);
        // Should have some non-NaN values
        let valid: Vec<f64> = result.iter().filter(|x| !x.is_nan()).copied().collect();
        assert!(!valid.is_empty());
        // VPIN should be in [0, 1]
        for &val in &valid {
            assert!(val >= 0.0 && val <= 1.0);
        }
    }

    #[test]
    fn test_trade_imbalance_bounds() {
        let c = vec![100.0, 101.0, 102.0, 101.5, 103.0, 102.0, 104.0];
        let v = vec![100.0; 7];
        let result = trade_imbalance(&c, &v, 3);
        for &val in result.iter().filter(|x| !x.is_nan()) {
            assert!(val >= -1.0 && val <= 1.0, "imbalance out of [-1,1]: {}", val);
        }
    }

    #[test]
    fn test_yang_zhang_vol_positive() {
        let o = vec![100.0, 101.0, 102.0, 101.5, 103.0, 102.5, 104.0, 103.0, 105.0, 104.5];
        let h = vec![101.0, 102.5, 103.0, 102.5, 104.0, 103.5, 105.0, 104.0, 106.0, 105.5];
        let l = vec![99.0, 100.5, 101.0, 101.0, 102.0, 102.0, 103.0, 102.5, 104.0, 104.0];
        let c = vec![100.5, 102.0, 101.5, 102.0, 103.5, 103.0, 104.5, 103.5, 105.5, 105.0];
        let result = yang_zhang_vol(&o, &h, &l, &c, 5);
        // First 5 should be NaN (need window+1 bars)
        for i in 0..5 {
            assert!(result[i].is_nan(), "expected NaN at {}", i);
        }
        // Rest should be non-negative
        for i in 5..10 {
            assert!(!result[i].is_nan());
            assert!(result[i] >= 0.0);
        }
    }

    #[test]
    fn test_vol_of_vol_shape() {
        // Trending prices → some vol, some vol-of-vol
        let c: Vec<f64> = (0..50).map(|i| 100.0 + (i as f64) * 0.5 + (i as f64 * 0.7).sin()).collect();
        let result = vol_of_vol(&c, 10, 10);
        assert_eq!(result.len(), 50);
        // First vol_window + vov_window - 1 should be NaN
        for i in 0..18 {
            assert!(result[i].is_nan());
        }
        // Some later values should be valid
        let valid: Vec<f64> = result[19..].iter().filter(|x| !x.is_nan()).copied().collect();
        assert!(!valid.is_empty());
    }

    #[test]
    fn test_vol_ratio_regime() {
        // Noisy returns → ratio should be finite and positive
        let c: Vec<f64> = (0..100).map(|i| {
            100.0 + (i as f64) * 0.5 + (i as f64 * 0.3).sin() * 2.0
        }).collect();
        let result = vol_ratio(&c, 10, 30);
        let valid: Vec<f64> = result.iter().filter(|x| !x.is_nan()).copied().collect();
        assert!(!valid.is_empty());
        for &val in &valid {
            assert!(val >= 0.0 && val.is_finite(), "vol_ratio should be non-negative finite: {}", val);
        }
    }

    #[test]
    fn test_rolling_beta_self() {
        // Beta of an asset with itself should be ≈ 1.0
        let ret: Vec<f64> = (0..60).map(|i| ((i as f64) * 0.1).sin() * 0.01).collect();
        let result = rolling_beta(&ret, &ret, 20);
        for &val in result[19..].iter() {
            assert!(approx_eq(val, 1.0, 1e-10), "self-beta should be 1.0, got {}", val);
        }
    }

    #[test]
    fn test_rolling_correlation_self() {
        // Correlation of an asset with itself should be 1.0
        let ret: Vec<f64> = (0..50).map(|i| ((i as f64) * 0.3).sin() * 0.02).collect();
        let result = rolling_correlation(&ret, &ret, 20);
        for &val in result[19..].iter() {
            assert!(approx_eq(val, 1.0, 1e-10), "self-corr should be 1.0, got {}", val);
        }
    }

    #[test]
    fn test_rolling_correlation_negative() {
        // Perfectly anti-correlated series
        let ret_a: Vec<f64> = (0..30).map(|i| ((i as f64) * 0.5).sin() * 0.01).collect();
        let ret_b: Vec<f64> = ret_a.iter().map(|x| -x).collect();
        let result = rolling_correlation(&ret_a, &ret_b, 10);
        for &val in result[9..].iter() {
            assert!(approx_eq(val, -1.0, 1e-10), "anti-corr should be -1.0, got {}", val);
        }
    }

    #[test]
    fn test_lead_lag_ratio_shape() {
        let ret_a: Vec<f64> = (0..40).map(|i| ((i as f64) * 0.2).sin() * 0.01).collect();
        let ret_b: Vec<f64> = (0..40).map(|i| ((i as f64) * 0.2 + 0.3).sin() * 0.01).collect();
        let result = lead_lag_ratio(&ret_a, &ret_b, 20);
        assert_eq!(result.len(), 40);
        // First window values should be NaN
        for i in 0..20 {
            assert!(result[i].is_nan());
        }
        // Later values should be non-negative
        for &val in result[20..].iter().filter(|x| !x.is_nan()) {
            assert!(val >= 0.0);
        }
    }

    #[test]
    fn test_from_prices_helpers() {
        let prices = vec![100.0, 102.0, 101.0, 103.0, 105.0];
        let bench = vec![100.0, 101.0, 100.5, 102.0, 103.0];

        let beta = rolling_beta_from_prices(&prices, &bench, 3);
        assert_eq!(beta.len(), 5);

        let corr = rolling_correlation_from_prices(&prices, &bench, 3);
        assert_eq!(corr.len(), 5);

        let ll = lead_lag_ratio_from_prices(&prices, &bench, 3);
        assert_eq!(ll.len(), 5);
    }
}
