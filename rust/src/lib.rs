mod kernels;
mod indicators;
mod io_accel;
mod rolling;
mod fill_sim;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use numpy::{PyArray1, PyReadonlyArray1};

use kernels::helpers::{CostParams, NoRecord, PathRecord};

// =====================================================================
//  Input validation — bad input raises ValueError instead of panicking
// =====================================================================

type Ohlc<'a> = (&'a [f64], &'a [f64], &'a [f64], &'a [f64]);

fn contiguous<'a, T: numpy::Element>(arr: &'a PyReadonlyArray1<'_, T>, what: &str) -> PyResult<&'a [T]> {
    arr.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{} must be a C-contiguous 1-D array", what)))
}

fn ohlc<'a>(
    c: &'a PyReadonlyArray1<'_, f64>,
    o: &'a PyReadonlyArray1<'_, f64>,
    h: &'a PyReadonlyArray1<'_, f64>,
    l: &'a PyReadonlyArray1<'_, f64>,
) -> PyResult<Ohlc<'a>> {
    let (c, o, h, l) = (contiguous(c, "c")?, contiguous(o, "o")?, contiguous(h, "h")?, contiguous(l, "l")?);
    if o.len() != c.len() || h.len() != c.len() || l.len() != c.len() {
        return Err(PyValueError::new_err(format!(
            "OHLC arrays must have equal lengths, got c={} o={} h={} l={}",
            c.len(), o.len(), h.len(), l.len()
        )));
    }
    Ok((c, o, h, l))
}

#[allow(clippy::too_many_arguments)]
fn cost_params(
    sb: f64, ss: f64, cm: f64, lev: f64, dc: f64,
    dc_short: f64, sl: f64, pfrac: f64, sl_slip: f64,
) -> PyResult<CostParams<'static>> {
    if [sb, ss, cm, lev, dc, dc_short, sl, pfrac, sl_slip].iter().any(|v| v.is_nan()) {
        return Err(PyValueError::new_err("cost parameters must not be NaN"));
    }
    Ok(CostParams { sb, ss, cm, lev, dc, dc_short, sl, pfrac, sl_slip, funding: None })
}

fn attach_funding<'a>(
    mut cp: CostParams<'a>,
    funding: Option<&'a [f64]>,
    n: usize,
) -> PyResult<CostParams<'a>> {
    if let Some(rates) = funding {
        if rates.len() != n {
            return Err(PyValueError::new_err(format!(
                "funding has {} entries, expected one per bar ({})",
                rates.len(), n
            )));
        }
        if rates.iter().any(|v| !v.is_finite()) {
            return Err(PyValueError::new_err("funding rates must be finite"));
        }
        cp.funding = Some(rates);
        cp.dc = 0.0;
    }
    Ok(cp)
}

fn funding_view<'a>(
    funding: &'a Option<PyReadonlyArray1<'a, f64>>,
) -> PyResult<Option<&'a [f64]>> {
    match funding {
        None => Ok(None),
        Some(arr) => Ok(Some(contiguous(arr, "funding")?)),
    }
}

fn kernel_params(name: &str, params: &[f64]) -> PyResult<()> {
    kernels::dispatch::check_params(name, params).map_err(PyValueError::new_err)
}

/// Registered strategy lookup; built-ins also get their parameter vector checked.
fn registered_params(name: &str, params: &[f64]) -> PyResult<()> {
    if kernels::dispatch::param_names(name).is_some() {
        return kernel_params(name, params);
    }
    match kernels::trait_strategy::with_strategy(name, |_| ()) {
        Some(()) => Ok(()),
        None => Err(PyValueError::new_err(format!("unknown strategy '{}'", name))),
    }
}

fn signal_slice<'a>(signals: &'a PyReadonlyArray1<'_, i8>, n: usize) -> PyResult<&'a [i8]> {
    let s = contiguous(signals, "signals")?;
    if s.len() != n {
        return Err(PyValueError::new_err(format!(
            "signals has {} entries, expected one per bar ({})", s.len(), n
        )));
    }
    if s.iter().any(|v| !(-1..=1).contains(v)) {
        return Err(PyValueError::new_err("signals must only contain -1, 0 or 1"));
    }
    Ok(s)
}

// =====================================================================
//  PyO3 bindings — eval_kernel
// =====================================================================

#[pyfunction]
#[pyo3(signature = (name, params, c, o, h, l, sb, ss, cm, lev, dc, *, dc_short=0.0, sl=0.80, pfrac=1.0, sl_slip=0.0, funding=None))]
fn eval_kernel(
    name: &str,
    params: Vec<f64>,
    c: PyReadonlyArray1<f64>,
    o: PyReadonlyArray1<f64>,
    h: PyReadonlyArray1<f64>,
    l: PyReadonlyArray1<f64>,
    sb: f64, ss: f64, cm: f64, lev: f64, dc: f64,
    dc_short: f64, sl: f64, pfrac: f64, sl_slip: f64,
    funding: Option<PyReadonlyArray1<f64>>,
) -> PyResult<(f64, f64, i64)> {
    let (c_s, o_s, h_s, l_s) = ohlc(&c, &o, &h, &l)?;
    let cp = attach_funding(
        cost_params(sb, ss, cm, lev, dc, dc_short, sl, pfrac, sl_slip)?,
        funding_view(&funding)?,
        c_s.len(),
    )?;
    kernel_params(name, &params)?;
    Ok(kernels::dispatch::eval_kernel(name, &params, c_s, o_s, h_s, l_s, &cp, &mut NoRecord))
}

/// Parameter names of a built-in kernel, in kernel argument order.
#[pyfunction]
fn kernel_param_names(name: &str) -> PyResult<Vec<&'static str>> {
    kernels::dispatch::param_names(name)
        .map(|p| p.to_vec())
        .ok_or_else(|| PyValueError::new_err(format!("unknown strategy '{}'", name)))
}

/// Raises ValueError unless `params` is a valid parameter vector for kernel `name`.
#[pyfunction]
fn check_kernel_params(name: &str, params: Vec<f64>) -> PyResult<()> {
    kernel_params(name, &params)
}

// =====================================================================
//  PyO3 bindings — indicator functions
// =====================================================================

#[pyfunction]
fn rust_ema<'py>(py: Python<'py>, arr: PyReadonlyArray1<f64>, span: usize) -> Bound<'py, PyArray1<f64>> {
    let result = kernels::indicators::ema(arr.as_slice().unwrap(), span);
    PyArray1::from_vec_bound(py, result)
}

#[pyfunction]
fn rust_rolling_mean<'py>(py: Python<'py>, arr: PyReadonlyArray1<f64>, w: usize) -> Bound<'py, PyArray1<f64>> {
    let result = kernels::indicators::rolling_mean(arr.as_slice().unwrap(), w);
    PyArray1::from_vec_bound(py, result)
}

#[pyfunction]
fn rust_rolling_std<'py>(py: Python<'py>, arr: PyReadonlyArray1<f64>, w: usize) -> Bound<'py, PyArray1<f64>> {
    let result = kernels::indicators::rolling_std(arr.as_slice().unwrap(), w);
    PyArray1::from_vec_bound(py, result)
}

#[pyfunction]
fn rust_atr<'py>(py: Python<'py>, high: PyReadonlyArray1<f64>, low: PyReadonlyArray1<f64>, close: PyReadonlyArray1<f64>, period: usize) -> Bound<'py, PyArray1<f64>> {
    let result = kernels::indicators::atr(
        high.as_slice().unwrap(), low.as_slice().unwrap(), close.as_slice().unwrap(), period,
    );
    PyArray1::from_vec_bound(py, result)
}

#[pyfunction]
fn rust_rsi<'py>(py: Python<'py>, close: PyReadonlyArray1<f64>, period: usize) -> Bound<'py, PyArray1<f64>> {
    let result = kernels::indicators::rsi_wilder(close.as_slice().unwrap(), period);
    PyArray1::from_vec_bound(py, result)
}

#[pyfunction]
fn rust_cci<'py>(py: Python<'py>, high: PyReadonlyArray1<f64>, low: PyReadonlyArray1<f64>, close: PyReadonlyArray1<f64>, period: usize) -> Bound<'py, PyArray1<f64>> {
    let result = crate::indicators::technical::cci(
        high.as_slice().unwrap(), low.as_slice().unwrap(), close.as_slice().unwrap(), period,
    );
    PyArray1::from_vec_bound(py, result)
}

#[pyfunction]
fn rust_williams_r<'py>(py: Python<'py>, high: PyReadonlyArray1<f64>, low: PyReadonlyArray1<f64>, close: PyReadonlyArray1<f64>, period: usize) -> Bound<'py, PyArray1<f64>> {
    let result = crate::indicators::technical::williams_r(
        high.as_slice().unwrap(), low.as_slice().unwrap(), close.as_slice().unwrap(), period,
    );
    PyArray1::from_vec_bound(py, result)
}

#[pyfunction]
fn rust_stochastic_k<'py>(py: Python<'py>, high: PyReadonlyArray1<f64>, low: PyReadonlyArray1<f64>, close: PyReadonlyArray1<f64>, period: usize) -> Bound<'py, PyArray1<f64>> {
    let result = crate::indicators::technical::stochastic_k(
        high.as_slice().unwrap(), low.as_slice().unwrap(), close.as_slice().unwrap(), period,
    );
    PyArray1::from_vec_bound(py, result)
}

// =====================================================================
//  PyO3 bindings — signal-only + unified execution (Phase 1)
// =====================================================================

/// Target positions of a built-in kernel: i8 array, 1=long, -1=short, 0=flat,
/// decided at each bar's close and held from the next bar's open.
/// Without cost arguments the kernel runs frictionless at 1x with the portfolio
/// stop disabled; pass costs to get the targets of that exact backtest.
#[pyfunction]
#[pyo3(signature = (name, params, c, o, h, l, *, sb=1.0, ss=1.0, cm=0.0, lev=1.0, dc=0.0, dc_short=0.0, sl=f64::INFINITY, pfrac=1.0, sl_slip=0.0, funding=None))]
fn generate_signals<'py>(
    py: Python<'py>,
    name: &str,
    params: Vec<f64>,
    c: PyReadonlyArray1<f64>,
    o: PyReadonlyArray1<f64>,
    h: PyReadonlyArray1<f64>,
    l: PyReadonlyArray1<f64>,
    sb: f64, ss: f64, cm: f64, lev: f64, dc: f64,
    dc_short: f64, sl: f64, pfrac: f64, sl_slip: f64,
    funding: Option<PyReadonlyArray1<f64>>,
) -> PyResult<Bound<'py, PyArray1<i8>>> {
    let (c_s, o_s, h_s, l_s) = ohlc(&c, &o, &h, &l)?;
    let cp = attach_funding(
        cost_params(sb, ss, cm, lev, dc, dc_short, sl, pfrac, sl_slip)?,
        funding_view(&funding)?,
        c_s.len(),
    )?;
    kernel_params(name, &params)?;
    let targets = kernels::dispatch::generate_targets(name, &params, c_s, o_s, h_s, l_s, &cp);
    Ok(PyArray1::from_vec_bound(py, targets))
}

/// Execute a pre-computed signal array through the unified cost model.
/// Returns (return_pct, max_dd_pct, trade_count).
#[pyfunction]
#[pyo3(signature = (signals, c, o, h, l, sb, ss, cm, lev, dc, *, dc_short=0.0, sl=0.80, pfrac=1.0, sl_slip=0.0, funding=None))]
fn execute_signals_py(
    signals: PyReadonlyArray1<i8>,
    c: PyReadonlyArray1<f64>,
    o: PyReadonlyArray1<f64>,
    h: PyReadonlyArray1<f64>,
    l: PyReadonlyArray1<f64>,
    sb: f64, ss: f64, cm: f64, lev: f64, dc: f64,
    dc_short: f64, sl: f64, pfrac: f64, sl_slip: f64,
    funding: Option<PyReadonlyArray1<f64>>,
) -> PyResult<(f64, f64, i64)> {
    let (c_s, o_s, h_s, l_s) = ohlc(&c, &o, &h, &l)?;
    let cp = attach_funding(
        cost_params(sb, ss, cm, lev, dc, dc_short, sl, pfrac, sl_slip)?,
        funding_view(&funding)?,
        c_s.len(),
    )?;
    let sig = signal_slice(&signals, c_s.len())?;
    Ok(kernels::helpers::execute_signals(sig, c_s, o_s, h_s, l_s, &cp, &mut NoRecord))
}

/// Alias of `eval_kernel`, kept for backward compatibility.
#[pyfunction]
#[pyo3(signature = (name, params, c, o, h, l, sb, ss, cm, lev, dc, *, dc_short=0.0, sl=0.80, pfrac=1.0, sl_slip=0.0, funding=None))]
fn eval_unified(
    name: &str,
    params: Vec<f64>,
    c: PyReadonlyArray1<f64>,
    o: PyReadonlyArray1<f64>,
    h: PyReadonlyArray1<f64>,
    l: PyReadonlyArray1<f64>,
    sb: f64, ss: f64, cm: f64, lev: f64, dc: f64,
    dc_short: f64, sl: f64, pfrac: f64, sl_slip: f64,
    funding: Option<PyReadonlyArray1<f64>>,
) -> PyResult<(f64, f64, i64)> {
    eval_kernel(name, params, c, o, h, l, sb, ss, cm, lev, dc, dc_short, sl, pfrac, sl_slip, funding)
}

// =====================================================================
//  PyO3 bindings — fill simulator
// =====================================================================

#[pyfunction]
#[pyo3(signature = (reference_price, order_shares, bar_volume, daily_volatility, participation_rate_cap=0.1, is_buy=true))]
fn rust_market_impact_price(
    reference_price: f64, order_shares: f64, bar_volume: f64,
    daily_volatility: f64, participation_rate_cap: f64, is_buy: bool,
) -> f64 {
    fill_sim::market_impact_price(
        reference_price, order_shares, bar_volume,
        daily_volatility, participation_rate_cap, is_buy,
    )
}

#[pyfunction]
fn rust_compute_fill_price(reference_price: f64, slippage_bps: f64, is_buy: bool) -> f64 {
    fill_sim::compute_fill_price(reference_price, slippage_bps, is_buy)
}

#[pyfunction]
fn rust_limit_fill_probability(limit_price: f64, bar_high: f64, bar_low: f64, is_buy: bool) -> f64 {
    fill_sim::limit_fill_probability(limit_price, bar_high, bar_low, is_buy)
}

#[pyfunction]
fn rust_check_liquidity(order_shares: f64, bar_volume: f64, max_participation_rate: f64) -> f64 {
    fill_sim::check_liquidity(order_shares, bar_volume, max_participation_rate)
}

// =====================================================================
//  PyO3 bindings — rolling buffer
// =====================================================================

#[pyclass]
struct RollingBuffer {
    inner: rolling::RollingOhlcv,
}

#[pymethods]
impl RollingBuffer {
    #[new]
    fn new(capacity: usize) -> Self {
        Self { inner: rolling::RollingOhlcv::new(capacity) }
    }

    fn append(&mut self, o: f64, h: f64, l: f64, c: f64, v: f64) {
        self.inner.append(o, h, l, c, v);
    }

    fn len(&self) -> usize {
        self.inner.len()
    }

    fn latest_close(&self) -> Option<f64> {
        self.inner.latest_close()
    }

    fn to_arrays<'py>(&self, py: Python<'py>) -> (
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    ) {
        let (o, h, l, c, v) = self.inner.to_arrays();
        (
            PyArray1::from_vec_bound(py, o),
            PyArray1::from_vec_bound(py, h),
            PyArray1::from_vec_bound(py, l),
            PyArray1::from_vec_bound(py, c),
            PyArray1::from_vec_bound(py, v),
        )
    }
}

// =====================================================================
//  PyO3 bindings — trait-based strategy system (Phase 1)
// =====================================================================

/// Scan a named strategy over a parameter grid using rayon parallelism.
/// Built-ins are scored with the coupled kernel, i.e. exactly `eval_kernel`.
/// Returns (best_idx, best_score, best_ret, best_dd, best_nt, count).
#[pyfunction]
#[pyo3(signature = (name, param_grid, c, o, h, l, sb, ss, cm, lev, dc, *, dc_short=0.0, sl=0.80, pfrac=1.0, sl_slip=0.0, funding=None))]
fn scan_strategy_py(
    name: &str,
    param_grid: Vec<Vec<f64>>,
    c: PyReadonlyArray1<f64>,
    o: PyReadonlyArray1<f64>,
    h: PyReadonlyArray1<f64>,
    l: PyReadonlyArray1<f64>,
    sb: f64, ss: f64, cm: f64, lev: f64, dc: f64,
    dc_short: f64, sl: f64, pfrac: f64, sl_slip: f64,
    funding: Option<PyReadonlyArray1<f64>>,
) -> PyResult<(usize, f64, f64, f64, i64, usize)> {
    let (c_s, o_s, h_s, l_s) = ohlc(&c, &o, &h, &l)?;
    let cp = attach_funding(
        cost_params(sb, ss, cm, lev, dc, dc_short, sl, pfrac, sl_slip)?,
        funding_view(&funding)?,
        c_s.len(),
    )?;
    for p in &param_grid {
        registered_params(name, p)?;
    }
    let r = kernels::trait_strategy::with_strategy(name, |s| {
        kernels::scan::scan_strategy(s, &param_grid, c_s, o_s, h_s, l_s, &cp)
    })
    .ok_or_else(|| PyValueError::new_err(format!("unknown strategy '{}'", name)))?;
    Ok((r.best_idx, r.best_score, r.best_ret, r.best_dd, r.best_nt, r.count))
}

/// Execute signals with detailed output (equity curve + position array).
/// Returns (equity_array, return_pct, max_dd_pct, trade_count, position_array).
#[pyfunction]
#[pyo3(signature = (signals, c, o, h, l, sb, ss, cm, lev, dc, *, dc_short=0.0, sl=0.80, pfrac=1.0, sl_slip=0.0, funding=None))]
fn execute_signals_detailed_py<'py>(
    py: Python<'py>,
    signals: PyReadonlyArray1<i8>,
    c: PyReadonlyArray1<f64>,
    o: PyReadonlyArray1<f64>,
    h: PyReadonlyArray1<f64>,
    l: PyReadonlyArray1<f64>,
    sb: f64, ss: f64, cm: f64, lev: f64, dc: f64,
    dc_short: f64, sl: f64, pfrac: f64, sl_slip: f64,
    funding: Option<PyReadonlyArray1<f64>>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64, f64, i64, Bound<'py, PyArray1<i32>>)> {
    let (c_s, o_s, h_s, l_s) = ohlc(&c, &o, &h, &l)?;
    let cp = attach_funding(
        cost_params(sb, ss, cm, lev, dc, dc_short, sl, pfrac, sl_slip)?,
        funding_view(&funding)?,
        c_s.len(),
    )?;
    let sig = signal_slice(&signals, c_s.len())?;
    let mut rec = PathRecord::new(c_s.len());
    let (ret, mdd, nt) = kernels::helpers::execute_signals(sig, c_s, o_s, h_s, l_s, &cp, &mut rec);
    rec.close(ret);
    Ok((
        PyArray1::from_vec_bound(py, rec.equity),
        ret,
        mdd,
        nt,
        PyArray1::from_vec_bound(py, rec.position),
    ))
}

/// Target positions for a named strategy via the trait registry (see
/// `generate_signals` for the meaning of the optional cost arguments).
/// Returns numpy array of i8: 1=long, -1=short, 0=flat.
#[pyfunction]
#[pyo3(signature = (name, params, c, o, h, l, *, sb=1.0, ss=1.0, cm=0.0, lev=1.0, dc=0.0, dc_short=0.0, sl=f64::INFINITY, pfrac=1.0, sl_slip=0.0, funding=None))]
fn generate_signals_v2<'py>(
    py: Python<'py>,
    name: &str,
    params: Vec<f64>,
    c: PyReadonlyArray1<f64>,
    o: PyReadonlyArray1<f64>,
    h: PyReadonlyArray1<f64>,
    l: PyReadonlyArray1<f64>,
    sb: f64, ss: f64, cm: f64, lev: f64, dc: f64,
    dc_short: f64, sl: f64, pfrac: f64, sl_slip: f64,
    funding: Option<PyReadonlyArray1<f64>>,
) -> PyResult<Bound<'py, PyArray1<i8>>> {
    let (c_s, o_s, h_s, l_s) = ohlc(&c, &o, &h, &l)?;
    let cp = attach_funding(
        cost_params(sb, ss, cm, lev, dc, dc_short, sl, pfrac, sl_slip)?,
        funding_view(&funding)?,
        c_s.len(),
    )?;
    registered_params(name, &params)?;
    let targets = kernels::trait_strategy::with_strategy(name, |s| {
        s.generate_targets(c_s, o_s, h_s, l_s, &params, &cp)
    })
    .ok_or_else(|| PyValueError::new_err(format!("unknown strategy '{}'", name)))?;
    Ok(PyArray1::from_vec_bound(py, targets))
}

/// List all registered strategy names.
#[pyfunction]
fn list_strategies() -> Vec<String> {
    kernels::trait_strategy::list_names()
}

/// Target position decided at the last bar's close, i.e. what the backtest
/// holds from the next open. Optional costs as in `generate_signals`.
#[pyfunction]
#[pyo3(signature = (name, params, c, o, h, l, *, sb=1.0, ss=1.0, cm=0.0, lev=1.0, dc=0.0, dc_short=0.0, sl=f64::INFINITY, pfrac=1.0, sl_slip=0.0, funding=None))]
fn live_signal(
    name: &str,
    params: Vec<f64>,
    c: PyReadonlyArray1<f64>,
    o: PyReadonlyArray1<f64>,
    h: PyReadonlyArray1<f64>,
    l: PyReadonlyArray1<f64>,
    sb: f64, ss: f64, cm: f64, lev: f64, dc: f64,
    dc_short: f64, sl: f64, pfrac: f64, sl_slip: f64,
    funding: Option<PyReadonlyArray1<f64>>,
) -> PyResult<i8> {
    let (c_s, o_s, h_s, l_s) = ohlc(&c, &o, &h, &l)?;
    let cp = attach_funding(
        cost_params(sb, ss, cm, lev, dc, dc_short, sl, pfrac, sl_slip)?,
        funding_view(&funding)?,
        c_s.len(),
    )?;
    registered_params(name, &params)?;
    kernels::trait_strategy::with_strategy(name, |s| {
        s.generate_targets(c_s, o_s, h_s, l_s, &params, &cp).last().copied().unwrap_or(0)
    })
    .ok_or_else(|| PyValueError::new_err(format!("unknown strategy '{}'", name)))
}

/// One coupled kernel run with its per-bar path.
/// Returns (ret, dd, nt, equity_array, position_array); equity[-1] == 1 + ret/100.
#[pyfunction]
#[pyo3(signature = (name, params, c, o, h, l, sb, ss, cm, lev, dc, *, dc_short=0.0, sl=0.80, pfrac=1.0, sl_slip=0.0, funding=None))]
fn eval_kernel_detailed_py<'py>(
    py: Python<'py>,
    name: &str,
    params: Vec<f64>,
    c: PyReadonlyArray1<f64>,
    o: PyReadonlyArray1<f64>,
    h: PyReadonlyArray1<f64>,
    l: PyReadonlyArray1<f64>,
    sb: f64, ss: f64, cm: f64, lev: f64, dc: f64,
    dc_short: f64, sl: f64, pfrac: f64, sl_slip: f64,
    funding: Option<PyReadonlyArray1<f64>>,
) -> PyResult<(f64, f64, i64, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i32>>)> {
    let (c_s, o_s, h_s, l_s) = ohlc(&c, &o, &h, &l)?;
    let cp = attach_funding(
        cost_params(sb, ss, cm, lev, dc, dc_short, sl, pfrac, sl_slip)?,
        funding_view(&funding)?,
        c_s.len(),
    )?;
    kernel_params(name, &params)?;
    let ((ret, mdd, nt), rec) = kernels::dispatch::eval_kernel_path(name, &params, c_s, o_s, h_s, l_s, &cp);
    Ok((
        ret,
        mdd,
        nt,
        PyArray1::from_vec_bound(py, rec.equity),
        PyArray1::from_vec_bound(py, rec.position),
    ))
}

// =====================================================================
//  PyO3 bindings — alpha factors (Phase 2)
// =====================================================================

// --- Order Flow ---

#[pyfunction]
#[pyo3(signature = (high, low, close, volume, window=20))]
fn rust_ofi<'py>(
    py: Python<'py>,
    high: PyReadonlyArray1<f64>,
    low: PyReadonlyArray1<f64>,
    close: PyReadonlyArray1<f64>,
    volume: PyReadonlyArray1<f64>,
    window: usize,
) -> Bound<'py, PyArray1<f64>> {
    let result = kernels::alpha_factors::ofi(
        high.as_slice().unwrap(), low.as_slice().unwrap(),
        close.as_slice().unwrap(), volume.as_slice().unwrap(), window,
    );
    PyArray1::from_vec_bound(py, result)
}

#[pyfunction]
#[pyo3(signature = (close, volume, n_buckets=50))]
fn rust_vpin<'py>(
    py: Python<'py>,
    close: PyReadonlyArray1<f64>,
    volume: PyReadonlyArray1<f64>,
    n_buckets: usize,
) -> Bound<'py, PyArray1<f64>> {
    let result = kernels::alpha_factors::vpin(
        close.as_slice().unwrap(), volume.as_slice().unwrap(), n_buckets,
    );
    PyArray1::from_vec_bound(py, result)
}

#[pyfunction]
#[pyo3(signature = (close, volume, window=20))]
fn rust_trade_imbalance<'py>(
    py: Python<'py>,
    close: PyReadonlyArray1<f64>,
    volume: PyReadonlyArray1<f64>,
    window: usize,
) -> Bound<'py, PyArray1<f64>> {
    let result = kernels::alpha_factors::trade_imbalance(
        close.as_slice().unwrap(), volume.as_slice().unwrap(), window,
    );
    PyArray1::from_vec_bound(py, result)
}

// --- Volatility ---

#[pyfunction]
#[pyo3(signature = (open, high, low, close, window=20))]
fn rust_yang_zhang_vol<'py>(
    py: Python<'py>,
    open: PyReadonlyArray1<f64>,
    high: PyReadonlyArray1<f64>,
    low: PyReadonlyArray1<f64>,
    close: PyReadonlyArray1<f64>,
    window: usize,
) -> Bound<'py, PyArray1<f64>> {
    let result = kernels::alpha_factors::yang_zhang_vol(
        open.as_slice().unwrap(), high.as_slice().unwrap(),
        low.as_slice().unwrap(), close.as_slice().unwrap(), window,
    );
    PyArray1::from_vec_bound(py, result)
}

#[pyfunction]
#[pyo3(signature = (close, vol_window=20, vov_window=20))]
fn rust_vol_of_vol<'py>(
    py: Python<'py>,
    close: PyReadonlyArray1<f64>,
    vol_window: usize,
    vov_window: usize,
) -> Bound<'py, PyArray1<f64>> {
    let result = kernels::alpha_factors::vol_of_vol(
        close.as_slice().unwrap(), vol_window, vov_window,
    );
    PyArray1::from_vec_bound(py, result)
}

#[pyfunction]
#[pyo3(signature = (close, fast_window=10, slow_window=60))]
fn rust_vol_ratio<'py>(
    py: Python<'py>,
    close: PyReadonlyArray1<f64>,
    fast_window: usize,
    slow_window: usize,
) -> Bound<'py, PyArray1<f64>> {
    let result = kernels::alpha_factors::vol_ratio(
        close.as_slice().unwrap(), fast_window, slow_window,
    );
    PyArray1::from_vec_bound(py, result)
}

// --- Cross-Asset ---

#[pyfunction]
#[pyo3(signature = (close_asset, close_benchmark, window=60))]
fn rust_rolling_beta<'py>(
    py: Python<'py>,
    close_asset: PyReadonlyArray1<f64>,
    close_benchmark: PyReadonlyArray1<f64>,
    window: usize,
) -> Bound<'py, PyArray1<f64>> {
    let result = kernels::alpha_factors::rolling_beta_from_prices(
        close_asset.as_slice().unwrap(), close_benchmark.as_slice().unwrap(), window,
    );
    PyArray1::from_vec_bound(py, result)
}

#[pyfunction]
#[pyo3(signature = (close_a, close_b, window=30))]
fn rust_rolling_correlation<'py>(
    py: Python<'py>,
    close_a: PyReadonlyArray1<f64>,
    close_b: PyReadonlyArray1<f64>,
    window: usize,
) -> Bound<'py, PyArray1<f64>> {
    let result = kernels::alpha_factors::rolling_correlation_from_prices(
        close_a.as_slice().unwrap(), close_b.as_slice().unwrap(), window,
    );
    PyArray1::from_vec_bound(py, result)
}

#[pyfunction]
#[pyo3(signature = (close_a, close_b, window=30))]
fn rust_lead_lag_ratio<'py>(
    py: Python<'py>,
    close_a: PyReadonlyArray1<f64>,
    close_b: PyReadonlyArray1<f64>,
    window: usize,
) -> Bound<'py, PyArray1<f64>> {
    let result = kernels::alpha_factors::lead_lag_ratio_from_prices(
        close_a.as_slice().unwrap(), close_b.as_slice().unwrap(), window,
    );
    PyArray1::from_vec_bound(py, result)
}

// =====================================================================
//  PyO3 bindings — sparse precomputation (Phase A2)
// =====================================================================

use numpy::PyArray2;

#[pyfunction]
fn rust_sparse_ma<'py>(py: Python<'py>, close: PyReadonlyArray1<f64>, windows: Vec<usize>) -> Bound<'py, PyArray2<f64>> {
    let result = kernels::indicators::sparse_ma(close.as_slice().unwrap(), &windows);
    let rows = result.len();
    let cols = if rows > 0 { result[0].len() } else { 0 };
    let flat: Vec<f64> = result.into_iter().flat_map(|r| r).collect();
    PyArray2::from_vec2_bound(py, &flat.chunks(cols).map(|c| c.to_vec()).collect::<Vec<_>>()).unwrap()
}

#[pyfunction]
fn rust_sparse_ema<'py>(py: Python<'py>, close: PyReadonlyArray1<f64>, windows: Vec<usize>) -> Bound<'py, PyArray2<f64>> {
    let result = kernels::indicators::sparse_ema(close.as_slice().unwrap(), &windows);
    let rows = result.len();
    let cols = if rows > 0 { result[0].len() } else { 0 };
    let flat: Vec<f64> = result.into_iter().flat_map(|r| r).collect();
    PyArray2::from_vec2_bound(py, &flat.chunks(cols).map(|c| c.to_vec()).collect::<Vec<_>>()).unwrap()
}

#[pyfunction]
fn rust_sparse_rsi<'py>(py: Python<'py>, close: PyReadonlyArray1<f64>, windows: Vec<usize>) -> Bound<'py, PyArray2<f64>> {
    let result = kernels::indicators::sparse_rsi(close.as_slice().unwrap(), &windows);
    let rows = result.len();
    let cols = if rows > 0 { result[0].len() } else { 0 };
    let flat: Vec<f64> = result.into_iter().flat_map(|r| r).collect();
    PyArray2::from_vec2_bound(py, &flat.chunks(cols).map(|c| c.to_vec()).collect::<Vec<_>>()).unwrap()
}

#[pyfunction]
fn rust_sparse_rolling_max<'py>(py: Python<'py>, arr: PyReadonlyArray1<f64>, windows: Vec<usize>) -> Bound<'py, PyArray2<f64>> {
    let result = kernels::indicators::sparse_rolling_max(arr.as_slice().unwrap(), &windows);
    let rows = result.len();
    let cols = if rows > 0 { result[0].len() } else { 0 };
    let flat: Vec<f64> = result.into_iter().flat_map(|r| r).collect();
    PyArray2::from_vec2_bound(py, &flat.chunks(cols).map(|c| c.to_vec()).collect::<Vec<_>>()).unwrap()
}

#[pyfunction]
fn rust_sparse_rolling_min<'py>(py: Python<'py>, arr: PyReadonlyArray1<f64>, windows: Vec<usize>) -> Bound<'py, PyArray2<f64>> {
    let result = kernels::indicators::sparse_rolling_min(arr.as_slice().unwrap(), &windows);
    let rows = result.len();
    let cols = if rows > 0 { result[0].len() } else { 0 };
    let flat: Vec<f64> = result.into_iter().flat_map(|r| r).collect();
    PyArray2::from_vec2_bound(py, &flat.chunks(cols).map(|c| c.to_vec()).collect::<Vec<_>>()).unwrap()
}

#[pyfunction]
fn rust_sparse_rolling_std<'py>(py: Python<'py>, close: PyReadonlyArray1<f64>, windows: Vec<usize>) -> Bound<'py, PyArray2<f64>> {
    let result = kernels::indicators::sparse_rolling_std(close.as_slice().unwrap(), &windows);
    let rows = result.len();
    let cols = if rows > 0 { result[0].len() } else { 0 };
    let flat: Vec<f64> = result.into_iter().flat_map(|r| r).collect();
    PyArray2::from_vec2_bound(py, &flat.chunks(cols).map(|c| c.to_vec()).collect::<Vec<_>>()).unwrap()
}

#[pyfunction]
fn rust_sparse_rolling_vol<'py>(py: Python<'py>, close: PyReadonlyArray1<f64>, windows: Vec<usize>) -> Bound<'py, PyArray2<f64>> {
    let result = kernels::indicators::sparse_rolling_vol(close.as_slice().unwrap(), &windows);
    let rows = result.len();
    let cols = if rows > 0 { result[0].len() } else { 0 };
    let flat: Vec<f64> = result.into_iter().flat_map(|r| r).collect();
    PyArray2::from_vec2_bound(py, &flat.chunks(cols).map(|c| c.to_vec()).collect::<Vec<_>>()).unwrap()
}

// =====================================================================
//  PyO3 bindings — perturbation + fusion (Phase A3, A5)
// =====================================================================

#[pyfunction]
fn rust_perturb_ohlc<'py>(
    py: Python<'py>,
    close: PyReadonlyArray1<f64>, open: PyReadonlyArray1<f64>,
    high: PyReadonlyArray1<f64>, low: PyReadonlyArray1<f64>,
    noise_std: f64, seed: u64,
) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>) {
    let (c, o, h, l) = kernels::perturbation::perturb_ohlc(
        close.as_slice().unwrap(), open.as_slice().unwrap(),
        high.as_slice().unwrap(), low.as_slice().unwrap(), noise_std, seed,
    );
    (PyArray1::from_vec_bound(py, c), PyArray1::from_vec_bound(py, o),
     PyArray1::from_vec_bound(py, h), PyArray1::from_vec_bound(py, l))
}

#[pyfunction]
fn rust_shuffle_ohlc<'py>(
    py: Python<'py>,
    close: PyReadonlyArray1<f64>, open: PyReadonlyArray1<f64>,
    high: PyReadonlyArray1<f64>, low: PyReadonlyArray1<f64>,
    seed: u64,
) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>) {
    let (c, o, h, l) = kernels::perturbation::shuffle_ohlc(
        close.as_slice().unwrap(), open.as_slice().unwrap(),
        high.as_slice().unwrap(), low.as_slice().unwrap(), seed,
    );
    (PyArray1::from_vec_bound(py, c), PyArray1::from_vec_bound(py, o),
     PyArray1::from_vec_bound(py, h), PyArray1::from_vec_bound(py, l))
}

#[pyfunction]
fn rust_block_bootstrap<'py>(
    py: Python<'py>,
    close: PyReadonlyArray1<f64>, open: PyReadonlyArray1<f64>,
    high: PyReadonlyArray1<f64>, low: PyReadonlyArray1<f64>,
    block_size: usize, seed: u64,
) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>) {
    let (c, o, h, l) = kernels::perturbation::block_bootstrap_ohlc(
        close.as_slice().unwrap(), open.as_slice().unwrap(),
        high.as_slice().unwrap(), low.as_slice().unwrap(), block_size, seed,
    );
    (PyArray1::from_vec_bound(py, c), PyArray1::from_vec_bound(py, o),
     PyArray1::from_vec_bound(py, h), PyArray1::from_vec_bound(py, l))
}

#[pyfunction]
fn rust_fuse_trend_filter<'py>(
    py: Python<'py>,
    trend: PyReadonlyArray1<i8>,
    entry: PyReadonlyArray1<i8>,
) -> Bound<'py, PyArray1<i8>> {
    let result = kernels::perturbation::fuse_trend_filter(
        trend.as_slice().unwrap(), entry.as_slice().unwrap(),
    );
    PyArray1::from_vec_bound(py, result)
}

// =====================================================================
//  PyO3 bindings — additional indicators (Phase A4)
// =====================================================================

#[pyfunction]
fn rust_adx<'py>(py: Python<'py>, high: PyReadonlyArray1<f64>, low: PyReadonlyArray1<f64>, close: PyReadonlyArray1<f64>, period: usize) -> Bound<'py, PyArray1<f64>> {
    let result = kernels::indicators::adx(
        high.as_slice().unwrap(), low.as_slice().unwrap(), close.as_slice().unwrap(), period,
    );
    PyArray1::from_vec_bound(py, result)
}

#[pyfunction]
fn rust_macd<'py>(
    py: Python<'py>, close: PyReadonlyArray1<f64>,
    fast: usize, slow: usize, signal: usize,
) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>) {
    let (m, s, h) = kernels::indicators::macd(close.as_slice().unwrap(), fast, slow, signal);
    (PyArray1::from_vec_bound(py, m), PyArray1::from_vec_bound(py, s), PyArray1::from_vec_bound(py, h))
}

// =====================================================================
//  PyO3 module definition
// =====================================================================

#[pymodule]
fn quant_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Initialize trait registry with all 18 built-in strategies
    kernels::trait_strategy::register_builtins();

    // Existing bindings (backward compatible)
    m.add_function(wrap_pyfunction!(eval_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(kernel_param_names, m)?)?;
    m.add_function(wrap_pyfunction!(check_kernel_params, m)?)?;
    m.add_function(wrap_pyfunction!(generate_signals, m)?)?;
    m.add_function(wrap_pyfunction!(execute_signals_py, m)?)?;
    m.add_function(wrap_pyfunction!(eval_unified, m)?)?;
    m.add_function(wrap_pyfunction!(rust_ema, m)?)?;
    m.add_function(wrap_pyfunction!(rust_rolling_mean, m)?)?;
    m.add_function(wrap_pyfunction!(rust_rolling_std, m)?)?;
    m.add_function(wrap_pyfunction!(rust_atr, m)?)?;
    m.add_function(wrap_pyfunction!(rust_rsi, m)?)?;
    m.add_function(wrap_pyfunction!(rust_cci, m)?)?;
    m.add_function(wrap_pyfunction!(rust_williams_r, m)?)?;
    m.add_function(wrap_pyfunction!(rust_stochastic_k, m)?)?;
    m.add_function(wrap_pyfunction!(rust_market_impact_price, m)?)?;
    m.add_function(wrap_pyfunction!(rust_compute_fill_price, m)?)?;
    m.add_function(wrap_pyfunction!(rust_limit_fill_probability, m)?)?;
    m.add_function(wrap_pyfunction!(rust_check_liquidity, m)?)?;
    m.add_class::<RollingBuffer>()?;

    // New trait-based bindings
    m.add_function(wrap_pyfunction!(scan_strategy_py, m)?)?;
    m.add_function(wrap_pyfunction!(execute_signals_detailed_py, m)?)?;
    m.add_function(wrap_pyfunction!(generate_signals_v2, m)?)?;
    m.add_function(wrap_pyfunction!(list_strategies, m)?)?;
    m.add_function(wrap_pyfunction!(live_signal, m)?)?;

    // Fused eval_kernel_detailed (Phase A1 — Numba下线)
    m.add_function(wrap_pyfunction!(eval_kernel_detailed_py, m)?)?;

    // Alpha factor bindings (Phase 2)
    m.add_function(wrap_pyfunction!(rust_ofi, m)?)?;
    m.add_function(wrap_pyfunction!(rust_vpin, m)?)?;
    m.add_function(wrap_pyfunction!(rust_trade_imbalance, m)?)?;
    m.add_function(wrap_pyfunction!(rust_yang_zhang_vol, m)?)?;
    m.add_function(wrap_pyfunction!(rust_vol_of_vol, m)?)?;
    m.add_function(wrap_pyfunction!(rust_vol_ratio, m)?)?;
    m.add_function(wrap_pyfunction!(rust_rolling_beta, m)?)?;
    m.add_function(wrap_pyfunction!(rust_rolling_correlation, m)?)?;
    m.add_function(wrap_pyfunction!(rust_lead_lag_ratio, m)?)?;

    // Sparse precomputation (Phase A2)
    m.add_function(wrap_pyfunction!(rust_sparse_ma, m)?)?;
    m.add_function(wrap_pyfunction!(rust_sparse_ema, m)?)?;
    m.add_function(wrap_pyfunction!(rust_sparse_rsi, m)?)?;
    m.add_function(wrap_pyfunction!(rust_sparse_rolling_max, m)?)?;
    m.add_function(wrap_pyfunction!(rust_sparse_rolling_min, m)?)?;
    m.add_function(wrap_pyfunction!(rust_sparse_rolling_std, m)?)?;
    m.add_function(wrap_pyfunction!(rust_sparse_rolling_vol, m)?)?;

    // Perturbation + fusion (Phase A3, A5)
    m.add_function(wrap_pyfunction!(rust_perturb_ohlc, m)?)?;
    m.add_function(wrap_pyfunction!(rust_shuffle_ohlc, m)?)?;
    m.add_function(wrap_pyfunction!(rust_block_bootstrap, m)?)?;
    m.add_function(wrap_pyfunction!(rust_fuse_trend_filter, m)?)?;

    // Additional indicators (Phase A4)
    m.add_function(wrap_pyfunction!(rust_adx, m)?)?;
    m.add_function(wrap_pyfunction!(rust_macd, m)?)?;
    Ok(())
}
