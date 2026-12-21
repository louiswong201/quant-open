use super::helpers::{CostParams, PathRecord, Recorder};
use super::indicators;
use super::strategies;

/// Built-in strategies and their parameter names, in kernel argument order.
pub const KERNELS: [(&str, &[&str]); 18] = [
    ("MA", &["short", "long"]),
    ("RSI", &["period", "oversold", "overbought"]),
    ("MACD", &["fast", "slow", "signal"]),
    ("Drift", &["lookback", "drift_threshold", "hold_period"]),
    ("RAMOM", &["mom_period", "vol_period", "entry_z", "exit_z"]),
    ("Turtle", &["entry_period", "exit_period", "atr_period", "atr_mult"]),
    ("Bollinger", &["period", "num_std"]),
    ("Keltner", &["ema_period", "atr_period", "atr_mult"]),
    ("MultiFactor", &["rsi_period", "mom_period", "vol_period", "long_thresh", "short_thresh"]),
    ("VolRegime", &["atr_period", "vol_threshold", "ma_short", "ma_long", "rsi_oversold", "rsi_overbought"]),
    ("MESA", &["fast_limit", "slow_limit"]),
    ("KAMA", &["er_period", "fast_sc", "slow_sc", "atr_mult", "atr_period"]),
    ("Donchian", &["entry_period", "atr_period", "atr_mult"]),
    ("ZScore", &["lookback", "entry_z", "exit_z", "stop_z"]),
    ("MomBreak", &["period", "proximity", "atr_period", "atr_trail"]),
    ("RegimeEMA", &["atr_period", "vol_threshold", "fast_ema", "slow_ema", "trend_ema"]),
    ("DualMom", &["fast_lookback", "slow_lookback"]),
    ("Consensus", &["ma_short", "ma_long", "rsi_period", "mom_lookback", "rsi_oversold", "rsi_overbought", "vote_threshold"]),
];

/// Parameters that the kernels use as bar counts.
fn period_slots(name: &str) -> &'static [usize] {
    match name {
        "MA" => &[0, 1],
        "RSI" => &[0],
        "MACD" => &[0, 1, 2],
        "Drift" => &[0, 2],
        "RAMOM" => &[0, 1],
        "Turtle" => &[0, 1, 2],
        "Bollinger" => &[0],
        "Keltner" => &[0, 1],
        "MultiFactor" => &[0, 1, 2],
        "VolRegime" => &[0, 2, 3],
        "KAMA" => &[0, 1, 2, 4],
        "Donchian" => &[0, 1],
        "ZScore" => &[0],
        "MomBreak" => &[0, 2],
        "RegimeEMA" => &[0, 2, 3, 4],
        "DualMom" => &[0, 1],
        "Consensus" => &[0, 1, 2, 3],
        _ => &[],
    }
}

/// Largest accepted bar count; keeps index arithmetic far from overflow.
const MAX_PERIOD: f64 = 1_000_000.0;

pub fn param_names(name: &str) -> Option<&'static [&'static str]> {
    KERNELS.iter().find(|(n, _)| *n == name).map(|(_, p)| *p)
}

/// Checks the parameter vector of a built-in kernel: exact arity, finite values,
/// and bar-count parameters in [1, MAX_PERIOD].
pub fn check_params(name: &str, params: &[f64]) -> Result<(), String> {
    let names = param_names(name).ok_or_else(|| {
        let known: Vec<&str> = KERNELS.iter().map(|(n, _)| *n).collect();
        format!("unknown strategy '{}'; built-in kernels: {}", name, known.join(", "))
    })?;
    if params.len() != names.len() {
        return Err(format!(
            "{} expects {} params ({}), got {}",
            name, names.len(), names.join(", "), params.len()
        ));
    }
    if let Some(i) = params.iter().position(|v| !v.is_finite()) {
        return Err(format!("{} param '{}' must be finite, got {}", name, names[i], params[i]));
    }
    for &i in period_slots(name) {
        if !(1.0..=MAX_PERIOD).contains(&params[i]) {
            return Err(format!(
                "{} param '{}' is a bar count and must be in [1, {}], got {:?}",
                name, names[i], MAX_PERIOD, params[i]
            ));
        }
    }
    Ok(())
}

/// Runs the coupled kernel and records its per-bar path. The last equity point
/// includes closing any open position, so it equals `1 + ret / 100`.
pub fn eval_kernel_path(
    name: &str,
    params: &[f64],
    c: &[f64], o: &[f64], h: &[f64], l: &[f64],
    cp: &CostParams<'_>,
) -> ((f64, f64, i64), PathRecord) {
    let mut rec = PathRecord::new(c.len());
    let res = eval_kernel(name, params, c, o, h, l, cp, &mut rec);
    rec.close(res.0);
    (res, rec)
}

/// Target position per bar (1 long, -1 short, 0 flat) decided by the coupled
/// kernel under `cp`; `execute_signals(targets, cp)` reproduces `eval_kernel(cp)`.
pub fn generate_targets(
    name: &str,
    params: &[f64],
    c: &[f64], o: &[f64], h: &[f64], l: &[f64],
    cp: &CostParams<'_>,
) -> Vec<i8> {
    eval_kernel_path(name, params, c, o, h, l, cp).1.target
}

/// Dispatch to the correct kernel by strategy name.
pub fn eval_kernel<R: Recorder>(
    name: &str,
    params: &[f64],
    c: &[f64], o: &[f64], h: &[f64], l: &[f64],
    cp: &CostParams<'_>,
    rec: &mut R,
) -> (f64, f64, i64) {
    match name {
        "MA" => {
            let ma_s = indicators::rolling_mean(c, params[0] as usize);
            let ma_l = indicators::rolling_mean(c, params[1] as usize);
            strategies::bt_ma_ls(c, o, h, l, &ma_s, &ma_l, cp, rec)
        }
        "RSI" => {
            let rsi = indicators::rsi_wilder(c, params[0] as usize);
            strategies::bt_rsi_ls(c, o, h, l, &rsi, params[1], params[2], cp, rec)
        }
        "MACD" => {
            let ef = indicators::ema(c, params[0] as usize);
            let es = indicators::ema(c, params[1] as usize);
            strategies::bt_macd_ls(c, o, h, l, &ef, &es, params[2] as usize, cp, rec)
        }
        "Drift" => {
            strategies::bt_drift_ls(c, o, h, l, params[0] as usize, params[1], params[2] as usize, cp, rec)
        }
        "RAMOM" => {
            strategies::bt_ramom_ls(c, o, h, l, params[0] as usize, params[1] as usize, params[2], params[3], cp, rec)
        }
        "Turtle" => {
            strategies::bt_turtle_ls(c, o, h, l, params[0] as usize, params[1] as usize, params[2] as usize, params[3], cp, rec)
        }
        "Bollinger" => {
            strategies::bt_bollinger_ls(c, o, h, l, params[0] as usize, params[1], cp, rec)
        }
        "Keltner" => {
            strategies::bt_keltner_ls(c, o, h, l, params[0] as usize, params[1] as usize, params[2], cp, rec)
        }
        "MultiFactor" => {
            strategies::bt_multifactor_ls(c, o, h, l, params[0] as usize, params[1] as usize, params[2] as usize, params[3], params[4], cp, rec)
        }
        "VolRegime" => {
            let ms = (params[2] as usize).max(2);
            let ml = (params[3] as usize).max(5);
            if ms >= ml { return (0.0, 0.0, 0); }
            strategies::bt_volregime_ls(c, o, h, l, params[0] as usize, params[1], ms, ml, 14, params[4], params[5], cp, rec)
        }
        "MESA" => {
            strategies::bt_mesa_ls(c, o, h, l, params[0], params[1], cp, rec)
        }
        "KAMA" => {
            strategies::bt_kama_ls(c, o, h, l, params[0] as usize, params[1] as usize, params[2] as usize, params[3], params[4] as usize, cp, rec)
        }
        "Donchian" => {
            strategies::bt_donchian_ls(c, o, h, l, params[0] as usize, params[1] as usize, params[2], cp, rec)
        }
        "ZScore" => {
            strategies::bt_zscore_ls(c, o, h, l, params[0] as usize, params[1], params[2], params[3], cp, rec)
        }
        "MomBreak" => {
            strategies::bt_mombreak_ls(c, o, h, l, params[0] as usize, params[1], params[2] as usize, params[3], cp, rec)
        }
        "RegimeEMA" => {
            let fe = (params[2] as usize).max(2);
            let se = (params[3] as usize).max(5);
            if fe >= se { return (0.0, 0.0, 0); }
            strategies::bt_regime_ema_ls(c, o, h, l, (params[0] as usize).max(5), params[1], fe, se, params[4] as usize, cp, rec)
        }
        "DualMom" => {
            let fl = (params[0] as usize).max(2);
            let sl = (params[1] as usize).max(5);
            if fl >= sl { return (0.0, 0.0, 0); }
            strategies::bt_dualmom_ls(c, o, h, l, fl, sl, cp, rec)
        }
        "Consensus" => {
            let ms = (params[0] as usize).min(200).max(2);
            let ml = (params[1] as usize).min(200).max(5);
            if ms >= ml { return (0.0, 0.0, 0); }
            let rp = (params[2] as usize).min(200).max(2);
            let ma_s = indicators::rolling_mean(c, ms);
            let ma_l = indicators::rolling_mean(c, ml);
            let rsi = indicators::rsi_wilder(c, rp);
            strategies::bt_consensus_ls(c, o, h, l, &ma_s, &ma_l, &rsi, params[3] as usize, params[4], params[5], params[6] as i32, cp, rec)
        }
        _ => (0.0, 0.0, 0),
    }
}
