use super::helpers::{CostParams, execute_signals, execute_signals_detailed};
use super::indicators;
use super::strategies;

/// Generate signal-only array for a strategy (no execution, no cost model).
///
/// Returns Vec<i8> where each element is the target position: 1=long, -1=short, 0=flat.
pub fn generate_signals(
    name: &str,
    params: &[f64],
    c: &[f64],
    o: &[f64],
    h: &[f64],
    l: &[f64],
) -> Vec<i8> {
    match name {
        "MA" => {
            let ma_s = indicators::rolling_mean(c, params[0] as usize);
            let ma_l = indicators::rolling_mean(c, params[1] as usize);
            strategies::signal_ma(c, &ma_s, &ma_l)
        }
        "RSI" => {
            let rsi = indicators::rsi_wilder(c, params[0] as usize);
            strategies::signal_rsi(&rsi, params[1], params[2])
        }
        "MACD" => {
            let ef = indicators::ema(c, params[0] as usize);
            let es = indicators::ema(c, params[1] as usize);
            let n = c.len();
            let mut ml = vec![0.0; n];
            for i in 0..n { ml[i] = ef[i] - es[i]; }
            strategies::signal_macd(&ml, params[2] as usize)
        }
        "ZScore" => {
            strategies::signal_zscore(c, params[0] as usize, params[1], params[2])
        }
        "Drift" => {
            strategies::signal_drift(c, params[0] as usize, params[1], params[2] as usize)
        }
        "RAMOM" => {
            strategies::signal_ramom(c, params[0] as usize, params[1] as usize, params[2], params[3])
        }
        "Bollinger" => {
            let ma = indicators::rolling_mean(c, params[0] as usize);
            let sd = indicators::rolling_std(c, params[0] as usize);
            strategies::signal_bollinger(c, &ma, &sd, params[1], params[0] as usize)
        }
        "Keltner" => {
            let ea = indicators::ema(c, params[0] as usize);
            let aa = indicators::atr(h, l, c, params[1] as usize);
            let start = (params[0] as usize).max(params[1] as usize);
            strategies::signal_keltner(c, &ea, &aa, params[2], start)
        }
        "DualMom" => {
            let fl = (params[0] as usize).max(2);
            let sl = (params[1] as usize).max(5);
            if fl >= sl { return vec![0i8; c.len()]; }
            strategies::signal_dualmom(c, fl, sl)
        }
        "MESA" => {
            let (mama, fama) = indicators::compute_mama_fama(c, params[0], params[1]);
            strategies::signal_mesa(&mama, &fama)
        }
        "Turtle" => {
            strategies::signal_turtle(c, h, l, params[0] as usize, params[1] as usize)
        }
        "MultiFactor" => {
            let rsi = indicators::rsi_wilder(c, params[0] as usize);
            strategies::signal_multifactor(c, &rsi, params[1] as usize, params[2] as usize, params[3], params[4])
        }
        "VolRegime" => {
            let ms = (params[2] as usize).max(2);
            let ml = (params[3] as usize).max(5);
            if ms >= ml { return vec![0i8; c.len()]; }
            let aa = indicators::atr(h, l, c, params[0] as usize);
            let ra = indicators::rsi_wilder(c, 14);
            let ms_a = indicators::rolling_mean(c, ms);
            let ml_a = indicators::rolling_mean(c, ml);
            let start = (params[0] as usize).max(15).max(ml);
            strategies::signal_volregime(c, &aa, &ra, &ms_a, &ml_a, params[1], params[4], params[5], start)
        }
        "KAMA" => {
            let kama = indicators::compute_kama(c, params[0] as usize, params[1] as usize, params[2] as usize);
            let av = indicators::atr(h, l, c, params[4] as usize);
            let start = (params[0] as usize + 2).max(params[4] as usize);
            strategies::signal_kama(c, &kama, &av, params[3], start)
        }
        "Donchian" => {
            let av = indicators::atr(h, l, c, params[1] as usize);
            strategies::signal_donchian(c, h, l, &av, params[0] as usize, params[1] as usize, params[2])
        }
        "MomBreak" => {
            strategies::signal_mombreak(c, h, l, params[0] as usize, params[1])
        }
        "RegimeEMA" => {
            let fe = (params[2] as usize).max(2);
            let se = (params[3] as usize).max(5);
            if fe >= se { return vec![0i8; c.len()]; }
            let av = indicators::atr(h, l, c, (params[0] as usize).max(5));
            let ef = indicators::ema(c, fe);
            let es = indicators::ema(c, se);
            let et = indicators::ema(c, params[4] as usize);
            let start = (params[0] as usize).max(se).max(params[4] as usize);
            strategies::signal_regime_ema(c, &av, &ef, &es, &et, params[1], start)
        }
        "Consensus" => {
            let ms = (params[0] as usize).min(200).max(2);
            let ml = (params[1] as usize).min(200).max(5);
            if ms >= ml { return vec![0i8; c.len()]; }
            let rp = (params[2] as usize).min(200).max(2);
            let ma_s = indicators::rolling_mean(c, ms);
            let ma_l = indicators::rolling_mean(c, ml);
            let rsi = indicators::rsi_wilder(c, rp);
            strategies::signal_consensus(c, &ma_s, &ma_l, &rsi, params[3] as usize, params[4], params[5], params[6] as i32)
        }
        _ => vec![0i8; c.len()], // Unsupported: return flat
    }
}

/// Generate signals then execute through unified cost model.
/// Uses the ORIGINAL coupled bt_*_ls for maximum performance — these are
/// already the fastest single-pass implementations.
/// For signal inspection, use generate_signals() + execute_signals() separately.
pub fn eval_unified(
    name: &str,
    params: &[f64],
    c: &[f64], o: &[f64], h: &[f64], l: &[f64],
    cp: &CostParams,
) -> (f64, f64, i64) {
    // Delegate to the original coupled kernel for performance.
    // This ensures eval_unified() is as fast as eval_kernel().
    eval_kernel(name, params, c, o, h, l, cp)
}

/// Dispatch to the correct kernel by strategy name.
pub fn eval_kernel(
    name: &str,
    params: &[f64],
    c: &[f64], o: &[f64], h: &[f64], l: &[f64],
    cp: &CostParams,
) -> (f64, f64, i64) {
    match name {
        "MA" => {
            let ma_s = indicators::rolling_mean(c, params[0] as usize);
            let ma_l = indicators::rolling_mean(c, params[1] as usize);
            strategies::bt_ma_ls(c, o, h, l, &ma_s, &ma_l, cp)
        }
        "RSI" => {
            let rsi = indicators::rsi_wilder(c, params[0] as usize);
            strategies::bt_rsi_ls(c, o, h, l, &rsi, params[1], params[2], cp)
        }
        "MACD" => {
            let ef = indicators::ema(c, params[0] as usize);
            let es = indicators::ema(c, params[1] as usize);
            strategies::bt_macd_ls(c, o, h, l, &ef, &es, params[2] as usize, cp)
        }
        "Drift" => {
            strategies::bt_drift_ls(c, o, h, l, params[0] as usize, params[1], params[2] as usize, cp)
        }
        "RAMOM" => {
            strategies::bt_ramom_ls(c, o, h, l, params[0] as usize, params[1] as usize, params[2], params[3], cp)
        }
        "Turtle" => {
            strategies::bt_turtle_ls(c, o, h, l, params[0] as usize, params[1] as usize, params[2] as usize, params[3], cp)
        }
        "Bollinger" => {
            strategies::bt_bollinger_ls(c, o, h, l, params[0] as usize, params[1], cp)
        }
        "Keltner" => {
            strategies::bt_keltner_ls(c, o, h, l, params[0] as usize, params[1] as usize, params[2], cp)
        }
        "MultiFactor" => {
            strategies::bt_multifactor_ls(c, o, h, l, params[0] as usize, params[1] as usize, params[2] as usize, params[3], params[4], cp)
        }
        "VolRegime" => {
            let ms = (params[2] as usize).max(2);
            let ml = (params[3] as usize).max(5);
            if ms >= ml { return (0.0, 0.0, 0); }
            strategies::bt_volregime_ls(c, o, h, l, params[0] as usize, params[1], ms, ml, 14, params[4], params[5], cp)
        }
        "MESA" => {
            strategies::bt_mesa_ls(c, o, h, l, params[0], params[1], cp)
        }
        "KAMA" => {
            strategies::bt_kama_ls(c, o, h, l, params[0] as usize, params[1] as usize, params[2] as usize, params[3], params[4] as usize, cp)
        }
        "Donchian" => {
            strategies::bt_donchian_ls(c, o, h, l, params[0] as usize, params[1] as usize, params[2], cp)
        }
        "ZScore" => {
            strategies::bt_zscore_ls(c, o, h, l, params[0] as usize, params[1], params[2], params[3], cp)
        }
        "MomBreak" => {
            strategies::bt_mombreak_ls(c, o, h, l, params[0] as usize, params[1], params[2] as usize, params[3], cp)
        }
        "RegimeEMA" => {
            let fe = (params[2] as usize).max(2);
            let se = (params[3] as usize).max(5);
            if fe >= se { return (0.0, 0.0, 0); }
            strategies::bt_regime_ema_ls(c, o, h, l, (params[0] as usize).max(5), params[1], fe, se, params[4] as usize, cp)
        }
        "DualMom" => {
            let fl = (params[0] as usize).max(2);
            let sl = (params[1] as usize).max(5);
            if fl >= sl { return (0.0, 0.0, 0); }
            strategies::bt_dualmom_ls(c, o, h, l, fl, sl, cp)
        }
        "Consensus" => {
            let ms = (params[0] as usize).min(200).max(2);
            let ml = (params[1] as usize).min(200).max(5);
            if ms >= ml { return (0.0, 0.0, 0); }
            let rp = (params[2] as usize).min(200).max(2);
            let ma_s = indicators::rolling_mean(c, ms);
            let ma_l = indicators::rolling_mean(c, ml);
            let rsi = indicators::rsi_wilder(c, rp);
            strategies::bt_consensus_ls(c, o, h, l, &ma_s, &ma_l, &rsi, params[3] as usize, params[4], params[5], params[6] as i32, cp)
        }
        _ => (0.0, 0.0, 0),
    }
}
