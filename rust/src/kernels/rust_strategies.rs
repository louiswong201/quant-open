//! Built-in Rust strategies — thin wrappers around existing signal_* functions.
//!
//! Each struct implements `Strategy` trait by delegating to the existing
//! signal generation functions in `strategies.rs`.  No logic is duplicated.

use super::indicators;
use super::strategies;
use super::trait_strategy::Strategy;

// ── MA ──────────────────────────────────────────────────────────────

pub struct MaStrategy;

impl Strategy for MaStrategy {
    fn name(&self) -> &str { "MA" }
    fn generate_signals(&self, c: &[f64], o: &[f64], h: &[f64], l: &[f64], params: &[f64]) -> Vec<i8> {
        let ma_s = indicators::rolling_mean(c, params[0] as usize);
        let ma_l = indicators::rolling_mean(c, params[1] as usize);
        strategies::signal_ma(c, &ma_s, &ma_l)
    }
}

// ── RSI ─────────────────────────────────────────────────────────────

pub struct RsiStrategy;

impl Strategy for RsiStrategy {
    fn name(&self) -> &str { "RSI" }
    fn generate_signals(&self, c: &[f64], _o: &[f64], _h: &[f64], _l: &[f64], params: &[f64]) -> Vec<i8> {
        let rsi = indicators::rsi_wilder(c, params[0] as usize);
        strategies::signal_rsi(&rsi, params[1], params[2])
    }
}

// ── MACD ────────────────────────────────────────────────────────────

pub struct MacdStrategy;

impl Strategy for MacdStrategy {
    fn name(&self) -> &str { "MACD" }
    fn generate_signals(&self, c: &[f64], _o: &[f64], _h: &[f64], _l: &[f64], params: &[f64]) -> Vec<i8> {
        let ef = indicators::ema(c, params[0] as usize);
        let es = indicators::ema(c, params[1] as usize);
        let n = c.len();
        let mut ml = vec![0.0; n];
        for i in 0..n { ml[i] = ef[i] - es[i]; }
        strategies::signal_macd(&ml, params[2] as usize)
    }
}

// ── Drift ───────────────────────────────────────────────────────────

pub struct DriftStrategy;

impl Strategy for DriftStrategy {
    fn name(&self) -> &str { "Drift" }
    fn generate_signals(&self, c: &[f64], _o: &[f64], _h: &[f64], _l: &[f64], params: &[f64]) -> Vec<i8> {
        strategies::signal_drift(c, params[0] as usize, params[1], params[2] as usize)
    }
}

// ── RAMOM ───────────────────────────────────────────────────────────

pub struct RamomStrategy;

impl Strategy for RamomStrategy {
    fn name(&self) -> &str { "RAMOM" }
    fn generate_signals(&self, c: &[f64], _o: &[f64], _h: &[f64], _l: &[f64], params: &[f64]) -> Vec<i8> {
        strategies::signal_ramom(c, params[0] as usize, params[1] as usize, params[2], params[3])
    }
}

// ── Turtle ──────────────────────────────────────────────────────────

pub struct TurtleStrategy;

impl Strategy for TurtleStrategy {
    fn name(&self) -> &str { "Turtle" }
    fn generate_signals(&self, c: &[f64], _o: &[f64], h: &[f64], l: &[f64], params: &[f64]) -> Vec<i8> {
        strategies::signal_turtle(c, h, l, params[0] as usize, params[1] as usize)
    }
}

// ── Bollinger ───────────────────────────────────────────────────────

pub struct BollingerStrategy;

impl Strategy for BollingerStrategy {
    fn name(&self) -> &str { "Bollinger" }
    fn generate_signals(&self, c: &[f64], _o: &[f64], _h: &[f64], _l: &[f64], params: &[f64]) -> Vec<i8> {
        let period = params[0] as usize;
        let ma = indicators::rolling_mean(c, period);
        let sd = indicators::rolling_std(c, period);
        strategies::signal_bollinger(c, &ma, &sd, params[1], period)
    }
}

// ── Keltner ─────────────────────────────────────────────────────────

pub struct KeltnerStrategy;

impl Strategy for KeltnerStrategy {
    fn name(&self) -> &str { "Keltner" }
    fn generate_signals(&self, c: &[f64], _o: &[f64], h: &[f64], l: &[f64], params: &[f64]) -> Vec<i8> {
        let ea = indicators::ema(c, params[0] as usize);
        let aa = indicators::atr(h, l, c, params[1] as usize);
        let start = (params[0] as usize).max(params[1] as usize);
        strategies::signal_keltner(c, &ea, &aa, params[2], start)
    }
}

// ── MultiFactor ─────────────────────────────────────────────────────

pub struct MultifactorStrategy;

impl Strategy for MultifactorStrategy {
    fn name(&self) -> &str { "MultiFactor" }
    fn generate_signals(&self, c: &[f64], _o: &[f64], _h: &[f64], _l: &[f64], params: &[f64]) -> Vec<i8> {
        let rsi = indicators::rsi_wilder(c, params[0] as usize);
        strategies::signal_multifactor(c, &rsi, params[1] as usize, params[2] as usize, params[3], params[4])
    }
}

// ── VolRegime ───────────────────────────────────────────────────────

pub struct VolregimeStrategy;

impl Strategy for VolregimeStrategy {
    fn name(&self) -> &str { "VolRegime" }
    fn generate_signals(&self, c: &[f64], _o: &[f64], h: &[f64], l: &[f64], params: &[f64]) -> Vec<i8> {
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
}

// ── MESA ────────────────────────────────────────────────────────────

pub struct MesaStrategy;

impl Strategy for MesaStrategy {
    fn name(&self) -> &str { "MESA" }
    fn generate_signals(&self, c: &[f64], _o: &[f64], _h: &[f64], _l: &[f64], params: &[f64]) -> Vec<i8> {
        let (mama, fama) = indicators::compute_mama_fama(c, params[0], params[1]);
        strategies::signal_mesa(&mama, &fama)
    }
}

// ── KAMA ────────────────────────────────────────────────────────────

pub struct KamaStrategy;

impl Strategy for KamaStrategy {
    fn name(&self) -> &str { "KAMA" }
    fn generate_signals(&self, c: &[f64], _o: &[f64], h: &[f64], l: &[f64], params: &[f64]) -> Vec<i8> {
        let kama = indicators::compute_kama(c, params[0] as usize, params[1] as usize, params[2] as usize);
        let av = indicators::atr(h, l, c, params[4] as usize);
        let start = (params[0] as usize + 2).max(params[4] as usize);
        strategies::signal_kama(c, &kama, &av, params[3], start)
    }
}

// ── Donchian ────────────────────────────────────────────────────────

pub struct DonchianStrategy;

impl Strategy for DonchianStrategy {
    fn name(&self) -> &str { "Donchian" }
    fn generate_signals(&self, c: &[f64], _o: &[f64], h: &[f64], l: &[f64], params: &[f64]) -> Vec<i8> {
        let av = indicators::atr(h, l, c, params[1] as usize);
        strategies::signal_donchian(c, h, l, &av, params[0] as usize, params[1] as usize, params[2])
    }
}

// ── ZScore ──────────────────────────────────────────────────────────

pub struct ZscoreStrategy;

impl Strategy for ZscoreStrategy {
    fn name(&self) -> &str { "ZScore" }
    fn generate_signals(&self, c: &[f64], _o: &[f64], _h: &[f64], _l: &[f64], params: &[f64]) -> Vec<i8> {
        strategies::signal_zscore(c, params[0] as usize, params[1], params[2])
    }
}

// ── MomBreak ────────────────────────────────────────────────────────

pub struct MombreakStrategy;

impl Strategy for MombreakStrategy {
    fn name(&self) -> &str { "MomBreak" }
    fn generate_signals(&self, c: &[f64], _o: &[f64], h: &[f64], l: &[f64], params: &[f64]) -> Vec<i8> {
        strategies::signal_mombreak(c, h, l, params[0] as usize, params[1])
    }
}

// ── RegimeEMA ───────────────────────────────────────────────────────

pub struct RegimeEmaStrategy;

impl Strategy for RegimeEmaStrategy {
    fn name(&self) -> &str { "RegimeEMA" }
    fn generate_signals(&self, c: &[f64], _o: &[f64], h: &[f64], l: &[f64], params: &[f64]) -> Vec<i8> {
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
}

// ── DualMom ─────────────────────────────────────────────────────────

pub struct DualmomStrategy;

impl Strategy for DualmomStrategy {
    fn name(&self) -> &str { "DualMom" }
    fn generate_signals(&self, c: &[f64], _o: &[f64], _h: &[f64], _l: &[f64], params: &[f64]) -> Vec<i8> {
        let fl = (params[0] as usize).max(2);
        let sl = (params[1] as usize).max(5);
        if fl >= sl { return vec![0i8; c.len()]; }
        strategies::signal_dualmom(c, fl, sl)
    }
}

// ── Consensus ───────────────────────────────────────────────────────

pub struct ConsensusStrategy;

impl Strategy for ConsensusStrategy {
    fn name(&self) -> &str { "Consensus" }
    fn generate_signals(&self, c: &[f64], _o: &[f64], _h: &[f64], _l: &[f64], params: &[f64]) -> Vec<i8> {
        let ms = (params[0] as usize).min(200).max(2);
        let ml = (params[1] as usize).min(200).max(5);
        if ms >= ml { return vec![0i8; c.len()]; }
        let rp = (params[2] as usize).min(200).max(2);
        let ma_s = indicators::rolling_mean(c, ms);
        let ma_l = indicators::rolling_mean(c, ml);
        let rsi = indicators::rsi_wilder(c, rp);
        strategies::signal_consensus(c, &ma_s, &ma_l, &rsi, params[3] as usize, params[4], params[5], params[6] as i32)
    }
}
