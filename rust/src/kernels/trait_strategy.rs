//! Strategy trait — single source of truth for signal generation.
//!
//! Every strategy implements `generate_signals()` which returns a target
//! position array (i8: +1=long, -1=short, 0=flat).  The unified execution
//! engine (`execute_signals`) handles all cost model logic.

use std::collections::HashMap;
use std::sync::RwLock;

/// The core strategy trait.  All strategies — Rust-native and Python-bridged —
/// implement this.  `Send + Sync` is required for Rayon parallel scanning.
pub trait Strategy: Send + Sync {
    /// Human-readable name (e.g., "RSI", "MACD", "GBM_ML").
    fn name(&self) -> &str;

    /// Generate a signal array from OHLC data and parameters.
    ///
    /// `signals[i]` = target position at bar i: +1 long, -1 short, 0 flat.
    /// The function must be deterministic and only use data up to bar i
    /// (no look-ahead).
    fn generate_signals(
        &self,
        c: &[f64],
        o: &[f64],
        h: &[f64],
        l: &[f64],
        params: &[f64],
    ) -> Vec<i8>;
}

/// Thread-safe global strategy registry.
lazy_static::lazy_static! {
    static ref REGISTRY: RwLock<HashMap<String, Box<dyn Strategy>>> = RwLock::new(HashMap::new());
}

/// Register a strategy (overwrites if name exists).
pub fn register(strategy: Box<dyn Strategy>) {
    let name = strategy.name().to_string();
    REGISTRY.write().unwrap().insert(name, strategy);
}

/// Look up a strategy by name and call `f` with a reference to it.
/// Returns None if the strategy is not registered.
pub fn with_strategy<F, R>(name: &str, f: F) -> Option<R>
where
    F: FnOnce(&dyn Strategy) -> R,
{
    let reg = REGISTRY.read().unwrap();
    reg.get(name).map(|s| f(s.as_ref()))
}

/// List all registered strategy names.
pub fn list_names() -> Vec<String> {
    let reg = REGISTRY.read().unwrap();
    reg.keys().cloned().collect()
}

/// Register all 18 built-in Rust strategies.
pub fn register_builtins() {
    use super::rust_strategies::*;
    register(Box::new(MaStrategy));
    register(Box::new(RsiStrategy));
    register(Box::new(MacdStrategy));
    register(Box::new(DriftStrategy));
    register(Box::new(RamomStrategy));
    register(Box::new(TurtleStrategy));
    register(Box::new(BollingerStrategy));
    register(Box::new(KeltnerStrategy));
    register(Box::new(MultifactorStrategy));
    register(Box::new(VolregimeStrategy));
    register(Box::new(MesaStrategy));
    register(Box::new(KamaStrategy));
    register(Box::new(DonchianStrategy));
    register(Box::new(ZscoreStrategy));
    register(Box::new(MombreakStrategy));
    register(Box::new(RegimeEmaStrategy));
    register(Box::new(DualmomStrategy));
    register(Box::new(ConsensusStrategy));
}
