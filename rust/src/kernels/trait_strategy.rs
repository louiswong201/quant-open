//! Strategy trait and global registry.
//!
//! Built-in strategies are registered as `KernelStrategy` wrappers around the
//! coupled kernels, so every path (scan, signals, live) runs the same
//! implementation.  Other strategies only need `generate_signals()`; the
//! unified execution engine (`execute_signals`) handles the cost model.

use std::collections::HashMap;
use std::sync::RwLock;

use super::helpers::{execute_signals, CostParams, NoRecord};

/// The core strategy trait.  `Send + Sync` is required for Rayon parallel scanning.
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

    /// Target positions when executed under `cp`. Strategies whose decisions
    /// depend on execution (stops, entry prices, liquidation) override this;
    /// the default ignores costs.
    fn generate_targets(
        &self,
        c: &[f64],
        o: &[f64],
        h: &[f64],
        l: &[f64],
        params: &[f64],
        _cp: &CostParams<'_>,
    ) -> Vec<i8> {
        self.generate_signals(c, o, h, l, params)
    }

    /// (return_pct, max_dd_pct, trade_count) of trading the targets under `cp`.
    fn evaluate(
        &self,
        c: &[f64],
        o: &[f64],
        h: &[f64],
        l: &[f64],
        params: &[f64],
        cp: &CostParams<'_>,
    ) -> (f64, f64, i64) {
        let targets = self.generate_targets(c, o, h, l, params, cp);
        execute_signals(&targets, c, o, h, l, cp, &mut NoRecord)
    }
}

lazy_static::lazy_static! {
    /// Thread-safe global strategy registry.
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
    for &(name, _) in super::dispatch::KERNELS.iter() {
        register(Box::new(super::rust_strategies::KernelStrategy(name)));
    }
}
