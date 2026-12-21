//! Built-in Rust strategies exposed through the `Strategy` trait.
//!
//! Every built-in is a thin wrapper around its coupled kernel in `strategies.rs`:
//! targets are recorded from the kernel's own run and `evaluate` is the kernel
//! itself, so signals, scans and `eval_kernel` cannot disagree.

use super::dispatch;
use super::helpers::{CostParams, NoRecord};
use super::trait_strategy::Strategy;

pub struct KernelStrategy(pub &'static str);

impl Strategy for KernelStrategy {
    fn name(&self) -> &str { self.0 }

    /// Targets under neutral costs (no fees, 1x, portfolio stop disabled).
    fn generate_signals(&self, c: &[f64], o: &[f64], h: &[f64], l: &[f64], params: &[f64]) -> Vec<i8> {
        self.generate_targets(c, o, h, l, params, &CostParams::neutral())
    }

    fn generate_targets(&self, c: &[f64], o: &[f64], h: &[f64], l: &[f64], params: &[f64], cp: &CostParams<'_>) -> Vec<i8> {
        dispatch::generate_targets(self.0, params, c, o, h, l, cp)
    }

    fn evaluate(&self, c: &[f64], o: &[f64], h: &[f64], l: &[f64], params: &[f64], cp: &CostParams<'_>) -> (f64, f64, i64) {
        dispatch::eval_kernel(self.0, params, c, o, h, l, cp, &mut NoRecord)
    }
}
