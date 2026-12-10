"""
移动平均线策略回测示例 (BacktestEngine + MovingAverageStrategy + PerformanceAnalyzer)

前置: python examples/download_multi_tf_data.py   # 写入 data/1d/<SYMBOL>_1d.csv
运行: python examples/example_ma_strategy.py [SYMBOL]   # 默认 SPY
"""

import logging
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from quant_framework import BacktestEngine
from quant_framework.strategy import MovingAverageStrategy
from quant_framework.analysis.performance import PerformanceAnalyzer

DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"
CRYPTO = {"BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE", "AVAX", "DOT"}


def load_daily(symbol: str) -> pd.DataFrame:
    path = DATA_DIR / "1d" / f"{symbol}_1d.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run: python examples/download_multi_tf_data.py")
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    # The engine names a single DataFrame by attrs["symbol"] and the strategy
    # signals the same name; without it the two disagree and nothing trades.
    df.attrs["symbol"] = symbol
    return df


def plot_results(df: pd.DataFrame, portfolio_values, symbol: str, save_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_price, ax_equity) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    ax_price.plot(df["date"], df["close"], label=symbol, linewidth=1)
    ax_price.plot(df["date"], df["close"].rolling(5).mean(), label="MA5", linewidth=0.8)
    ax_price.plot(df["date"], df["close"].rolling(20).mean(), label="MA20", linewidth=0.8)
    ax_price.set_ylabel("Price")
    ax_price.legend()
    ax_equity.plot(df["date"], portfolio_values, color="tab:purple", linewidth=1)
    ax_equity.set_ylabel("Portfolio value")
    fig.tight_layout()
    fig.savefig(save_path, dpi=100)
    plt.close(fig)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    symbol = sys.argv[1].upper() if len(sys.argv) > 1 else "SPY"

    df = load_daily(symbol)
    strategy = MovingAverageStrategy(
        name="MA策略",
        initial_capital=1_000_000,
        short_window=5,
        long_window=20,
    )
    engine = BacktestEngine(commission_rate=0.001)
    analyzer = PerformanceAnalyzer(risk_free_rate=0.03, periods_per_year=365 if symbol in CRYPTO else 252)

    print(f"开始回测: {symbol} ({df['date'].iloc[0].date()} 至 {df['date'].iloc[-1].date()}, {len(df)} 根日K)")
    print(f"策略: {strategy.name}")
    print(f"初始资金: {strategy.initial_capital:,.2f}\n")

    results = engine.run(strategy, df)

    performance = analyzer.analyze(
        results["portfolio_values"],
        results["daily_returns"],
        results["initial_capital"],
    )
    trades_analysis = analyzer.analyze_trades(pd.DataFrame(results["trades"]))
    analyzer.print_summary(performance, trades_analysis)

    OUTPUT_DIR.mkdir(exist_ok=True)
    save_path = OUTPUT_DIR / f"ma_strategy_{symbol}.png"
    plot_results(df, results["portfolio_values"], symbol, save_path)
    print(f"\n成交笔数: {len(results['trades'])}  最终资产: {results['final_value']:,.2f}  图表: {save_path}")
    print("回测完成！")


if __name__ == "__main__":
    main()
