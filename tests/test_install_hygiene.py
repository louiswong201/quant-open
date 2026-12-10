"""
Install hygiene: a clean install from requirements.txt imports the package
and runs the tests, API keys stay out of git, and the examples import and run.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import quant_framework

REPO_ROOT = Path(quant_framework.__file__).resolve().parents[1]
EXAMPLES = sorted((REPO_ROOT / "examples").glob("*.py"))

COLLECT_SPY = '''
def pytest_pycollect_makemodule(module_path, parent):
    print("COLLECTED-MODULE", module_path)
'''


def _env(*paths: Path) -> dict:
    return dict(os.environ, PYTHONPATH=os.pathsep.join(str(p) for p in paths), PYTHONDONTWRITEBYTECODE="1")


def _requirement_names(path: Path) -> set:
    names = set()
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line and not line.startswith("-"):
            names.add(re.split(r"[<>=!~\[; ]", line, maxsplit=1)[0].lower().replace("_", "-"))
    return names


class TestCleanImport:
    def test_package_imports_without_sqlalchemy(self, tmp_path):
        code = (
            "import sys\n"
            "sys.modules['sqlalchemy'] = None\n"
            "import quant_framework\n"
            "from quant_framework.data.adapters import FileDataAdapter\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=_env(REPO_ROOT),
                              capture_output=True, text=True, timeout=300)
        assert proc.returncode == 0, proc.stderr[-2000:]

    def test_database_adapter_loads_on_access(self):
        pytest.importorskip("sqlalchemy")
        from quant_framework.data.adapters import DatabaseDataAdapter
        assert DatabaseDataAdapter.__name__ == "DatabaseDataAdapter"


class TestRequirements:
    def test_runtime_imports_are_listed(self):
        names = _requirement_names(REPO_ROOT / "requirements.txt")
        assert {"requests", "pyyaml", "python-dotenv"} <= names

    def test_dev_requirements_extend_runtime(self):
        dev = REPO_ROOT / "requirements-dev.txt"
        assert dev.exists()
        assert "-r requirements.txt" in dev.read_text()
        assert {"pytest", "maturin"} <= _requirement_names(dev)


class TestPytestConfig:
    def test_bare_pytest_collects_only_tests_dir(self, tmp_path):
        (tmp_path / "collect_spy.py").write_text(COLLECT_SPY)
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q", "-s",
             "-p", "no:cacheprovider", "-p", "collect_spy"],
            cwd=REPO_ROOT, env=_env(tmp_path, REPO_ROOT), capture_output=True, text=True, timeout=600,
        )
        modules = [Path(line.split(" ", 1)[1]) for line in proc.stdout.splitlines()
                   if line.startswith("COLLECTED-MODULE ")]
        assert modules, proc.stdout[-2000:] + proc.stderr[-2000:]
        outside = [str(m.relative_to(REPO_ROOT)) for m in modules if REPO_ROOT / "tests" not in m.parents]
        assert outside == []


class TestGitignore:
    def test_credentials_file_is_ignored(self):
        if shutil.which("git") is None or not (REPO_ROOT / ".git").exists():
            pytest.skip("not a git checkout")
        proc = subprocess.run(["git", "check-ignore", "-q", "config/credentials.yaml"], cwd=REPO_ROOT)
        assert proc.returncode == 0


class TestExamples:
    @pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
    def test_quant_framework_imports_resolve(self, path):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "quant_framework":
                module = importlib.import_module(node.module)
                for alias in node.names:
                    if not hasattr(module, alias.name):
                        importlib.import_module(f"{node.module}.{alias.name}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] == "quant_framework":
                        importlib.import_module(alias.name)

    def test_ma_example_trades_on_downloaded_daily_data(self, tmp_path, monkeypatch):
        spec = importlib.util.spec_from_file_location("example_ma_strategy", REPO_ROOT / "examples" / "example_ma_strategy.py")
        ex = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ex)

        n = 300
        close = 100 + 10 * np.sin(np.arange(n) / 12.0) + np.arange(n) * 0.05
        (tmp_path / "1d").mkdir()
        pd.DataFrame({
            "date": pd.date_range("2023-01-02", periods=n, freq="B", tz="America/New_York"),
            "open": close, "high": close * 1.005, "low": close * 0.995, "close": close, "volume": 1e6,
        }).to_csv(tmp_path / "1d" / "SPY_1d.csv", index=False)
        monkeypatch.setattr(ex, "DATA_DIR", tmp_path)

        df = ex.load_daily("SPY")
        strategy = ex.MovingAverageStrategy(name="MA", initial_capital=1_000_000, short_window=5, long_window=20)
        results = ex.BacktestEngine(commission_rate=0.001).run(strategy, df)
        assert len(results["trades"]) > 0
        assert {t["symbol"] for t in results["trades"]} == {"SPY"}
