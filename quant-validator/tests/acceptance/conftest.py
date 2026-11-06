"""인수 테스트 공통 도구. Claude 작성. 구현 측에서 수정 금지 (DESIGN.md 상단)."""

import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from qv.panel import AssetMeta, Panel  # noqa: E402


def random_walk(n, seed, start="2018-01-01", freq="D", drift=0.0, vol=0.03, p0=100.0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq=freq)
    rets = rng.normal(drift, vol, n)
    rets[0] = 0.0
    return pd.DataFrame({"close": p0 * np.cumprod(1 + rets)}, index=idx)


def make_panel(frames, **meta_overrides):
    """frames: {asset: DataFrame}. 일별 인덱스면 crypto, 영업일이면 nyse 달력으로 본다."""
    meta = {}
    for asset, df in frames.items():
        is_daily = (df.index[1] - df.index[0]) == pd.Timedelta(days=1) and len(df.index.dayofweek.unique()) == 7
        kwargs = dict(calendar="crypto" if is_daily else "nyse", cost_bps=0.0, execution_lag=0)
        kwargs.update(meta_overrides.get(asset, {}))
        meta[asset] = AssetMeta(**kwargs)
    return Panel(frames=frames, meta=meta)


def write_strategy(tmp_path, name, body, assets, extra=""):
    """signal 본문(body)만 받아서 유효한 전략 파일을 만든다."""
    code = f'''
STRATEGY = {{
    "name": "{name}",
    "family": "test_{name}",
    "hypothesis": "test hypothesis",
    "counterparty": "test counterparty",
    "assets": {assets!r},
    "params": {{}},
    "param_grid": {{}},
    "baseline": "buy_and_hold",
    "components": [],
}}
{extra}

def signal(view, params, state):
{textwrap.indent(textwrap.dedent(body), "    ")}
'''
    path = tmp_path / f"{name}.py"
    path.write_text(code, encoding="utf-8")
    return path


@pytest.fixture
def tmp_ledger(tmp_path):
    from qv.ledger import Ledger
    return Ledger(tmp_path / "experiments.csv")
