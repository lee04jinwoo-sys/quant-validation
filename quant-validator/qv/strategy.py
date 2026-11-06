from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List


class MissingHypothesisError(Exception):
    """Raised when strategy lacks hypothesis or counterparty description."""
    pass


class StrategyLintError(Exception):
    """Raised when strategy contains forbidden data access or network imports."""
    pass


@dataclass
class StrategySpec:
    name: str
    family: str
    hypothesis: str
    counterparty: str
    assets: list[str]
    params: dict[str, Any]
    param_grid: dict[str, Any]
    baseline: str
    components: list[str]
    signal: Callable[[Any, dict[str, Any], Any], tuple[dict[str, float], Any]]
    raw_dict: dict[str, Any] = field(default_factory=dict)


FORBIDDEN_MODULES = {
    "yfinance",
    "requests",
    "urllib",
    "FinanceDataReader",
    "http",
    "socket",
}


def _lint_ast(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg in FORBIDDEN_MODULES:
                    raise StrategyLintError(
                        f"Direct data/network import forbidden in strategy: {alias.name}"
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root_pkg = node.module.split(".")[0]
                if root_pkg in FORBIDDEN_MODULES:
                    raise StrategyLintError(
                        f"Direct data/network import forbidden in strategy: {node.module}"
                    )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "open":
                raise StrategyLintError("Direct file open() forbidden in strategy")
            if isinstance(node.func, ast.Attribute):
                if node.func.attr.startswith("read_"):
                    raise StrategyLintError(
                        f"Direct dataframe reading method forbidden in strategy: {node.func.attr}"
                    )


def load_strategy(path: str | Path) -> StrategySpec:
    path_obj = Path(path)
    source = path_obj.read_text(encoding="utf-8")

    tree = ast.parse(source, filename=str(path_obj))
    _lint_ast(tree)

    scope: dict[str, Any] = {}
    code_obj = compile(tree, filename=str(path_obj), mode="exec")
    exec(code_obj, scope)

    if "STRATEGY" not in scope or not isinstance(scope["STRATEGY"], dict):
        raise ValueError(f"Strategy file {path_obj} must define STRATEGY dict")

    raw = scope["STRATEGY"]
    hypothesis = str(raw.get("hypothesis", "")).strip()
    counterparty = str(raw.get("counterparty", "")).strip()

    if not hypothesis:
        raise MissingHypothesisError(f"Missing hypothesis in strategy {path_obj}")
    if not counterparty:
        raise MissingHypothesisError(f"Missing counterparty in strategy {path_obj}")

    if "signal" not in scope or not callable(scope["signal"]):
        raise ValueError(f"Strategy file {path_obj} must define callable signal(view, params, state)")

    return StrategySpec(
        name=raw.get("name", path_obj.stem),
        family=raw.get("family", "default"),
        hypothesis=hypothesis,
        counterparty=counterparty,
        assets=list(raw.get("assets", [])),
        params=dict(raw.get("params", {})),
        param_grid=dict(raw.get("param_grid", {})),
        baseline=raw.get("baseline", "buy_and_hold"),
        components=list(raw.get("components", [])),
        signal=scope["signal"],
        raw_dict=raw,
    )
