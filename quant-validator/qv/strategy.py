from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
import re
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


# The lint is a guard against reading data by accident, not a sandbox: strategy code is still executed.
ALLOWED_MODULES = {"__future__", "datetime", "math", "numpy", "pandas", "typing"}
# Loader functions of numpy; everything that starts with "read_" is refused as well.
LOADER_NAMES = {"fromfile", "genfromtxt", "load", "loadtxt", "memmap"}
# A whole string (no spaces) that is a URL, an absolute or relative path, or a data file name.
PATH_LITERAL = re.compile(
    r"[a-z][a-z0-9+.-]*://\S+|~/\S+|\.{1,2}/\S+|/[^\s/]+/\S+|[A-Za-z]:[\\/]\S+"
    r"|\S*\.(csv|tsv|txt|json|jsonl|parquet|feather|xlsx?|pkl|pickle|npy|npz|h5|hdf5|db|sqlite)(\.(gz|zip|bz2|xz))?",
    re.IGNORECASE,
)


def _is_loader(name: str) -> bool:
    return name.startswith("read_") or name in LOADER_NAMES


def _lint_ast(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            else:
                modules = ["." * node.level + (node.module or "")]
            for module in modules:
                if module.split(".")[0] not in ALLOWED_MODULES:
                    raise StrategyLintError(
                        f"Import forbidden in strategy: {module} (allowed: {', '.join(sorted(ALLOWED_MODULES))})"
                    )
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if _is_loader(alias.name):
                        raise StrategyLintError(f"Direct data loading forbidden in strategy: {alias.name}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("open", "__import__"):
                raise StrategyLintError(f"Direct {node.func.id}() forbidden in strategy")
            name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
            if _is_loader(name):
                raise StrategyLintError(f"Direct data loading forbidden in strategy: {name}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if PATH_LITERAL.fullmatch(node.value.strip()):
                raise StrategyLintError(f"File path or URL forbidden in strategy: {node.value!r}")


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
