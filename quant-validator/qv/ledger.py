from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict


class Ledger:
    """Audit ledger tracking all backtest executions for multiple testing adjustment."""

    def __init__(self, path: str | Path | None = None):
        if path is None:
            path = Path(__file__).resolve().parents[2] / "experiments_qv.csv"
        self.path = Path(path)
        self._ensure_file()

    def _ensure_file(self) -> None:
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(
                    ["timestamp", "family", "name", "params", "metrics", "note"]
                )

    def append(
        self,
        family: str,
        name: str,
        params: dict[str, Any],
        metrics: dict[str, Any],
        note: str = "",
    ) -> None:
        self._ensure_file()
        now_str = datetime.now(timezone.utc).isoformat()
        params_str = json.dumps(params, sort_keys=True, ensure_ascii=False)
        metrics_str = json.dumps(metrics, sort_keys=True, ensure_ascii=False)

        with open(self.path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [now_str, family, name, params_str, metrics_str, note]
            )

    def count(self, family: str) -> int:
        """Counts the number of distinct (name, params) trials for the given family."""
        if not self.path.exists():
            return 0
        seen: set[tuple[str, str]] = set()
        with open(self.path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("family") == family:
                    name = row.get("name", "")
                    params_str = row.get("params", "")
                    try:
                        norm_params = json.dumps(json.loads(params_str), sort_keys=True)
                    except Exception:
                        norm_params = params_str
                    seen.add((name, norm_params))
        return len(seen)

    def total_runs(self, family: str) -> int:
        """Counts the total execution records for the given family."""
        if not self.path.exists():
            return 0
        total = 0
        with open(self.path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("family") == family:
                    total += 1
        return total
