from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import pandas as pd

from qv.panel import Panel


class Vault:
    """Holdout vault isolating out-of-sample data with persistent contamination tracking."""

    def __init__(
        self,
        cutoff: str = "2025-10-01",
        state_path: Path | str | None = None,
    ):
        self.cutoff = cutoff
        self.cutoff_ts = pd.Timestamp(cutoff)
        self.state_path = Path(state_path) if state_path is not None else None
        self._memory_state: dict[str, int] = {}
        self._load_state()

    def _load_state(self) -> None:
        if self.state_path is not None and self.state_path.exists():
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                self._memory_state = data.get("opened_strategies", {})
            except Exception:
                self._memory_state = {}

    def _save_state(self) -> None:
        if self.state_path is not None:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"opened_strategies": self._memory_state}
            self.state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def open(self, strategy_name: str) -> bool:
        """Opens holdout for strategy. Returns True if this open is contaminated (second open+)."""
        count = self._memory_state.get(strategy_name, 0)
        is_contaminated = count >= 1
        self._memory_state[strategy_name] = count + 1
        self._save_state()
        return is_contaminated

    def split(self, panel: Panel) -> tuple[Panel, Panel]:
        """Splits panel into (development_panel, holdout_panel).

        Development: rows before the cutoff. Holdout: the full history (so moving averages and
        volatility have their warm-up) but scored only from the cutoff date on.
        """
        dev_panel = panel.slice(self.cutoff_ts - pd.Timedelta(days=1))
        holdout_panel = Panel(frames=panel.frames, meta=panel.meta, eval_start=self.cutoff_ts)
        return dev_panel, holdout_panel
