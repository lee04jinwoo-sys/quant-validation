from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import pandas as pd

from qv.panel import Panel


def _read_opened(path: Path | None) -> dict[str, int]:
    """Open counts per strategy from a state file, empty if the file does not exist.

    An unreadable file raises: treating it as empty would seal holdouts that were already seen.
    """
    if path is None or not path.exists():
        return {}
    try:
        return {str(k): int(v) for k, v in json.loads(path.read_text(encoding="utf-8"))["opened_strategies"].items()}
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise RuntimeError(f"Holdout record {path} is unreadable ({e!r}). Restore it from git or a backup; "
                           "without it, holdouts that were already opened would count as sealed.") from e


class Vault:
    """Holdout vault isolating out-of-sample data with persistent contamination tracking.

    legacy_path: an older location of the state file. Its records are merged into state_path.
    """

    def __init__(
        self,
        cutoff: str = "2025-10-01",
        state_path: Path | str | None = None,
        legacy_path: Path | str | None = None,
    ):
        self.cutoff = cutoff
        self.cutoff_ts = pd.Timestamp(cutoff)
        self.state_path = Path(state_path) if state_path is not None else None
        self._memory_state = _read_opened(self.state_path)
        legacy = _read_opened(Path(legacy_path)) if legacy_path is not None else {}
        merged = {k: max(self._memory_state.get(k, 0), legacy.get(k, 0)) for k in {**self._memory_state, **legacy}}
        if merged != self._memory_state:
            self._memory_state = merged
            self._save_state()

    def _save_state(self) -> None:
        if self.state_path is not None:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"opened_strategies": self._memory_state}
            # Write to a temporary file first, so that an interrupted run cannot leave half a record
            tmp = self.state_path.with_name(self.state_path.name + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp, self.state_path)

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
