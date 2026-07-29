"""Append-only markdown logging for each pipeline stage.

Each stage writes to its own report file under `logs/`, timestamped. The aim
is to produce a human-readable audit trail that can be read without running
the notebook, and a machine-readable JSON sidecar for programmatic checks.
"""
from __future__ import annotations

import datetime as _dt
import json
import textwrap
from pathlib import Path
from typing import Any, Mapping


def _utcnow() -> str:
    return _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"


class StageLogger:
    """A tiny append-only logger bound to a single stage.

    Usage:
        log = StageLogger(stage="stage3", log_dir=Path("logs"))
        log.section("Dataset overview", "found 16 subjects")
        log.check("stim->phoneme p05 >= 0.5s", ok=True, detail="p05=0.55s")
    """

    def __init__(self, stage: str, log_dir: Path) -> None:
        self.stage = stage
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.md_path = self.log_dir / f"{stage}_report.md"
        self.jsonl_path = self.log_dir / f"{stage}_events.jsonl"
        if not self.md_path.exists():
            self.md_path.write_text(
                f"# {stage} — report\n\n*opened {_utcnow()}*\n"
            )

    # -- markdown sections ------------------------------------------------

    def section(self, title: str, body: str) -> None:
        chunk = (
            f"\n## {title}  \n*{_utcnow()}*\n\n"
            f"{textwrap.dedent(body).strip()}\n"
        )
        with self.md_path.open("a") as f:
            f.write(chunk)

    # -- pass/fail gate checks --------------------------------------------

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        mark = "PASS" if ok else "FAIL"
        self._jsonl({"kind": "check", "name": name, "ok": ok, "detail": detail})
        line = f"- **{mark}** — {name}" + (f" — {detail}" if detail else "")
        with self.md_path.open("a") as f:
            f.write(line + "\n")

    # -- arbitrary structured event --------------------------------------

    def event(self, kind: str, payload: Mapping[str, Any]) -> None:
        self._jsonl({"kind": kind, **dict(payload)})

    def _jsonl(self, record: Mapping[str, Any]) -> None:
        with self.jsonl_path.open("a") as f:
            f.write(json.dumps({"ts": _utcnow(), **dict(record)}) + "\n")
