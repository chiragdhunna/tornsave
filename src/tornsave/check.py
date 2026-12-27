"""Save step 2 over step 1, crash it everywhere, and load every result."""

from __future__ import annotations

import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from tornsave.crash import crashes
from tornsave.record import recording


class Target(Protocol):
    def save(self, folder: Path, step: int) -> None:
        """Save a checkpoint whose contents depend on ``step``."""

    def load(self, folder: Path) -> Any:
        """Load the checkpoint the way a restarted job would. Raise if there is none."""

    def same(self, loaded: Any, step: int) -> bool:
        """Is this exactly what ``save(folder, step)`` stored?"""


@dataclass
class Finding:
    verdict: str  # "silent" or "lost"
    crash: str
    where: str
    result: str
    guess: bool


@dataclass
class Report:
    ops: list[str]
    states: int = 0
    counts: Counter = field(default_factory=Counter)
    findings: list[Finding] = field(default_factory=list)

    def worst(self, crash: str) -> str:
        # Anything a killed process can leave behind, a power loss can too.
        mine = [f for f in self.findings if f.crash in (crash, "killed")]
        kinds = {f.verdict for f in mine if not f.guess}
        if kinds:
            return "silent" if "silent" in kinds else "lost"
        return "unknown" if mine else "safe"

    def as_dict(self) -> dict:
        return {
            "operations": len(self.ops),
            "crash_states": self.states,
            "outcomes": dict(self.counts),
            "killed": self.worst("killed"),
            "power_loss": self.worst("power loss"),
            "native_writes": any("(native)" in op for op in self.ops),
            "first_findings": [
                next(f for f in self.findings if (f.verdict, f.crash) == key).__dict__
                for key in dict.fromkeys((f.verdict, f.crash) for f in self.findings)
            ],
        }


def check(target: Target, power_loss: bool = True) -> Report:
    with tempfile.TemporaryDirectory(prefix="tornsave-") as tmp:
        live = Path(tmp) / "live"
        live.mkdir()
        target.save(live, 1)
        if not target.same(target.load(live), 1):
            raise ValueError("the target does not load back what it saved")
        with recording(live) as rec:
            target.save(live, 2)
        if not target.same(target.load(live), 2):
            raise ValueError("the target does not load the newest checkpoint")
        if not rec.ops:
            raise ValueError("the save wrote nothing inside the given folder")
        report = Report([str(op) for op in rec.ops])
        for n, crash in enumerate(crashes(rec.start, rec.ops, power_loss)):
            folder = Path(tmp) / f"state{n}"
            folder.mkdir()
            crash.disk.write_to(folder)
            report.states += 1
            try:
                loaded = target.load(folder)
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as error:  # PyTorch's CheckpointException is not an Exception
                verdict = "lost"
                message = (str(error).splitlines() or [""])[0][:120]
                result = f"{type(error).__name__}: {message}"
            else:
                if target.same(loaded, 1) or target.same(loaded, 2):
                    report.counts["safe"] += 1
                    continue
                verdict, result = (
                    "silent",
                    "loaded without an error, but matches neither checkpoint",
                )
            report.counts[verdict] += 1
            report.findings.append(Finding(verdict, crash.kind, crash.detail, result, crash.guess))
        return report
