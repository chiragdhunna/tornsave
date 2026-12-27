"""Work out what could be on disk if the save stopped at any point."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass, replace

from tornsave.record import Disk, Op


@dataclass(frozen=True)
class Crash:
    kind: str  # "killed" or "power loss"
    after: int  # how many operations had finished
    detail: str
    disk: Disk
    guess: bool  # depends on something native code did that we could not see


def _digest(disk: Disk) -> str:
    h = hashlib.sha256(repr(sorted(disk.dirs)).encode())
    for name, data in sorted(disk.files().items()):
        h.update(f"{name}\0{len(data)}\0".encode() + hashlib.sha256(data).digest())
    return h.hexdigest()


def _lose(disk: Disk, inodes: list[int]) -> Disk:
    lost = disk.copy()
    for ino in inodes:
        lost.data[ino] = lost.synced[ino]
    return lost


def _states(start: Disk, ops: list[Op], power_loss: bool) -> Iterator[Crash]:
    disk = start.copy()
    unseen = {op.ino for op in ops if op.native and op.kind == "write"}  # maybe synced, maybe not
    for i in range(len(ops) + 1):
        # The order of native writes to different files is unknown.
        guess = 0 < i < len(ops) and ops[i - 1].native and ops[i].native
        guess = guess and ops[i].kind != "rename" and ops[i - 1].ino != ops[i].ino
        where = f"after {ops[i - 1]}" if i else "before the save"
        yield Crash("killed", i, where, disk.copy(), guess)
        if power_loss:
            # File names reached the disk but unsynced contents did not.
            dirty = sorted({n for n in disk.names.values() if disk.data[n] != disk.synced[n]})
            names = {ino: name for name, ino in disk.names.items()}
            for group in [[d] for d in dirty] + ([dirty] if len(dirty) > 1 else []):
                what = names[group[0]] if len(group) == 1 else f"{len(group)} files"
                yield Crash(
                    "power loss",
                    i,
                    f"{where}; unsynced {what} lost",
                    _lose(disk, group),
                    guess or bool(unseen & set(group)),
                )
        if i == len(ops):
            return
        op = ops[i]
        if op.kind == "write" and len(op.data) > 1:
            torn = disk.copy()
            torn.apply(replace(op, data=op.data[: len(op.data) // 2]))
            yield Crash("killed", i, f"halfway through {op}", torn, False)
        disk.apply(op)


def crashes(start: Disk, ops: list[Op], power_loss: bool = True) -> list[Crash]:
    """Every distinct crash state, keeping the easiest explanation for each."""
    found: dict[str, Crash] = {}
    for crash in _states(start, ops, power_loss):
        key = _digest(crash.disk)
        known = found.get(key)
        if known is None or (crash.guess, crash.kind) < (known.guess, known.kind):
            found[key] = crash
    return list(found.values())
