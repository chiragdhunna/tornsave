"""Record the file operations that a save performs inside one directory.

Python-level writes are seen exactly as the operating system receives them, after
buffering. Files written by native code (Rust, C++) never pass through Python, so they
are found by comparing the directory with the expected state at every later operation,
and marked ``native``: we know what was written but not in which order. If a changed file
also has a new file id, it was replaced by a rename. Otherwise it was overwritten in place.
"""

from __future__ import annotations

import builtins
import io
import os
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Op:
    kind: str  # create, write, truncate, rename, unlink, mkdir, rmdir, fsync
    path: str = ""
    target: str = ""  # the new name, for rename
    ino: int = -1
    offset: int = 0
    data: bytes = b""
    native: bool = False

    def __str__(self) -> str:
        note = " (native)" if self.native else ""
        if self.kind == "write":
            return f"write {self.path} [{self.offset}:{self.offset + len(self.data)}]{note}"
        if self.kind == "rename":
            return f"rename {self.path} -> {self.target}{note}"
        return f"{self.kind} {self.path}{note}"


class Disk:
    """An in-memory file tree that remembers which bytes have been synced."""

    def __init__(self) -> None:
        self.dirs: set[str] = set()
        self.names: dict[str, int] = {}
        self.data: dict[int, bytes] = {}
        self.synced: dict[int, bytes] = {}

    @classmethod
    def read(cls, root: Path) -> Disk:
        disk = cls()
        for folder, dirs, files in os.walk(root):
            base = Path(folder).relative_to(root)
            disk.dirs.update((base / d).as_posix() for d in dirs)
            for name in files:
                ino = len(disk.data)
                disk.names[(base / name).as_posix()] = ino
                disk.data[ino] = disk.synced[ino] = (Path(folder) / name).read_bytes()
        return disk

    def copy(self) -> Disk:
        new = Disk()
        new.dirs, new.names = set(self.dirs), dict(self.names)
        new.data, new.synced = dict(self.data), dict(self.synced)
        return new

    def apply(self, op: Op) -> None:
        if op.kind == "create":
            old = self.names.get(op.path)
            if old != op.ino:
                self.synced.setdefault(op.ino, b"")
            self.names[op.path] = op.ino
            self.data[op.ino] = b""
        elif op.kind == "write":
            now = self.data[op.ino].ljust(op.offset, b"\0")
            self.data[op.ino] = now[: op.offset] + op.data + now[op.offset + len(op.data) :]
        elif op.kind == "truncate":
            self.data[op.ino] = self.data[op.ino][: op.offset].ljust(op.offset, b"\0")
        elif op.kind == "fsync":
            self.synced[op.ino] = self.data[op.ino]
        elif op.kind == "unlink":
            self.names.pop(op.path, None)
        elif op.kind == "mkdir":
            self.dirs.add(op.path)
        elif op.kind == "rmdir":
            self.dirs.discard(op.path)
        elif op.kind == "rename":
            if op.path in self.names:
                self.names[op.target] = self.names.pop(op.path)
                return
            inside = op.path + "/"

            def move(p: str) -> str:
                return op.target + p[len(op.path) :] if p == op.path or p.startswith(inside) else p

            self.names = {move(p): i for p, i in self.names.items()}
            self.dirs = {move(p) for p in self.dirs}

    def files(self) -> dict[str, bytes]:
        return {name: self.data[ino] for name, ino in self.names.items()}

    def write_to(self, root: Path) -> None:
        for d in sorted(self.dirs):
            (root / d).mkdir(parents=True, exist_ok=True)
        for name, data in self.files().items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)


class Recorder:
    def __init__(self, root: Path) -> None:
        self.root = Path(os.path.realpath(root))
        self.start = Disk.read(self.root)
        self.disk = self.start.copy()
        self.ops: list[Op] = []
        self.lock = threading.RLock()
        self.fds: dict[int, int] = {}
        self._next = 1_000_000
        self.ids = {name: os.stat(self.root / name).st_ino for name in self.disk.names}

    def rel(self, path: object) -> str | None:
        """The path inside the watched directory, or None if it is elsewhere."""
        try:
            full = Path(os.path.abspath(os.fsdecode(path)))  # type: ignore[arg-type]
        except TypeError:
            return None
        real = Path(os.path.realpath(full.parent)) / full.name
        try:
            return real.relative_to(self.root).as_posix()
        except ValueError:
            return None

    def new_ino(self) -> int:
        self._next += 1
        return self._next

    def add(self, op: Op) -> None:
        self.ops.append(op)
        self.disk.apply(op)
        if op.kind in ("create", "rename"):  # these change which file a name points to
            self.ids = {}
            for name in self.disk.names:
                try:
                    self.ids[name] = os.stat(self.root / name).st_ino
                except OSError:
                    continue

    def catch_up(self) -> None:
        """Turn unexplained changes on disk into native operations."""
        seen_files, seen_dirs = {}, set()
        for folder, dirs, files in os.walk(self.root):
            base = Path(folder).relative_to(self.root)
            seen_dirs.update((base / d).as_posix() for d in dirs)
            for name in files:
                try:
                    seen_files[(base / name).as_posix()] = (Path(folder) / name).read_bytes()
                except OSError:  # deleted or locked at this instant
                    continue
        for d in sorted(seen_dirs - self.disk.dirs):
            self.add(Op("mkdir", d, native=True))
        known, ids = self.disk.files(), dict(self.ids)
        for name, data in sorted(seen_files.items()):
            if known.get(name) == data:
                continue
            if name in ids and os.stat(self.root / name).st_ino != ids[name]:
                ino, temp = self.new_ino(), f"{name}.native-tmp"
                self.add(Op("create", temp, ino=ino, native=True))
                self.add(Op("write", temp, ino=ino, data=data, native=True))
                self.add(Op("rename", temp, name, native=True))
            else:
                ino = self.disk.names.get(name, self.new_ino())
                self.add(Op("create", name, ino=ino, native=True))
                self.add(Op("write", name, ino=ino, data=data, native=True))
        for name in sorted(set(known) - set(seen_files)):
            self.add(Op("unlink", name, native=True))
        for d in sorted(self.disk.dirs - seen_dirs, reverse=True):
            self.add(Op("rmdir", d, native=True))


class _File(io.FileIO):
    """A raw file that reports each write. Buffering happens above it, as usual."""

    def __init__(self, rec: Recorder, name: str, path: object, mode: str) -> None:
        self._rec, self._name = None, name
        with rec.lock:
            rec.catch_up()
            existed = name in rec.disk.names
            super().__init__(path, mode)
            if mode[0] in "wx" or not existed:
                ino = rec.disk.names.get(name, -1) if existed else rec.new_ino()
                rec.add(Op("create", name, ino=ino))
            self._ino = rec.disk.names[name]
            self._append = mode[0] == "a"
            rec.fds[self.fileno()] = self._ino
            self._rec = rec

    def write(self, data) -> int:
        rec = self._rec
        with rec.lock:
            offset = len(rec.disk.data[self._ino]) if self._append else self.tell()
            count = super().write(data)
            chunk = bytes(memoryview(data).cast("B")[:count])
            if chunk:
                rec.add(Op("write", self._name, ino=self._ino, offset=offset, data=chunk))
            return count

    def truncate(self, size=None) -> int:
        with self._rec.lock:
            size = super().truncate(size)
            self._rec.add(Op("truncate", self._name, ino=self._ino, offset=size))
            return size

    def close(self) -> None:
        rec = self._rec
        if rec and not self.closed:
            with rec.lock:
                rec.fds.pop(self.fileno(), None)
                super().close()
        else:
            super().close()


@contextmanager
def recording(root: Path) -> Iterator[Recorder]:
    """Watch ``root`` until the block ends. Not safe for two recordings at once."""
    rec = Recorder(root)
    real_open = io.open
    real = {n: getattr(os, n) for n in "replace rename remove unlink mkdir rmdir fsync".split()}

    def fake_open(file, mode="r", buffering=-1, encoding=None, errors=None, newline=None, *a, **k):
        name = None if isinstance(file, int) else rec.rel(file)
        if name is None or a or k or not set(mode) & set("wax+"):
            return real_open(file, mode, buffering, encoding, errors, newline, *a, **k)
        raw = _File(rec, name, file, mode.replace("b", "").replace("t", ""))
        if buffering == 0:
            return raw
        size = buffering if buffering > 1 else io.DEFAULT_BUFFER_SIZE
        buffered = (io.BufferedRandom if "+" in mode else io.BufferedWriter)(raw, size)
        if "b" in mode:
            return buffered
        return io.TextIOWrapper(buffered, encoding, errors, newline, buffering == 1)

    def two_paths(name: str) -> Callable:
        def call(src, dst, *a, **k):
            with rec.lock:
                old, new = rec.rel(src), rec.rel(dst)
                if old and new:
                    rec.catch_up()
                real[name](src, dst, *a, **k)
                if old and new:
                    rec.add(Op("rename", old, new))

        return call

    def one_path(name: str, kind: str) -> Callable:
        def call(path, *a, **k):
            with rec.lock:
                rel = None if k.get("dir_fd") is not None else rec.rel(path)
                if rel:
                    rec.catch_up()
                real[name](path, *a, **k)
                if rel:
                    rec.add(Op(kind, rel))

        return call

    def fsync(fd):
        with rec.lock:
            number = fd if isinstance(fd, int) else fd.fileno()
            real["fsync"](number)
            if number in rec.fds:
                ino = rec.fds[number]
                name = next((n for n, i in rec.disk.names.items() if i == ino), "?")
                rec.add(Op("fsync", name, ino=ino))

    patches = {
        "replace": two_paths("replace"),
        "rename": two_paths("rename"),
        "remove": one_path("remove", "unlink"),
        "unlink": one_path("unlink", "unlink"),
        "mkdir": one_path("mkdir", "mkdir"),
        "rmdir": one_path("rmdir", "rmdir"),
        "fsync": fsync,
    }
    try:
        builtins.open = io.open = fake_open
        for name, patch in patches.items():
            setattr(os, name, patch)
        yield rec
    finally:
        builtins.open = io.open = real_open
        for name, function in real.items():
            setattr(os, name, function)
        rec.catch_up()
