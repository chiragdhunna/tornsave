"""Ready-made targets: common ways to save a checkpoint."""

from __future__ import annotations

import importlib.util
import json
import os
import pickle
from collections.abc import Callable
from pathlib import Path
from typing import Any

SIZE = 3000


class _Json:
    """A tiny target with no dependencies, saved in one of three ways."""

    def __init__(self, atomic: bool, fsync: bool) -> None:
        self.atomic, self.fsync = atomic, fsync

    def save(self, folder: Path, step: int) -> None:
        path = folder / "model.json"
        out = folder / "model.json.tmp" if self.atomic else path
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"step": step, "weights": [step] * SIZE}, f)
            if self.fsync:
                f.flush()
                os.fsync(f.fileno())
        if self.atomic:
            os.replace(out, path)

    def load(self, folder: Path) -> Any:
        return json.loads((folder / "model.json").read_text(encoding="utf-8"))

    def same(self, loaded: Any, step: int) -> bool:
        return loaded == {"step": step, "weights": [step] * SIZE}


class _TwoFiles:
    """Model and optimizer in separate files, overwritten in place one after the other."""

    def save(self, folder: Path, step: int) -> None:
        for name in ("model", "optimizer"):
            tmp = folder / f"{name}.tmp"
            with open(tmp, "wb") as f:
                pickle.dump([step] * SIZE, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, folder / f"{name}.pkl")

    def load(self, folder: Path) -> Any:
        return [pickle.loads((folder / f"{n}.pkl").read_bytes()) for n in ("model", "optimizer")]

    def same(self, loaded: Any, step: int) -> bool:
        return loaded == [[step] * SIZE] * 2


class _Torch:
    def __init__(self, atomic: bool = False, fsync: bool = False) -> None:
        self.atomic, self.fsync = atomic, fsync

    def state(self, step: int) -> dict:
        import torch

        return {
            "model": torch.full((SIZE,), float(step)),
            "optimizer": torch.full((SIZE,), float(step * 10)),
        }

    def save(self, folder: Path, step: int) -> None:
        import torch

        if not self.atomic:
            torch.save(self.state(step), folder / "ckpt.pt")
            return
        with open(folder / "ckpt.tmp", "wb") as f:
            torch.save(self.state(step), f)
            if self.fsync:
                f.flush()
                os.fsync(f.fileno())
        os.replace(folder / "ckpt.tmp", folder / "ckpt.pt")

    def load(self, folder: Path) -> Any:
        import torch

        return torch.load(folder / "ckpt.pt", weights_only=True)

    def same(self, loaded: Any, step: int) -> bool:
        import torch

        want = self.state(step)
        return loaded.keys() == want.keys() and all(
            torch.equal(loaded[k], v) for k, v in want.items()
        )


class _Safetensors(_Torch):
    def save(self, folder: Path, step: int) -> None:
        from safetensors.torch import save_file

        save_file(self.state(step), folder / "model.safetensors")

    def load(self, folder: Path) -> Any:
        from safetensors.torch import load

        return load((folder / "model.safetensors").read_bytes())


class _Numpy(_Torch):
    def state(self, step: int) -> dict:
        import numpy as np

        return {"model": np.full(SIZE, float(step)), "optimizer": np.full(SIZE, step * 10.0)}

    def save(self, folder: Path, step: int) -> None:
        import numpy as np

        np.savez(folder / "ckpt.npz", **self.state(step))

    def load(self, folder: Path) -> Any:
        import numpy as np

        with np.load(folder / "ckpt.npz") as f:
            return {k: f[k] for k in f.files}

    def same(self, loaded: Any, step: int) -> bool:
        return all((loaded[k] == v).all() for k, v in self.state(step).items())


class _Dcp(_Torch):
    """torch.distributed.checkpoint, one process, with one file per tensor."""

    def __init__(self, new_folder: bool) -> None:
        self.new_folder = new_folder

    def _where(self, folder: Path, step: int) -> Path:
        return folder / f"step{step}" if self.new_folder else folder / "ckpt"

    def save(self, folder: Path, step: int) -> None:
        import torch.distributed.checkpoint as dcp

        where = self._where(folder, step)
        writer = dcp.FileSystemWriter(where, single_file_per_rank=False)
        dcp.save(self.state(step), storage_writer=writer, no_dist=True)

    def load(self, folder: Path) -> Any:
        import torch.distributed.checkpoint as dcp

        # A restarted job uses the newest folder that has its final metadata file.
        done = [s for s in (2, 1) if (self._where(folder, s) / ".metadata").exists()]
        if not done:
            raise FileNotFoundError("no checkpoint has a .metadata file")
        state = self.state(0)
        dcp.load(
            state, storage_reader=dcp.FileSystemReader(self._where(folder, done[0])), no_dist=True
        )
        return state


class _Orbax(_Torch):
    def state(self, step: int) -> dict:
        import numpy as np

        return {"model": np.full(SIZE, float(step)), "optimizer": np.full(SIZE, step * 10.0)}

    def _manager(self, folder: Path):
        import orbax.checkpoint as ocp

        options = ocp.CheckpointManagerOptions(max_to_keep=1, enable_async_checkpointing=False)
        return ocp.CheckpointManager(folder / "orbax", options=options)

    def save(self, folder: Path, step: int) -> None:
        import orbax.checkpoint as ocp

        with self._manager(folder) as m:
            m.save(step, args=ocp.args.StandardSave(self.state(step)))
            m.wait_until_finished()

    def load(self, folder: Path) -> Any:
        import orbax.checkpoint as ocp

        with self._manager(folder) as m:
            if m.latest_step() is None:
                raise FileNotFoundError("no finished checkpoint")
            return m.restore(m.latest_step(), args=ocp.args.StandardRestore(self.state(0)))

    def same(self, loaded: Any, step: int) -> bool:
        return all((loaded[k] == v).all() for k, v in self.state(step).items())


# name -> (what it does, needed package, factory)
TARGETS: dict[str, tuple[str, str | None, Callable[[], Any]]] = {
    "json-overwrite": ("write over the old file", None, lambda: _Json(False, False)),
    "json-atomic": ("temporary file, then rename", None, lambda: _Json(True, False)),
    "json-atomic-fsync": ("temporary file, fsync, rename", None, lambda: _Json(True, True)),
    "two-files": ("model and optimizer, each atomic", None, _TwoFiles),
    "numpy-savez": ("np.savez over the old file", "numpy", _Numpy),
    "torch-save": ("torch.save over the old file", "torch", _Torch),
    "torch-atomic": ("torch.save, then rename", "torch", lambda: _Torch(True)),
    "torch-atomic-fsync": ("torch.save, fsync, rename", "torch", lambda: _Torch(True, True)),
    "safetensors": ("save_file over the old file", "safetensors", _Safetensors),
    "dcp-overwrite": ("PyTorch DCP into the same folder", "torch", lambda: _Dcp(False)),
    "dcp-new-folder": ("PyTorch DCP, new folder per step", "torch", lambda: _Dcp(True)),
    "orbax-manager": ("Orbax CheckpointManager, keep 1", "orbax", _Orbax),
}


def available(name: str) -> bool:
    package = TARGETS[name][1]
    return package is None or importlib.util.find_spec(package) is not None


def load_target(spec: str) -> Any:
    """A built-in name, or ``path/to/file.py:ClassName`` for your own."""
    if spec in TARGETS:
        if not available(spec):
            raise ValueError(f"{spec} needs the {TARGETS[spec][1]} package: uv sync --extra libs")
        return TARGETS[spec][2]()
    file, _, name = spec.rpartition(":")
    if not file or not Path(file).is_file():
        raise ValueError(f"unknown target {spec!r}; try 'tornsave list' or file.py:ClassName")
    module_spec = importlib.util.spec_from_file_location("tornsave_target", file)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    if not hasattr(module, name):
        raise ValueError(f"{file} has no {name}")
    return getattr(module, name)()
