"""Do torch.save and safetensors really overwrite the old file in place?

tornsave cannot see the order of writes made by native code. This watches a real save
of a larger file and records the sizes that another process could have seen.

    uv run --extra libs python examples/confirm_native.py
"""

import json
import os
import tempfile
import threading
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

state = {"weights": torch.ones(100_000_000)}  # 400 MB


def watch(save, path: Path) -> dict:
    """List the folder from another thread for as long as the second save runs."""
    save(path)
    full, old_id = path.stat().st_size, path.stat().st_ino
    seen, others, done = set(), set(), threading.Event()

    def look() -> None:
        while not done.is_set():
            for entry in os.scandir(path.parent):
                if entry.name == path.name:
                    try:
                        seen.add(os.stat(entry.path).st_size)
                    except OSError:
                        continue
                else:
                    others.add(entry.name)
            time.sleep(0.002)

    thread = threading.Thread(target=look)
    thread.start()
    try:
        for _ in range(20):
            try:
                save(path)
                break
            except Exception:  # Windows refuses a rename while we are looking at the file
                time.sleep(0.05)
    finally:
        done.set()
        thread.join()
    partial = [s for s in seen if s != full]
    return {
        "partial_sizes_seen": len(partial),
        "temporary_files_seen": bool(others),
        "file_was_replaced": path.stat().st_ino != old_id,
    }


result = {}
for name, save in {
    "torch.save": lambda p: torch.save(state, p),
    "safetensors": lambda p: save_file(state, p),
}.items():
    with tempfile.TemporaryDirectory() as tmp:
        result[name] = watch(save, Path(tmp) / "checkpoint")
print(json.dumps(result, indent=2))
