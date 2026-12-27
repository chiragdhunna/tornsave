<p align="center">
  <img src="docs/cover.svg" width="100%" alt="tornsave: Pull the plug at every step of a save. What does your training job load next?">
</p>

<p align="center">
  <a href="https://github.com/chiragdhunna/tornsave/actions/workflows/ci.yml"><img src="https://github.com/chiragdhunna/tornsave/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB" alt="Python 3.11 or newer">
  <img src="https://img.shields.io/badge/cost-free%2C%20runs%20locally-2e7d32" alt="Free, runs locally">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-444" alt="MIT license"></a>
</p>

<p align="center"><a href="#results">Results</a> &nbsp;·&nbsp; <a href="#quick-start">Quick start</a> &nbsp;·&nbsp; <a href="#test-your-own-save">Your code</a> &nbsp;·&nbsp; <a href="#how-it-works">How it works</a> &nbsp;·&nbsp; <a href="#limits">Limits</a></p>

A training job is killed while it saves. The next job loads the checkpoint, sees no error and carries on with half of the old weights and half of the new ones.

**tornsave finds out whether that can happen to you.** It records every file operation in one real save, rebuilds what the disk would hold if the save had stopped at each point, and loads every version.

## Results

Each target saves step 2 over step 1. "Safe" means that every crash leaves a complete step 1 or step 2.

| How it saves | Process killed | Power loss |
| --- | --- | --- |
| `np.savez` over the old file | Checkpoint lost | Checkpoint lost |
| `torch.save` over the old file | Checkpoint lost | Checkpoint lost |
| `torch.save`, then rename | Safe | Checkpoint lost |
| **`torch.save`, fsync, then rename** | **Safe** | **Safe** |
| safetensors `save_file` over the old file | Safe | Unknown |
| Model and optimizer in two files, each renamed safely | **Silent corruption** | **Silent corruption** |
| PyTorch DCP into the same folder | **Silent corruption** | **Silent corruption** |
| **PyTorch DCP into a new folder per step** | **Safe** | **Safe** |
| Orbax `CheckpointManager`, keeping 1 step (Linux only) | Safe | Newest step does not load |

- **Lost:** the load fails and the old checkpoint is gone.
- **Silent corruption:** the load succeeds with a mix of two steps. This is the dangerous one.
- **Unknown:** native code wrote the file, and tornsave cannot see whether it was synced.

The DCP result reproduces an open PyTorch bug, [pytorch#204632](https://github.com/pytorch/pytorch/issues/204632), without being told where to look. It was tested in one process with one file per tensor.

For Orbax, tornsave saw no sync of a metadata file before the finished folder was renamed into place. A power loss at that moment can leave the file empty. The previous step may still be on disk, but the manager picks the newest one.

Measured on Windows with torch 2.16.0, safetensors 0.8.0 and numpy 2.5.5. Full data: [`results/bench-windows.json`](results/bench-windows.json). CI repeats the test on Linux, with the same verdicts, and adds Orbax.

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). Everything runs on your computer, with no account and no GPU.

```sh
git clone https://github.com/chiragdhunna/tornsave.git
cd tornsave
uv sync --extra libs
uv run tornsave bench
uv run tornsave check dcp-overwrite --trace
```

`--extra libs` installs the CPU builds of PyTorch and the other libraries. Leave it out to try only the small built-in targets.

## Test your own save

Write a class with three methods:

```python
# mine.py
class MySave:
    def save(self, folder, step): ...        # contents must depend on step
    def load(self, folder): ...              # what a restarted job would do; raise if nothing is there
    def same(self, loaded, step): ...        # is this exactly what step saved?
```

```sh
uv run tornsave check mine.py:MySave
```

It exits with 1 if any crash loses or corrupts the checkpoint, so it fits into CI.

## How it works

```mermaid
flowchart LR
    A[Save step 1] --> B[Record every file<br>operation of step 2]
    B --> C[Stop after each one,<br>and halfway through writes]
    C --> D[Also drop data that<br>was never synced]
    D --> E[Load every state]
    E --> F{Step 1 or step 2?}
    F -->|yes| G[Safe]
    F -->|error| H[Lost]
    F -->|something else| I[Silent corruption]
```

- **It tests the real library,** not a model of it. The files are written by your save and read by your load.
- **Power loss is stricter than a kill.** A rename can reach the disk before the data does, which leaves an empty file under the right name.
- **Native writes are handled carefully.** Code in Rust or C++ bypasses Python, so tornsave compares the folder before and after. A new file id means that the file was replaced, and the same id means that it was overwritten. [`confirm_native.py`](examples/confirm_native.py) checks this against large real saves.

## Limits

- It records one process. Bugs that need several machines to fail at different moments are out of reach.
- Asynchronous saves are recorded only if `save` waits for them to finish.
- Power loss is modelled as "unsynced contents are lost, names are kept". Real file systems vary and can do worse.
- It cannot see syncs made by native code, and says "unknown" when that matters.

## Development

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

CI runs these checks on Linux and Windows with Python 3.11 and 3.13, then builds the package and runs it in a clean environment. Pushing a `v*` tag publishes a GitHub release.

## License

[MIT](LICENSE) © 2026 Chirag Dhunna
