from __future__ import annotations

import argparse
import json
import platform
import sys
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from tornsave import __version__
from tornsave.check import check
from tornsave.targets import TARGETS, available, load_target

WORDS = {
    "safe": "safe",
    "lost": "CHECKPOINT LOST",
    "silent": "SILENT CORRUPTION",
    "unknown": "unknown",
}


def _check(args) -> int:
    report = check(load_target(args.target), power_loss=not args.no_power_loss)
    if args.trace:
        print("\n".join(f"{i + 1:4d}  {op}" for i, op in enumerate(report.ops)) + "\n")
    print(f"{len(report.ops)} file operations, {report.states} distinct crash states")
    print(f"  process killed  {WORDS[report.worst('killed')]}")
    if not args.no_power_loss:
        print(f"  power loss      {WORDS[report.worst('power loss')]}")
    for f in report.as_dict()["first_findings"]:
        maybe = "POSSIBLE " if f["guess"] else ""
        print(f"\n{maybe}{WORDS[f['verdict']]}: {f['crash']} {f['where']}\n  {f['result']}")
        if f["guess"]:
            print("  Native code wrote this file, and tornsave cannot see if it was synced.")
    return 1 if report.findings else 0


def _bench(args) -> int:
    results = {}
    for name, (what, _, _) in TARGETS.items():
        if not available(name):
            print(f"{name:<20} skipped, package not installed")
            continue
        r = check(load_target(name)).as_dict()
        results[name] = {"what": what, **r}
        print(f"{name:<20} killed: {WORDS[r['killed']]:<18} power loss: {WORDS[r['power_loss']]}")
    versions = {}
    for package in ("torch", "safetensors", "numpy", "orbax-checkpoint"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    if args.out:
        data = {"platform": platform.system(), "versions": versions, "targets": results}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return 0


def _list(args) -> int:
    for name, (what, package, _) in TARGETS.items():
        print(f"{name:<20} {what}" + ("" if available(name) else f"  (needs {package})"))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tornsave", description="Crash checkpoint saves at every write step"
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("check", help="test one way of saving")
    p.add_argument("target", help="a built-in name, or file.py:ClassName")
    p.add_argument("--trace", action="store_true", help="print every file operation")
    p.add_argument("--no-power-loss", action="store_true", help="only test a killed process")
    p.set_defaults(run=_check)
    p = sub.add_parser("bench", help="test every built-in target")
    p.add_argument("--out")
    p.set_defaults(run=_bench)
    p = sub.add_parser("list", help="show the built-in targets")
    p.set_defaults(run=_list)
    args = parser.parse_args(argv)
    warnings.simplefilter("ignore")  # library advice would bury the report
    try:
        return args.run(args)
    except (ValueError, OSError) as error:
        print(f"tornsave: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
