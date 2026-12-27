import json
import os
import shutil
from pathlib import Path

import pytest

from tornsave.check import check
from tornsave.cli import main
from tornsave.crash import crashes
from tornsave.record import Disk, Op, recording
from tornsave.targets import available, load_target


def tree(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def busy(root: Path) -> None:
    """Use every operation the recorder knows about."""
    (root / "sub" / "deep").mkdir(parents=True)
    with open(root / "a.bin", "wb") as f:
        f.write(b"x" * 20_000)
        f.seek(5)
        f.write(b"hello")
        f.flush()
        os.fsync(f.fileno())
    with open(root / "old.txt", "a", encoding="utf-8") as f:
        f.write("more\nlines\n")
    with open(root / "a.bin", "r+b") as f:
        f.truncate(100)
        f.seek(200)
        f.write(b"gap")
    (root / "sub" / "deep" / "b.txt").write_text("b")
    os.rename(root / "sub", root / "moved")
    os.replace(root / "a.bin", root / "moved" / "a.bin")
    (root / "gone.txt").unlink()
    shutil.copy(root / "old.txt", root / "copy.txt")


def test_replaying_the_recording_rebuilds_the_directory(tmp_path):
    (tmp_path / "old.txt").write_bytes(b"start\n")
    (tmp_path / "gone.txt").write_bytes(b"bye")
    with recording(tmp_path) as rec:
        busy(tmp_path)
    disk = rec.start.copy()
    for op in rec.ops:
        disk.apply(op)
    assert disk.files() == tree(tmp_path)
    assert {o.kind for o in rec.ops} >= {
        "create",
        "write",
        "truncate",
        "rename",
        "unlink",
        "mkdir",
        "fsync",
    }


def test_files_elsewhere_are_ignored_and_patches_are_removed(tmp_path):
    before = (open, os.replace, os.fsync)
    inside, outside = tmp_path / "in", tmp_path / "out"
    inside.mkdir()
    outside.mkdir()
    with recording(inside) as rec:
        (outside / "x").write_text("x")
    assert rec.ops == []
    assert (open, os.replace, os.fsync) == before


def test_patches_are_removed_after_an_error(tmp_path):
    before = open
    with pytest.raises(RuntimeError), recording(tmp_path):
        raise RuntimeError
    assert open is before


def test_native_writes_are_found_and_labelled(tmp_path):
    with recording(tmp_path) as rec:
        fd = os.open(tmp_path / "n", os.O_CREAT | os.O_WRONLY)  # bypasses open()
        os.write(fd, b"native")
        os.close(fd)
    assert [(o.kind, o.native) for o in rec.ops] == [("create", True), ("write", True)]


def test_native_replacement_is_told_apart_from_overwriting(tmp_path):
    import subprocess
    import sys

    target = tmp_path / "f"
    target.write_text("old")
    code = "import os,sys; p=sys.argv[1]; open(p+'.t','w').write('new'); os.replace(p+'.t', p)"
    with recording(tmp_path) as rec:
        subprocess.run([sys.executable, "-c", code, str(target)], check=True)
    assert [o.kind for o in rec.ops] == ["create", "write", "rename"]
    assert all(b"old" in c.disk.files().values() for c in crashes(rec.start, rec.ops)[:3])


def test_power_loss_drops_only_unsynced_data():
    start = Disk()
    ops = [
        Op("create", "f", ino=1),
        Op("write", "f", ino=1, data=b"ab"),
        Op("fsync", "f", ino=1),
        Op("write", "f", ino=1, offset=2, data=b"cd"),
    ]
    states = {(c.kind, c.disk.files().get("f")) for c in crashes(start, ops)}
    assert ("killed", b"abcd") in states
    assert ("killed", b"abc") in states  # torn second write
    synced = [c for c in crashes(start, ops, power_loss=False)]
    assert {c.disk.files().get("f") for c in synced} == {None, b"", b"a", b"ab", b"abc", b"abcd"}


@pytest.mark.parametrize(
    ("name", "killed", "power_loss"),
    [
        ("json-overwrite", "lost", "lost"),
        ("json-atomic", "safe", "lost"),
        ("json-atomic-fsync", "safe", "safe"),
        ("two-files", "silent", "silent"),
    ],
)
def test_known_patterns(name, killed, power_loss):
    report = check(load_target(name))
    assert (report.worst("killed"), report.worst("power loss")) == (killed, power_loss)


@pytest.mark.skipif(not available("torch-save"), reason="needs the libs extra")
@pytest.mark.filterwarnings("ignore")
def test_rediscovers_pytorch_issue_204632():
    """https://github.com/pytorch/pytorch/issues/204632"""
    assert check(load_target("dcp-overwrite")).worst("killed") == "silent"
    assert check(load_target("dcp-new-folder")).worst("power loss") == "safe"


@pytest.mark.skipif(not available("safetensors"), reason="needs the libs extra")
def test_unseen_syncs_are_reported_as_unknown():
    report = check(load_target("safetensors"))
    assert (report.worst("killed"), report.worst("power loss")) == ("safe", "unknown")


def test_your_own_target(tmp_path, capsys):
    file = tmp_path / "mine.py"
    file.write_text(
        "class Mine:\n"
        "    def save(self, folder, step):\n"
        "        (folder / 'x').write_text(str(step) * 10)\n"
        "    def load(self, folder):\n"
        "        return (folder / 'x').read_text()\n"
        "    def same(self, loaded, step):\n"
        "        return loaded == str(step) * 10\n"
    )
    assert main(["check", f"{file}:Mine", "--trace"]) == 1
    assert "SILENT CORRUPTION" in capsys.readouterr().out


def test_a_target_that_cannot_reload_is_rejected():
    class Broken:
        def save(self, folder, step):
            (folder / "x").write_text("always the same")

        def load(self, folder):
            return (folder / "x").read_text()

        def same(self, loaded, step):
            return loaded == str(step)

    with pytest.raises(ValueError, match="does not load back"):
        check(Broken())


def test_cli(tmp_path, capsys):
    assert main(["check", "json-atomic-fsync"]) == 0
    assert main(["check", "nope"]) == 2
    assert "unknown target" in capsys.readouterr().err
    out = tmp_path / "r.json"
    assert main(["bench", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["targets"]["two-files"]["killed"] == "silent"
