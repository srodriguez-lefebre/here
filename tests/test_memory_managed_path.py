"""Bound path validation work without skipping any ancestor or reusing trust."""

import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest
from here.memory.artifacts import managed_path
from here.output.paths import UnsafeSessionPath


@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize("exists", [False, True])
def test_managed_path_brackets_resolution_with_two_linear_walks(
    tmp_path, monkeypatch, directory, exists
):
    parent = tmp_path / "meetings" / "meeting" / "revisions" / "revision"
    target = parent if directory else parent / "audio.wav"
    if exists:
        parent.mkdir(parents=True)
        if not directory:
            target.touch()

    checked: list[Path] = []
    lstat = Path.lstat

    def observe(path):
        checked.append(path)
        return lstat(path)

    monkeypatch.setattr(Path, "lstat", observe)
    relative = target.relative_to(tmp_path).as_posix()
    assert managed_path(tmp_path, relative, directory=directory) == target
    assert checked == [*reversed(target.parents), target] * 2


@pytest.mark.parametrize("change", ["symlink", "junction", "hardlink"])
def test_managed_path_rechecks_links_before_descending(tmp_path, monkeypatch, change):
    parent = tmp_path / "meetings"
    target = parent / "revision" / "audio.wav"
    target.parent.mkdir(parents=True)
    target.touch()
    relative = target.relative_to(tmp_path).as_posix()
    assert managed_path(tmp_path, relative) == target

    # Simulate a replacement between calls even on hosts without symlink privileges.
    blocked = target if change == "hardlink" else parent
    modes = {"symlink": stat.S_IFLNK, "junction": stat.S_IFDIR, "hardlink": stat.S_IFREG}
    original = Path.stat

    def replaced(path, *, follow_symlinks=True):
        assert blocked not in path.parents, "Probed a child of a redirected directory"
        if path == blocked and not follow_symlinks:
            return SimpleNamespace(
                st_mode=modes[change],
                st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT if change == "junction" else 0,
                st_nlink=2 if change == "hardlink" else 1,
            )
        return original(path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "stat", replaced)
    with pytest.raises(UnsafeSessionPath):
        managed_path(tmp_path, relative)


def test_managed_path_rejects_unsafe_missing_directory(tmp_path):
    with pytest.raises(UnsafeSessionPath):
        managed_path(tmp_path, "meetings/bad?name/revision/audio.wav")


@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize("change", ["junction", "ancestor", "leaf"])
def test_managed_path_rejects_replacement_after_first_lstat(
    tmp_path, monkeypatch, directory, change
):
    if change == "junction" and os.name != "nt":
        pytest.skip("Windows junction contract")

    root, outside = tmp_path / "library", tmp_path / "outside"
    for base in (root, outside):
        revision = base / "meetings" / "revision"
        revision.mkdir(parents=True)
        (revision / "audio.wav").write_bytes(b"synthetic")

    relative = "meetings/revision" if directory else "meetings/revision/audio.wav"
    component = Path(relative) if change == "leaf" else Path("meetings")
    victim, replacement = root / component, outside / component
    lstat = Path.lstat
    swapped = False

    def swap_after_check(path):
        nonlocal swapped
        info = lstat(path)
        if path == victim and not swapped:
            swapped = True
            victim.rename(tmp_path / "retired")
            if change == "junction":
                import _winapi

                _winapi.CreateJunction(str(replacement), str(victim))
                assert victim.is_junction()
            else:
                replacement.rename(victim)
                assert not victim.samefile(tmp_path / "retired")
        return info

    monkeypatch.setattr(Path, "lstat", swap_after_check)
    try:
        with pytest.raises(UnsafeSessionPath):
            managed_path(root, relative, directory=directory)
        assert swapped
    finally:
        if change == "junction" and victim.is_junction():
            assert victim.parent == tmp_path / "library"
            victim.rmdir()


@pytest.mark.parametrize(
    ("directory", "destination"), [(False, "outside"), (True, "outside"), (True, "root")]
)
def test_managed_path_requires_strict_canonical_descendant(
    tmp_path, monkeypatch, directory, destination
):
    root = tmp_path / "library"
    relative = "meetings/revision" if directory else "meetings/revision/audio.wav"
    target = root / relative
    for base in (root, tmp_path / "outside"):
        (base / "meetings/revision").mkdir(parents=True)
        (base / "meetings/revision/audio.wav").touch()

    resolved = (root if destination == "root" else tmp_path / "outside" / relative).resolve()
    resolve = Path.resolve

    def redirect(path, *args, **kwargs):
        return resolved if path == target else resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", redirect)
    with pytest.raises(UnsafeSessionPath):
        managed_path(root, relative, directory=directory)
