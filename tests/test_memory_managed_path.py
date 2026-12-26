"""Bound path validation work without skipping any ancestor or reusing trust."""

import stat
from pathlib import Path
from types import SimpleNamespace

import pytest
from here.memory.artifacts import managed_path
from here.output.paths import UnsafeSessionPath


@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize("exists", [False, True])
def test_managed_path_checks_each_ancestor_once_in_order(tmp_path, monkeypatch, directory, exists):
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
    assert checked == [*reversed(target.parents), target]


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
