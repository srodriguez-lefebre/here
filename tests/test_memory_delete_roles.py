"""Deletion preflight must validate every leaf without opening its payload."""

from pathlib import Path

import pytest
from here.memory.service import _validate_delete_roles
from here.output.paths import UnsafeSessionPath


def test_delete_roles_recheck_all_leaves_without_rewalking_ancestors(tmp_path, monkeypatch):
    names = ("audio.wav", "transcript.txt", "segments.json", "already-removed.wav")
    for name in names[:-1]:
        (tmp_path / name).write_bytes(b"synthetic")

    checked: list[Path] = []
    original = Path.lstat

    def observe(path):
        checked.append(path)
        return original(path)

    monkeypatch.setattr(Path, "lstat", observe)
    _validate_delete_roles(tmp_path, iter(names))
    leaves = [path.name for path in checked if path.parent == tmp_path]
    assert leaves == [*names, *names]
    # The final sweep may be bracketed by directory checks, never one per leaf.
    start = checked.index(tmp_path / names[0], checked.index(tmp_path / names[-1]) + 1)
    assert checked[start : start + len(names)] == [tmp_path / name for name in names]


@pytest.mark.parametrize("change", ["hardlink", "new-wav", "replaced-file"])
def test_delete_roles_reject_leaf_change_during_collection(tmp_path, monkeypatch, change):
    first = tmp_path / ("unregistered.wav" if change == "new-wav" else "transcript.txt")
    second = tmp_path / "segments.json"
    alias = tmp_path / "foreign.txt"
    if change != "new-wav":
        first.write_bytes(b"synthetic")
    second.write_bytes(b"synthetic")
    original = Path.lstat
    seen_first = changed = False

    def change_on_second(path):
        nonlocal seen_first, changed
        if path == first:
            seen_first = True
        if path == second and not changed:
            assert seen_first
            if change == "hardlink":
                alias.hardlink_to(first)
            elif change == "new-wav":
                first.write_bytes(b"synthetic")
            else:
                alias.write_bytes(b"synthetic")
                alias.replace(first)
            changed = True
        return original(path)

    monkeypatch.setattr(Path, "lstat", change_on_second)
    with pytest.raises(UnsafeSessionPath):
        _validate_delete_roles(tmp_path, (first.name, second.name))
    assert changed
    if change == "hardlink":
        assert alias.samefile(first)


def test_delete_roles_reject_replaced_directory_even_with_identical_missing_leaves(
    tmp_path, monkeypatch
):
    directory = tmp_path / "revision"
    directory.mkdir()
    original = Path.lstat
    previous = tmp_path / "previous"

    def swap_after_last_leaf(path):
        try:
            return original(path)
        finally:
            if path == directory / "last.wav" and not previous.exists():
                directory.rename(previous)
                directory.mkdir()

    monkeypatch.setattr(Path, "lstat", swap_after_last_leaf)
    with pytest.raises(UnsafeSessionPath):
        _validate_delete_roles(directory, ("first.wav", "last.wav"))
    assert previous.is_dir()


@pytest.mark.parametrize("name", ["unregistered.wav", "unregistered.txt", "../missing.wav"])
def test_delete_roles_reject_unknown_or_unsafe_entries_before_payload_io(
    tmp_path, monkeypatch, name
):
    if "/" not in name:
        (tmp_path / name).write_bytes(b"synthetic")

    def forbidden(*args, **kwargs):
        pytest.fail("Deletion preflight opened an unverified payload")

    monkeypatch.setattr(Path, "open", forbidden)
    with pytest.raises(ValueError):
        _validate_delete_roles(tmp_path, (name,))
