"""Deletion preflight must validate every leaf without opening its payload."""

from collections import Counter
from pathlib import Path

import pytest
from here.memory.service import _validate_delete_roles


def test_delete_roles_check_each_leaf_once_including_already_removed_audio(tmp_path, monkeypatch):
    names = ("audio.wav", "transcript.txt", "segments.json", "already-removed.wav")
    for name in names[:-1]:
        (tmp_path / name).write_bytes(b"synthetic")

    checked: Counter[str] = Counter()
    original = Path.lstat

    def observe(path):
        if path.parent == tmp_path:
            checked[path.name] += 1
        return original(path)

    monkeypatch.setattr(Path, "lstat", observe)
    _validate_delete_roles(tmp_path, iter(names))
    assert checked == Counter(names)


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
