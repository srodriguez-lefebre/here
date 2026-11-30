from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from here.output.ownership import LeaseBusy

_HOLD_WORK = """
import sys
import time
from pathlib import Path
from types import ModuleType

source, root, ready, release = sys.argv[1:]
here = ModuleType("here")
here.__path__ = [source]
sys.modules["here"] = here
from here.application.composition import RootAdmission

with RootAdmission().work(Path(root)):
    Path(ready).touch()
    deadline = time.monotonic() + 20
    while not Path(release).exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("parent did not release the synthetic work")
        time.sleep(0.02)
"""


@pytest.fixture
def libraries(tmp_path: Path) -> tuple[Path, Path, Path]:
    roots = tmp_path / "source", tmp_path / "target", tmp_path / "unrelated"
    for root in roots:
        root.mkdir()
        (root / "sentinel").write_bytes(b"synthetic library content")
    return roots


def _assert_untouched(roots: tuple[Path, ...]) -> None:
    for root in roots:
        assert set(root.iterdir()) == {root / "sentinel"}
        assert (root / "sentinel").read_bytes() == b"synthetic library content"


def test_ordinary_work_shares_a_root_until_last_job_exits(libraries) -> None:
    from here.application.composition import RootAdmission

    source, target, _ = libraries
    first = RootAdmission()
    second = RootAdmission()
    with first.work(source):
        with second.work(source):
            with pytest.raises(LeaseBusy):
                with first.relocation(source, target):
                    pytest.fail("relocation admitted two active jobs")
        with pytest.raises(LeaseBusy):
            with second.relocation(source, target):
                pytest.fail("relocation admitted the remaining active job")
    with second.relocation(source, target):
        _assert_untouched(libraries)
    _assert_untouched(libraries)


def test_relocation_excludes_both_roots_but_allows_unrelated_work(libraries) -> None:
    from here.application.composition import RootAdmission

    source, target, unrelated = libraries
    operator = RootAdmission()
    worker = RootAdmission()
    source_alias = source / ".." / source.name
    target_alias = target / ".." / target.name
    with operator.relocation(source, target):
        for root in (source, target, source_alias, target_alias):
            with pytest.raises(LeaseBusy):
                with worker.work(root):
                    pytest.fail(f"work admitted during relocation for {root}")
        with worker.work(unrelated):
            _assert_untouched(libraries)
    with worker.work(source), worker.work(target):
        _assert_untouched(libraries)
    _assert_untouched(libraries)


@pytest.mark.parametrize("side", ["source", "target"])
def test_cross_process_job_blocks_relocation_until_cooperative_release(
    side: str, libraries: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    from here.application.composition import RootAdmission

    source, target, _ = libraries
    held_root = source if side == "source" else target
    ready = tmp_path / "owner-ready"
    release = tmp_path / "owner-release"
    admission = RootAdmission()
    env = {
        name: os.environ[name]
        for name in ("SYSTEMROOT", "WINDIR", "LOCALAPPDATA", "XDG_DATA_HOME")
        if name in os.environ
    }
    env.update(
        HERE_DATA_DIR=str(held_root),
        HERE_ENV_FILE=str(tmp_path / "absent.env"),
        OPENAI_API_KEY="synthetic-test-key",
        QT_QPA_PLATFORM="offscreen",
    )
    with subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            _HOLD_WORK,
            str(Path(__file__).resolve().parents[1] / "src"),
            str(held_root),
            str(ready),
            str(release),
        ],
        cwd=tmp_path,
        env=env,
    ) as owner:
        try:
            deadline = time.monotonic() + 8
            while not ready.exists() and owner.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            assert ready.exists(), "child did not acquire ordinary root admission"
            with pytest.raises(LeaseBusy):
                with admission.relocation(source, target):
                    pytest.fail(f"relocation admitted active work on its {side}")
            assert owner.poll() is None
            _assert_untouched(libraries)
        finally:
            release.touch()
        assert owner.wait(timeout=8) == 0

    with admission.relocation(source, target):
        _assert_untouched(libraries)
    _assert_untouched(libraries)
