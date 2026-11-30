"""Exercise root admission through the ordinary console entrypoints."""

import sys
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path

import pytest
from loguru import logger

from here import cli, distribution, entrypoints, logging_setup
from here.application.composition import RootAdmission
from here.audio_helper import INTERNAL_FLAG
from here.config.paths import get_data_dir, get_preferences_path
from here.config.preferences import PreferencesService
from here.output.ownership import LeaseBusy


@pytest.fixture
def roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Path, Path]]:
    source, target = tmp_path / "active library", tmp_path / "move destination"
    monkeypatch.setenv("HERE_DATA_DIR", str(source))
    monkeypatch.setenv("HERE_ENV_FILE", str(tmp_path / "absent.env"))
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-test-key")
    monkeypatch.setattr(sys, "argv", ["here"])
    monkeypatch.setattr(distribution, "ApplicationMutex", nullcontext)
    monkeypatch.setattr(logger, "_core", type(logger._core)())
    try:
        yield source, target
    finally:
        logger.remove()


class _SyntheticJobError(Exception):
    pass


@pytest.mark.parametrize(
    ("entrypoint", "callback"),
    [(entrypoints.cli_main, "app"), (entrypoints.record_main, "record_app")],
    ids=["cli", "record"],
)
@pytest.mark.parametrize("fails", [False, True], ids=["returns", "raises"])
def test_normal_job_blocks_relocation_through_terminal_cleanup(
    roots, monkeypatch, entrypoint, callback, fails
) -> None:
    source, target = roots
    operator = RootAdmission()
    stages = []

    def assert_move_is_blocked(stage: str) -> None:
        with pytest.raises(LeaseBusy):
            with operator.relocation(source, target):
                pytest.fail(f"relocation entered during {stage}")
        stages.append(stage)

    def job() -> None:
        assert_move_is_blocked("job")
        try:
            if fails:
                raise _SyntheticJobError("controlled failure")
        finally:
            assert_move_is_blocked("terminal cleanup")

    monkeypatch.setattr(cli, callback, job)
    if fails:
        with pytest.raises(_SyntheticJobError, match="controlled failure"):
            entrypoint()
    else:
        entrypoint()

    assert stages == ["job", "terminal cleanup"]
    with operator.relocation(source, target):
        pass


@pytest.mark.parametrize(
    ("entrypoint", "callback"),
    [(entrypoints.cli_main, "app"), (entrypoints.record_main, "record_app")],
    ids=["cli", "record"],
)
def test_relocation_refuses_normal_entry_before_logging_or_dispatch(
    roots, monkeypatch, entrypoint, callback
) -> None:
    source, target = roots

    def unexpected_job() -> None:
        pytest.fail("normal job dispatched during relocation")

    monkeypatch.setattr(cli, callback, unexpected_job)
    with RootAdmission().relocation(source, target):
        assert not source.exists()
        try:
            entrypoint()
        except LeaseBusy:
            pass
        except SystemExit as exc:
            assert isinstance(exc.code, int) and exc.code != 0
        else:
            pytest.fail("normal entry returned without reporting its refusal")
        assert not source.exists(), "refused entry performed root I/O"


@pytest.mark.parametrize(
    ("entrypoint", "dispatch"),
    [
        (entrypoints.cli_main, "helper"),
        (entrypoints.record_main, "helper"),
        (entrypoints.cli_main, "smoke"),
    ],
    ids=["cli-helper", "record-helper", "cli-smoke"],
)
def test_internal_dispatch_remains_available_during_relocation(
    roots, monkeypatch, entrypoint, dispatch
) -> None:
    from here.recording import helper_worker

    source, target = roots
    calls = []

    def helper() -> int:
        calls.append("helper")
        return 23

    def smoke(path: Path) -> int:
        assert path == target
        calls.append("smoke")
        return 23

    monkeypatch.setattr(helper_worker, "run", helper)
    monkeypatch.setattr(distribution, "smoke_check", smoke)
    argv = (
        ["here", INTERNAL_FLAG] if dispatch == "helper" else ["here", "--smoke-check", str(target)]
    )
    monkeypatch.setattr(sys, "argv", argv)

    with RootAdmission().relocation(source, target):
        with pytest.raises(SystemExit) as exit_info:
            entrypoint()
        assert exit_info.value.code == 23
        assert calls == [dispatch]
        assert not source.exists()


@pytest.fixture
def malformed_preferences() -> tuple[Path, bytes]:
    path = get_preferences_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    content = b'{"schema_version": 1, "canary": "private-settings-canary"'
    path.write_bytes(content)
    return path, content


@pytest.mark.parametrize(
    ("entrypoint", "callback"),
    [(entrypoints.cli_main, "app"), (entrypoints.record_main, "record_app")],
    ids=["cli", "record"],
)
def test_unreadable_preferences_refuse_normal_entry_with_safe_diagnostic(
    roots, malformed_preferences, tmp_path, monkeypatch, capsys, entrypoint, callback
) -> None:
    source, _ = roots
    path, content = malformed_preferences
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HERE_DATA_DIR")
    monkeypatch.setattr(cli, callback, lambda: pytest.fail("refused entry invoked its callback"))
    monkeypatch.setattr(
        logging_setup, "configure_logging", lambda *_: pytest.fail("refused entry configured logs")
    )

    with pytest.raises(SystemExit) as exit_info:
        entrypoint()

    assert isinstance(exit_info.value.code, int) and exit_info.value.code != 0
    output = capsys.readouterr()
    assert not output.out
    assert "settings" in output.err.lower()
    assert "read" in output.err.lower()
    assert "Traceback" not in output.err
    assert "private-settings-canary" not in output.err
    assert str(path) not in output.err
    assert path.read_bytes() == content
    assert not (path.parent / "logs").exists()
    assert not source.exists()


@pytest.mark.parametrize(
    ("entrypoint", "callback"),
    [(entrypoints.cli_main, "app"), (entrypoints.record_main, "record_app")],
    ids=["cli", "record"],
)
def test_stored_root_changed_before_admission_refuses_stale_job(
    roots, tmp_path, monkeypatch, capsys, entrypoint, callback
) -> None:
    source, target = roots
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HERE_DATA_DIR")
    preferences = PreferencesService()
    preferences.update(data_dir=source)
    work = RootAdmission.work

    @contextmanager
    def admit_after_cutover(owner: RootAdmission, root: Path) -> Iterator[None]:
        assert root == source
        with RootAdmission().relocation(source, target):
            preferences.update(data_dir=target)
        with work(owner, root):
            yield

    monkeypatch.setattr(RootAdmission, "work", admit_after_cutover)
    monkeypatch.setattr(cli, callback, lambda: pytest.fail("stale entry invoked its callback"))
    monkeypatch.setattr(
        logging_setup, "configure_logging", lambda *_: pytest.fail("stale entry configured logs")
    )
    with pytest.raises(SystemExit) as exit_info:
        entrypoint()

    assert isinstance(exit_info.value.code, int) and exit_info.value.code != 0
    assert "retry" in capsys.readouterr().err.lower()
    assert preferences.load().data_dir == target
    assert not source.exists()
    assert not target.exists()


def test_explicit_root_override_remains_usable_with_unreadable_preferences(
    roots, malformed_preferences, tmp_path, monkeypatch
) -> None:
    source, target = roots
    path, content = malformed_preferences
    monkeypatch.chdir(tmp_path)
    completed = []

    def job() -> None:
        assert get_data_dir() == source
        with pytest.raises(LeaseBusy), RootAdmission().relocation(source, target):
            pytest.fail("explicit-root job was not enrolled")
        completed.append(True)

    monkeypatch.setattr(cli, "app", job)
    entrypoints.cli_main()

    assert completed == [True]
    assert path.read_bytes() == content
    assert not (path.parent / "logs").exists()
