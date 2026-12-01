"""Verify login registration with an in-memory current-user registry."""

import sys
from contextlib import nullcontext
from types import ModuleType

import pytest
from fixtures.m5_settings_cases import STARTUP_REGISTRATION

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"


@pytest.fixture
def registry(monkeypatch):
    import here

    winreg = ModuleType("winreg")
    winreg.HKEY_CURRENT_USER = object()
    winreg.KEY_QUERY_VALUE = 1
    winreg.KEY_SET_VALUE = 2
    winreg.KEY_READ = 0x20019
    winreg.KEY_WRITE = 0x20006
    winreg.REG_SZ = 1
    values = {"UnrelatedApp": ("unrelated synthetic entry", winreg.REG_SZ)}
    writes = []
    handle = nullcontext()
    handle.enter_result = handle

    def open_key(hive, path, reserved=0, access=winreg.KEY_READ):
        assert hive is winreg.HKEY_CURRENT_USER
        assert path == RUN_KEY
        return handle

    def create_key(hive, path, reserved=0, access=winreg.KEY_WRITE):
        writes.append(("create", path))
        return open_key(hive, path, reserved, access)

    def query_value(key, name):
        assert key is handle
        if name not in values:
            raise FileNotFoundError(name)
        return values[name]

    def set_value(key, name, reserved, kind, value):
        assert key is handle
        writes.append(("set", name))
        values[name] = (value, kind)

    def delete_value(key, name):
        assert key is handle
        if name not in values:
            raise FileNotFoundError(name)
        writes.append(("delete", name))
        del values[name]

    winreg.OpenKey = open_key
    winreg.OpenKeyEx = open_key
    winreg.CreateKey = create_key
    winreg.CreateKeyEx = create_key
    winreg.QueryValueEx = query_value
    winreg.SetValueEx = set_value
    winreg.DeleteValue = delete_value
    winreg.CloseKey = lambda _: None
    monkeypatch.setitem(sys.modules, "winreg", winreg)
    # Restore the original module state even when this is its first import.
    monkeypatch.setitem(sys.modules, "here.windows_startup", None)
    del sys.modules["here.windows_startup"]
    monkeypatch.setattr(here, "windows_startup", None, raising=False)
    return winreg, values, writes


def test_frozen_login_registration_is_opt_in_and_reversible(registry, monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    from here.windows_startup import StartupRegistration

    winreg, values, writes = registry
    unrelated_entry = dict(values)
    executable = tmp_path / STARTUP_REGISTRATION["frozen_executable"]
    executable.parent.mkdir()
    executable.touch()

    registration = StartupRegistration()
    assert registration.is_enabled() is False
    assert not writes

    registration.enable(executable)
    registration.enable(executable)
    assert registration.is_enabled() is True
    assert values == {**unrelated_entry, "here": (f'"{executable}" --minimized', winreg.REG_SZ)}

    registration.disable()
    registration.disable()
    assert registration.is_enabled() is False
    assert values == unrelated_entry


def test_development_login_registration_refuses_without_writes(registry, monkeypatch, tmp_path):
    monkeypatch.delattr(sys, "frozen", raising=False)
    from here.windows_startup import NotFrozen, StartupRegistration

    _, values, writes = registry
    initial_values = dict(values)
    executable = tmp_path / STARTUP_REGISTRATION["frozen_executable"]
    executable.parent.mkdir()
    executable.touch()

    registration = StartupRegistration()
    with pytest.raises(NotFrozen):
        registration.enable(executable)
    assert not writes
    assert values == initial_values
