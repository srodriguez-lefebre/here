"""Exercise the editable desktop in a child with a synthetic stable profile."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


def run_dev(home: Path, code: str):
    env = os.environ.copy()
    for key in ("OPENAI_API_KEY", "HERE_PROVIDER_SMOKE_KEY", "HERE_DEV", "PYTHONPATH"):
        env.pop(key, None)
    env.update(
        LOCALAPPDATA=str(home),
        HERE_DATA_DIR=str(home / "here"),
        HERE_SETTINGS_FILE=str(home / "here/visual.ini"),
        HERE_ENV_FILE=str(home / "here/unrelated.env"),
        TRANSCRIPTIONS_DIR=str(home / "here/sessions"),
        INTELLIGENCE_MODE="provider",
        CLEANUP_ENABLED="true",
        QT_QPA_PLATFORM="offscreen",
    )
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-X", "utf8", "-c", code],
        cwd=home,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=40,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.fixture
def home(tmp_path):
    stable = tmp_path / "here"
    stable.mkdir()
    (stable / ".env").write_text(
        "OPENAI_API_KEY=synthetic-test-key\nTRANSCRIPTIONS_DIR=wrong\nCLEANUP_ENABLED=true\n"
    )
    (stable / "settings.json").write_text('{"schema_version":1}')
    return tmp_path


def test_dev_isolates_all_writers_but_can_use_existing_credential(home):
    before = {p: p.read_bytes() for p in (home / "here").iterdir()}
    run_dev(
        home,
        """
import os
from pathlib import Path
os.environ["OPENAI_BASE_URL"]="https://unexpected.invalid/v1"
from here.config.paths import get_data_dir,get_preferences_path,get_env_file
from here.config.preferences import PreferencesService
from here.config.settings import get_settings,require_provider_key
from here.dev import prepare_profile
from here.ui.single_instance import SingleInstance
from here.logging_setup import configure_logging,halo_log
from here.distribution import ApplicationMutex,APP_MUTEX
stable = SingleInstance()._name
root=Path.cwd()/"Here Dev"
assert prepare_profile()==root
assert SingleInstance()._name!=stable
assert ApplicationMutex().name != APP_MUTEX
assert get_data_dir()==root
assert get_preferences_path()==root/"settings.json"
assert Path(os.environ["HERE_SETTINGS_FILE"])==root/"visual.ini"
assert get_settings().TRANSCRIPTIONS_DIR==root/"sessions"
assert not get_settings().CLEANUP_ENABLED
assert get_settings().INTELLIGENCE_MODE=="local"
assert get_env_file()==root/".env"
assert require_provider_key()=="synthetic-test-key"
assert "OPENAI_BASE_URL" not in os.environ
assert "OPENAI_API_KEY" not in os.environ
PreferencesService().update(close_to_tray=True)
configure_logging(root)
halo_log("session_start",mode="audio_only",reason="not_live")
assert (root/"logs/here.log").is_file()
""",
    )
    assert before == {p: p.read_bytes() for p in (home / "here").iterdir()}
    assert not (home / "Here Dev/.env").exists()
    assert all(
        b"synthetic-test-key" not in file.read_bytes()
        for file in (home / "Here Dev").rglob("*")
        if file.is_file()
    )


def test_lookups_work_with_only_the_pinned_production_transport(home):
    run_dev(
        home,
        """
import sys
sys.modules["httpx"]=None
from here.dev import prepare_profile
root=prepare_profile()
import httpx2
from here.logging_setup import configure_logging,recent_halo_events
from here.intelligence import assistant_remote as remote
from here.intelligence.assistant_types import Card,Preferences
configure_logging(root)
def reply(request):
    return httpx2.Response(200,json={"status":"completed","output":[
        {"type":"message","role":"assistant","status":"completed","content":[
            {"type":"output_text","text":"Confirmá la fecha.","annotations":[]}]}]})
remote._client=lambda: httpx2.Client(transport=httpx2.MockTransport(reply))
card=remote.lookup(Card("questions","Ayuda","Test",query="¿Qué falta?"),
                   Preferences(enabled=True,ai=True))
assert card and card.body=="Confirmá la fecha."
event=recent_halo_events(root)[0]
assert event["event"]=="lookup_completed" and event["http_status"]==200
""",
    )


def test_dev_own_dotenv_wins_and_cannot_redirect_recordings(home):
    root = home / "Here Dev"
    root.mkdir()
    (root / ".env").write_text("OPENAI_API_KEY=dev-key\nTRANSCRIPTIONS_DIR=elsewhere\n")
    run_dev(
        home,
        """
from here.dev import prepare_profile
from here.config.settings import get_settings,require_provider_key
root=prepare_profile()
assert require_provider_key()=="dev-key"
assert get_settings().TRANSCRIPTIONS_DIR==root/"sessions"
""",
    )


@pytest.mark.parametrize("key", ["HERE_DATA_DIR", "TRANSCRIPTIONS_DIR", "HERE_SETTINGS_FILE"])
def test_refuse_overlap_with_an_existing_redirect(home, key):
    run_dev(
        home,
        f"""
import os
from pathlib import Path
from here.dev import prepare_profile
root=Path.cwd()/"Here Dev"
os.environ["{key}"]=str(root/"redirect")
try:
    prepare_profile()
except ValueError:
    assert not root.exists()
else:
    raise AssertionError("Would share a production path")
""",
    )


@pytest.mark.parametrize("explicit", [False, True])
def test_isolation_includes_stable_dotenv_session_override(home, explicit):
    run_dev(
        home,
        f"""
import os
from pathlib import Path
from here.dev import prepare_profile
root=Path.cwd()/"Here Dev"
del os.environ["TRANSCRIPTIONS_DIR"]
if {explicit}:
    selected=Path(os.environ["HERE_ENV_FILE"])
else:
    del os.environ["HERE_ENV_FILE"]
    selected=Path.cwd()/"here"/".env"
selected.write_text("transcriptions_dir="+(root/"sessions").as_posix())
try:
    prepare_profile()
except ValueError:
    assert not root.exists()
else:
    raise AssertionError("Would share sessions with the installed client")
""",
    )


def test_dev_rejects_copied_settings_that_reference_another_library(home):
    run_dev(
        home,
        """
import json
from pathlib import Path
from here.dev import prepare_profile
root=Path.cwd()/"Here Dev"
root.mkdir()
(root/"settings.json").write_text(json.dumps(
    {"schema_version":1,"data_dir":str(Path.cwd()/"elsewhere")}))
try:
    prepare_profile()
except ValueError:
    pass
else:
    raise AssertionError("Imported settings could reuse an unrelated library")
""",
    )


def test_development_window_shows_profile_and_safe_diagnostics(home):
    run_dev(
        home,
        """
from here.dev import prepare_profile
root=prepare_profile()
from here.entrypoints import _configure_product_logging
from here.logging_setup import halo_log
from here.ui.dev_logs import HaloLogDialog
from here.ui.gui import create_production_desktop
from PySide6.QtWidgets import QPushButton,QLabel
from PySide6.QtTest import QTest
assert _configure_product_logging()==root
d=create_production_desktop()
w=d.main_window
assert w.windowTitle()=="Here Dev"
assert 'dev' in w.findChild(QLabel,'wordmark').text().lower()
halo_log("first_partial",mode="realtime")
halo_log("first_confirmed",mode="realtime")
halo_log("no_match")
halo_log("lookup_failed",reason="api_error",http_status=429,elapsed_seconds=1.27)
w.findChild(QPushButton,"devLogs").click()
for _ in range(120):
    QTest.qWait(25)
    if any("429" in item.text() for item in w.findChildren(QLabel)): break
else: raise AssertionError("No HTTP status in Dev diagnostics")
table=w.findChild(HaloLogDialog).table
assert [table.item(i,2).text() for i in range(table.rowCount())]==[
    "Falló la consulta","Sin sugerencia","Texto confirmado","Texto provisional"
]
d.request_exit()
for _ in range(100):
    QTest.qWait(20)
    if not d.jobs.busy: break
""",
    )
