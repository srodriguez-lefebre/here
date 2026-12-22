"""Local workspaces on the catalog connection, with implicit legacy membership."""

from __future__ import annotations

import json
import math
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from time import time_ns
from uuid import uuid4

from here.memory.database import LibraryError, migrate, open_library
from here.memory.repository import MemoryRepository
from here.memory.service import catalog_read_view


def _fields(raw: str) -> dict:
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise LibraryError("Datos de proyecto inválidos.")
    return value


def is_private(fields: dict) -> bool:
    return any(item.get("private") for item in fields.get("highlights", []))


def clean_halo_trigger(text: object) -> str:
    """Check the whole utterance before shortening it for the library."""
    from here.intelligence.assistant_remote import private_speech

    if not isinstance(text, str):
        return ""
    phrase = " ".join(text.split())
    if not phrase.isprintable() or private_speech(phrase):
        return ""
    # Remote cards prepend attribution labels that are not part of the speech.
    parts = phrase.removesuffix(" ·").split(" · ")
    if parts[0] == "OpenAI":
        parts.pop(0)
        for label in ("Web", "Sin cita directa", "Sugerencia", "Pendientes de esta reunión"):
            if parts and parts[0] == label:
                parts.pop(0)
    return " · ".join(parts)[:200].rstrip()


def _contribution_body(category: str, body: str) -> str:
    from here.intelligence.assistant_remote import private_speech

    if category != "tasks":
        return ""
    # Preserve only independent, safe list entries, never an orphaned heading.
    return "\n".join(
        line
        for raw in body.splitlines()
        if (line := raw.strip()).startswith("• ")
        and not any(char.isdigit() for char in line)  # A sibling can carry the PIN.
        and not private_speech(line)
    )


def clean_halo_contributions(items: object) -> list[dict]:
    from here.intelligence.assistant_remote import private_speech, valid_url

    saved: list[dict] = []
    if not isinstance(items, (list, tuple)):
        return saved
    for item in items:
        if not isinstance(item, dict):
            continue
        offset = item.get("offset_seconds")
        if isinstance(offset, bool) or not isinstance(offset, (float, int)):
            continue
        try:
            seconds = float(offset)
        except OverflowError:
            continue
        if not math.isfinite(seconds) or seconds < 0:
            continue
        card: dict[str, str] = {}
        private_body = False
        for key, limit in (("category", 64), ("title", 140), ("body", 400), ("quote", 240)):
            value = item.get(key)
            if not isinstance(value, str):
                continue
            if key == "body" and private_speech(value):
                private_body = True
                value = _contribution_body(card.get("category", ""), value)
            # Check every field in full before truncating a credential or URL.
            value = " ".join(value.split())
            if not private_speech(value):
                card[key] = value[:limit]
        if not card.get("category") or not card.get("title") or not card.get("body"):
            continue
        if not private_body and (trigger := clean_halo_trigger(item.get("trigger"))):
            card["trigger"] = trigger
        url = item.get("url")
        if isinstance(url, str) and len(url) <= 400 and valid_url(url):
            card["url"] = url
        saved.append(dict(card, offset_seconds=seconds))
        if len(saved) == 100:
            break
    return saved


class ProjectStore:
    def __init__(self, root: Path, admission=nullcontext):
        self.root = root
        self.admission = admission
        with admission(), closing(open_library(root)) as db:
            migrate(db)

    @contextmanager
    def _view(self, *, write=False):
        with (
            self.admission(),
            closing(open_library(self.root)) as db,
            catalog_read_view(db) as view,
        ):
            yield db, set(view.suppressed_meeting_ids)
            if write:
                db.connection.commit()

    def projects(self) -> list[dict]:
        with self._view() as (db, _):
            return [
                dict(_fields(raw), id=identity, name=name, recent=recent)
                for identity, name, raw, recent in db.execute(
                    "SELECT id,name,settings,recent FROM projects ORDER BY recent DESC,name"
                )
            ]

    def project(self, project_id: str) -> dict:
        for item in self.projects():
            if item["id"] == project_id:
                return item
        raise LibraryError("No se encontró el proyecto.")

    def create(self, name: str, **fields) -> str:
        identity = str(uuid4())
        self._save(identity, name, fields, new=True)
        return identity

    def configure(self, project_id: str, **fields) -> None:
        self._save(project_id, fields.pop("name", None), fields, new=False)

    def _save(self, identity, name, fields, *, new):
        with self._view(write=True) as (db, _):
            row = db.execute(
                "SELECT name,settings FROM projects WHERE id=?", (identity,)
            ).fetchone()
            if not row and not new:
                raise LibraryError("No se encontró el proyecto.")
            name = (row[0] if name is None else name).strip()
            if (
                not name
                or len(name) > 60
                or db.execute(
                    "SELECT 1 FROM projects WHERE name=? AND id<>?", (name, identity)
                ).fetchone()
            ):
                raise ValueError("Elegí un nombre único de hasta 60 caracteres.")
            data = _fields(row[1]) if row else {}
            data.update(fields)
            db.execute(
                "INSERT INTO projects VALUES (?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
                "name=excluded.name,settings=excluded.settings,recent=excluded.recent",
                (identity, name, json.dumps(data, allow_nan=False), time_ns()),
            )

    def members(self, project_id: str | None = None) -> dict[str, dict]:
        with self._view() as (db, hidden):
            return {
                identity: dict(_fields(raw), project_id=project)
                for identity, project, raw in db.execute(
                    "SELECT m.id,coalesce(p.project_id,'general'),coalesce(p.metadata,'{}') "
                    "FROM meetings m LEFT JOIN project_meetings p ON m.id=p.meeting_id "
                    "WHERE m.status!='deleting' AND "
                    "(? IS NULL OR coalesce(p.project_id,'general')=?) "
                    "ORDER BY m.started_at DESC,m.id",
                    (project_id, project_id),
                )
                if identity not in hidden
            }

    def iter_project(self, project_id: str):
        with self._view() as (db, hidden):
            repo = MemoryRepository(db)
            for identity, raw in db.execute(
                "SELECT m.id,coalesce(p.metadata,'{}') FROM meetings m "
                "LEFT JOIN project_meetings p ON m.id=p.meeting_id "
                "WHERE m.status!='deleting' AND coalesce(p.project_id,'general')=?",
                (project_id,),
            ):
                if identity not in hidden and (meeting := repo.get_meeting(identity)):
                    yield (
                        dict(_fields(raw), project_id=project_id),
                        repo.meeting_detail(meeting, ()),
                    )

    def ids(self, project_id: str) -> tuple[str, ...]:
        return tuple(self.members(project_id))

    def shareable_ids(self, project_id: str) -> tuple[str, ...]:
        return tuple(mid for mid, data in self.members(project_id).items() if not is_private(data))

    @staticmethod
    def _get(db, hidden, identity) -> dict:
        row = db.execute(
            "SELECT coalesce(p.project_id,'general'),coalesce(p.metadata,'{}') "
            "FROM meetings m LEFT JOIN project_meetings p ON m.id=p.meeting_id "
            "WHERE m.id=? AND m.status!='deleting'",
            (identity,),
        ).fetchone()
        if not row or identity in hidden:
            raise LibraryError("La reunión ya no está disponible.")
        return dict(_fields(row[1]), project_id=row[0])

    def get(self, meeting_id: str) -> dict:
        with self._view() as (db, hidden):
            return self._get(db, hidden, meeting_id)

    def update(self, meeting_id: str, **fields) -> None:
        self.update_many((meeting_id,), **fields)

    def update_many(self, ids: tuple[str, ...], **fields) -> None:
        with self._view(write=True) as (db, hidden):
            for identity in ids:
                values = self._get(db, hidden, identity)
                values.update(fields)
                if is_private(values):
                    values.pop("halo_contributions", None)
                project = values.pop("project_id")
                db.execute(
                    "INSERT INTO project_meetings(meeting_id,project_id,metadata) VALUES (?,?,?) "
                    "ON CONFLICT(meeting_id) DO UPDATE SET project_id=excluded.project_id,"
                    "metadata=excluded.metadata",
                    (identity, project, json.dumps(values, allow_nan=False)),
                )

    def budget(self, project_id: str) -> tuple[float, float, float]:
        settings = self.project(project_id)
        with self._view() as (db, hidden):
            used = sum(
                cost
                for identity, cost in db.execute(
                    "SELECT meeting_id,estimated_usd FROM project_meetings WHERE project_id=?",
                    (project_id,),
                )
                if identity not in hidden
            )
        return settings.get("rate", 0.006), used, settings.get("limit", 0.0)

    def charge(self, meeting_id: str, seconds: float) -> None:
        with self._view(write=True) as (db, hidden):
            project = self._get(db, hidden, meeting_id)["project_id"]
            raw = db.execute("SELECT settings FROM projects WHERE id=?", (project,)).fetchone()[0]
            amount = max(0, seconds) * _fields(raw).get("rate", 0.006) / 60
            db.execute(
                "INSERT INTO project_meetings(meeting_id,project_id,estimated_usd) VALUES (?,?,?) "
                "ON CONFLICT(meeting_id) DO UPDATE SET "
                "estimated_usd=estimated_usd+excluded.estimated_usd",
                (meeting_id, project, amount),
            )

    def _consolidate(self, controller, identity, project_id, transcript):
        from here import logging_setup
        from here.intelligence import memory_consolidator
        from here.intelligence.assistant_local import Engine
        from here.intelligence.assistant_settings import project_file, read_preferences
        from here.memory.project_context import project_context

        path = project_file(self.root, project_id)
        prefs = read_preferences(path)
        if not (prefs and prefs.enabled and prefs.ai and prefs.final_memory_ai):
            return (), ""
        engine = Engine()
        entries = project_context(self, controller.get_meeting, project_id, exclude=identity)
        engine.set_context(entries)
        tasks, facts = engine.consolidation_context()
        sources = {entry["meeting_id"] for entry in entries if "meeting_id" in entry}
        sources.add(identity)
        if not sources.issubset(self.shareable_ids(project_id)) or read_preferences(path) != prefs:
            return (), ""
        result = memory_consolidator.consolidate(
            memory_consolidator.ConsolidationInput(transcript, tasks, facts), prefs
        )
        logging_setup.halo_log(
            "memory_consolidated",
            reason=result.error or "helpful",
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            elapsed_seconds=result.elapsed_seconds,
        )
        if result.error:
            return (), ""
        return result.changes, result.title

    def finish(
        self,
        controller,
        identity,
        *,
        project=None,
        marks=None,
        live="",
        folder="",
        bill=False,
        memory_hints=(),
        halo_contributions=(),
    ):
        """Store capture references first, even when enrichment later fails."""
        from here.intelligence.memory_review import review, spoken
        from here.memory.models import MeetingPatch
        from here.memory.project_memory import auto_tags, auto_title, summarize

        if project or marks or halo_contributions:
            with self._view(write=True) as (db, hidden):
                values = self._get(db, hidden, identity)
                current = values.pop("project_id")
                highlights = values.setdefault("highlights", [])
                for mark in marks or ():
                    if mark not in highlights:
                        highlights.append(mark)
                if is_private(values):
                    values.pop("halo_contributions", None)
                elif halo_contributions and (cards := clean_halo_contributions(halo_contributions)):
                    values["halo_contributions"] = cards
                db.execute(
                    "INSERT INTO project_meetings(meeting_id,project_id,metadata) "
                    "VALUES (?,?,?) ON CONFLICT(meeting_id) DO UPDATE SET "
                    "metadata=excluded.metadata",
                    (identity, project or current, json.dumps(values, allow_nan=False)),
                )
        detail = controller.get_meeting(identity)
        meeting = detail.meeting
        values = self.get(identity)
        if bill and meeting.duration_ms and not values.get("billed"):
            self.charge(identity, meeting.duration_ms / 1000)
            self.update(identity, billed=True)
        if is_private(values):
            return
        revision = next((r for r in detail.revisions if r.id == meeting.active_revision_id), None)
        text = (
            (revision.raw_text if revision else "")
            or " ".join(
                s.text for s in detail.segments if s.revision_id == meeting.active_revision_id
            )
            or live
        )
        if not text.strip():
            return
        title = auto_title(text)
        fields = dict(summary=summarize(text), revision=meeting.active_revision_id)
        if revision and revision.raw_text.strip():
            # Only index a saved active revision. Never use interim speech as
            # the source of a persistent change, or overwrite hints on retry.
            old = values.get("memory_review")
            fresh = not isinstance(old, dict) or old.get("revision") != revision.id
            if not fresh and values.get("auto_title") == meeting.title:
                # A retry has no new consolidation result. Keep the saved title.
                title = ""
            if fresh:
                try:
                    project_id = project or values.get("project_id") or "general"
                    changes, ai_title = self._consolidate(
                        controller, identity, project_id, revision.raw_text
                    )
                    memory_hints = changes or memory_hints
                    title = ai_title or title
                except Exception:
                    # Optional enrichment cannot block saving or expose provider errors.
                    from here import logging_setup

                    logging_setup.halo_log("memory_consolidated", reason="invalid_response")
            if fresh or (memory_hints and isinstance(old, dict) and old.get("version") != 2):
                fields["memory_review"] = review(
                    spoken(revision.raw_text), revision.id, memory_hints
                )
        if not values.get("tags") or values.get("tags") == values.get("auto_tags"):
            fields.update(tags=auto_tags(text), auto_tags=auto_tags(text))
        if (
            title
            and not values.get("manual_title")
            and meeting.title in ("", folder, values.get("auto_title"))
        ):
            controller.update_meeting(identity, MeetingPatch(title=title), meeting.row_version)
            fields.update(auto_title=title)
        self.update(identity, **fields)
