"""Shared, privacy-filtered project replay for live and saved meetings."""

import os
import re
import stat
from pathlib import Path

from here.config import paths
from here.intelligence.memory_review import recall
from here.intelligence.memory_review import spoken as _spoken
from here.memory.models import MeetingStatus


def _context_file(relative: object) -> dict[str, str] | None:
    """Only explicitly linked Here Dev text files under the user's context directory."""
    if not isinstance(relative, str) or not re.fullmatch(
        r"[\w-][\w -]{0,59}/Contexto-[\w -]{1,80}\.txt", relative
    ):
        return None
    folder, name = relative.split("/")
    if folder.endswith(" ") or Path(folder).is_reserved():
        return None
    try:
        directory = Path.home()
        for part in ("Documents", "Here-Dev", folder):
            directory /= part
            info = directory.lstat()
            if not stat.S_ISDIR(info.st_mode) or (
                getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ):
                return None
        path = directory / name
        info = path.lstat()
        limit = 64 * 1024
        if (
            not stat.S_ISREG(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or info.st_nlink != 1
            or info.st_size > limit
        ):
            return None
        with path.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            if not os.path.samestat(opened, info) or opened.st_nlink != 1:
                return None
            data = stream.read(limit + 1)
        if len(data) > limit or b"\0" in data:
            return None
        return dict(context_file=name, text=data.decode("utf-8-sig"))
    except (OSError, UnicodeError):
        return None


def project_context(
    projects, get_meeting, project_id: str, *, exclude: str | None = None
) -> list[dict]:
    """Read eligible active revisions and the project's optional local task file."""
    if projects is None:
        return []
    entries: list[dict] = []
    members = projects.members(project_id) if hasattr(projects, "members") else {}
    for mid in projects.shareable_ids(project_id):
        if mid == exclude:
            continue
        if len(entries) == 40:
            break
        detail = get_meeting(mid)
        meeting = detail.meeting
        if meeting.status != MeetingStatus.COMPLETED or not meeting.active_revision_id:
            continue
        revision = next((r for r in detail.revisions if r.id == meeting.active_revision_id), None)
        if not revision or not revision.raw_text.strip():
            continue
        transcript = _spoken(revision.raw_text)
        index = members.get(mid, {}).get("memory_review")
        entries.append(
            dict(
                meeting_id=mid,
                title=meeting.title,
                started_at=meeting.started_at or meeting.created_at,
                text=transcript[:50000],
                memory=recall(transcript, revision.id, index),
            )
        )
    note = None
    if paths.is_development():
        note = _context_file(projects.project(project_id).get("halo_context_file"))
    allowed = set(projects.shareable_ids(project_id))
    entries = [entry for entry in entries if entry["meeting_id"] in allowed]
    if note:
        entries.append(note)
    return entries
