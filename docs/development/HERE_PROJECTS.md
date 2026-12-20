# Local projects

## Workflow

Home opens on **General**. Create a project with **+ Proyecto**, or use
**Editar** to change its icon, color, favorite status, recording goal,
summary template, glossary and estimated transcription costs. Favorites
precede other projects. Within each group, recently selected or configured
projects come first. Capture and Library share one selection. The selection
is locked during active work.

Library combines the project filter with existing search and filters. Its
organizer can reassign meetings, store private notes and tags, mark favorites,
assign voices, set meeting-specific participant aliases and group recordings.
A group is a shared identifier for filtering. It does
not splice files, rewrite transcripts or move audio. **Memoria** opens the
local [project reader](HERE_PROJECTS_MEMORY.md). Its recent questions are
stored independently for each project. With several projects, **Preguntar**
limits requests to meetings in the current project and filters historical
answers by their source meetings. See also the
[capture controls](HERE_PROJECTS_CAPTURE.md) and
[audio tools](HERE_PROJECTS_AUDIO.md).

In Here Dev, [right-click selected meetings](../../README.md#library-selection-in-here-dev)
in **Biblioteca** to export or delete them. **Juntar en un Markdown…**
saves one document in list order and leaves recordings and groups unchanged.

## Persistence and migration

Catalog migration 4 adds projects and project_meetings to the existing SQLite
library. It uses the existing transaction, checksum and managed backup
mechanism. An older client may reject the newer schema. Do not downgrade a
live catalog by editing its schema version.

- General has the stable ID general. Other project IDs are UUIDs. Project
  names must be unique under SQLite NOCASE and have at most 60 characters.
  Settings are local JSON, including the selected source, capture preferences,
  glossary and recent local search questions.
- An existing meeting without an explicit assignment belongs to General
  through a left join. The migration does not copy meetings or rewrite the
  original files. Each meeting has at most one membership row. Metadata,
  estimated charges and highlight bounds follow the meeting on reassignment.
- Reads skip suppressed and deleting meetings. Deleting a meeting cascades
  to its membership row, including notes, highlight metadata and estimates.
  Project preferences and questions are independent of the meeting.
  **Borrar historial** clears the questions. Keep in mind that a question
  itself can contain personal information.
- Projects are local library metadata. Existing portable exports do not serve
  as project backups. A clip marked private does not erase original media or
  revoke an earlier transmission. The desktop checks private markers before
  provider questions, extraction and whole-meeting exports. Manual access to
  the original files and other clients remain outside these UI checks.

## Integration contracts

MainWindow.capture_options() returns project_id, mode, interval_seconds,
glossary, goal, remaining_seconds and local controls. See the capture notes for
the timing limits. Use the same selection for capture and tray starts.
MainWindow.accept_live_text(text) consumes cumulative confirmed text.
MainWindow.memory_ingested(meeting_id) queues assignment and local enrichment
after MEMORY_INGESTED. A manual title takes precedence. Enrichment uses the
active transcript where available.

In Here Dev, `auto_title` ranks up to 32 sentences from the first 6,000
characters locally. Repeated terms, decisions, tasks and blockers help
identify the topic after greetings or sound checks. Recurring calculations
can share the title with a topic such as expenses. A date, year range or
offer such as “3 por 2” can remain part of a longer subject. Suggested
titles are limited to 80 characters.

MainWindow.project_meeting_ids() reads the selected project from disk.
Background code can use ProjectStore.ids(project_id) with the captured
identifier and the adapter's root admission. For external assistance, use
ProjectStore.shareable_ids(project_id) to exclude entire meetings with
private marks before sending context. An empty tuple is an empty
scope. It must never implicitly broaden to the full catalog. IDs represent
membership only. They include meetings with private fragments. Use the
redacted project reader for local context and exclude private meetings
from external requests. For Halo,
connect highlightRequested to MainWindow.mark_moment(). Both the overlay and
Home emit assistantRequested without arguments. Capture engine dispatch,
assistant behavior and the final application signal connections belong to
the combined integration.

## Cost model and limits

The editable estimate starts at USD 0.006 per minute as a user-adjustable
assumption. It is independent of provider pricing and invoices. ProjectStore
accumulates duration-based estimates on meeting rows. Changes to the rate
affect future charges. Moving or deleting a meeting changes the corresponding
project totals. The limit is therefore a local planning aid. It excludes
assistant activity, questions, provider retries and actual invoice rounding.
A zero limit is unlimited. A zero rate cannot produce a timed budget.
When the remaining estimate provides no whole second of remote capture,
Home refuses the start. Local and audio-only recording remain available.

## Evidence

Focused tests use temporary catalogs, fake controllers and synthetic sessions.
They check implicit General membership, persistence across reopening, switching
projects, moving a meeting without altering its original, and the real catalog
deletion path with a direct check for leftover project rows. The old migration
and ownership checks remain in force. Full integration, packaging and hardware
acceptance are separate gates.
