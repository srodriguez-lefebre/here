# Project memory

Open **Memoria** from the library. The reader loads the selected
project in a background job through `ProjectStore.iter_project`. It uses the
active transcript revision and excludes suppressed meetings. A new dialog reads
a fresh snapshot. No model, external service or second transcript index is
needed.

## Evidence and privacy

Each excerpt carries meeting, revision and segment identifiers. **Ver fuente**
navigates to the original segment. A raw revision without segments opens at
meeting level. Unknown recording dates stay unknown. Times are displayed only
when present on the source.

For meetings with private intervals the reader omits the title, untimed
segments, segments with invalid bounds and every segment overlapping a private
interval. Malformed private bounds suppress the affected meeting. Raw revision
text never fills a redaction. The project history stores up to 20 distinct
questions. **Borrar historial** clears them. Choosing an earlier question runs
it against the open snapshot. Moving or deleting a meeting does not copy an
answer into project settings.

## Reading the results

- **Resumen acumulado** selects representative sentences per meeting and
  category in template order. A meeting with no matching section contributes its
  first excerpt. The general template follows the recording goal.
- **Línea de tiempo** lists decisions, tasks, blockers, changes and questions
  by date and fragment order. **Preparar próxima reunión** pairs the twelve
  latest such excerpts with follow-up questions.
- **Tareas y plazos** retains the original wording. Explicit patterns such
  as “Ana debe enviar los costos el lunes” surface a possible owner and
  deadline. Relative dates stay relative. Verify any assignment and its
  current status against the source.
- **Consultas** ranks sentences by shared concepts weighted by inverse document
  frequency. Local Spanish synonym groups and glossary lines such as
  `MVP = prototipo` or `MVP: prototipo` allow matches without literal overlap.
  Unrecognized expressions depend on word overlap. The search can miss
  paraphrases and category suggestions can misread negation.
- Local title suggestions skip opening greetings. Local meeting and clip
  summaries select up to four sentences, prioritizing action items and other
  categorized sentences. Suggested tags use frequent normalized words.

## Synthetic checks

`tests/test_project_memory.py` exercises greeting removal, concept and glossary
matching, citations, time boundaries, missing timing, template selection,
history reuse and clearing. A temporary catalog with a synthetic WAV and a fake
transcriber checks reassignment and private exclusions. The dialog was also
inspected offscreen using the desktop stylesheet and Segoe UI. This evidence
does not certify hardware, provider quality or packaging.
