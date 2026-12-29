# Product acceptance evidence

Every row is open until the named run and inspectable result are recorded. Automated
fakes prove software contracts, not physical hardware or provider accuracy. Test data
must be synthetic; credentials and private conversations never enter evidence files.

| Milestone | Acceptance requirement | Evidence required | Current state |
|---|---|---|---|
| M1 | Both default Windows sources captured at 44.1/48 kHz | Actual device/format and WAV frame/duration report | Short actual two-source capture passed; long run omitted by user |
| M1 | Two-hour meeting without unbounded growth or unexplained gaps | Frames/known markers, peak memory, disk, queue and final artifacts | omitida por ruling 5; no ejecutada ni aprobada |
| M1 | Pause/resume audio timeline, destructive cancel and saved exit | Qt and Windows synthetic marker runs | Short native pause/resume and paused save-exit passed; synthetic restart/exit barriers passed; no repeated installed capture claim; long run omitted by user |
| M1 | Provider/timestamps and diarization | Synthetic real-provider run and segment output inspected | Single/multiple-source TTS smokes passed; long transcription/diarization omitted by explicit user instruction |
| M1 | Failure/crash/network/disconnection/disk-pressure recovery | Fault-injection plus bounded hardware run | PR12 faults, writer/publication process kills and helper-owner death passed; native recoverable saved failure passed; no repeated installed fault matrix claim; long run omitted by user |
| M1 | Installed application opens, records and uninstalls | Fresh Windows installation and bundled-runtime smoke | Incorporated-source `1740b2d` local Windows 11 frozen GUI/CLI, Start launch, active-update refusal, reinstall/uninstall and data preservation passed; recording retains earlier source evidence; distribution peer review/clean hosted package CI/merge pending |
| M2 | Identity/relations/revisions and lifecycle durable | SQLite constraints, restart, migration and crash boundary tests | Nivel 2. `M2B-T4-R1-FULL-4e1b2ce-20261106` (1043 pases) y CI `43461764790` (1273 pases). Revisión independiente y PR #25 mergeados. |
| M2 · criterio 2 | Grabación, archivo y retry comparten persistencia de aplicación | CLI delega a SessionProcessor, artefactos y fallos compatibles | Nivel 2. Focos de tarea 2 y `7bfd0cb` (26 casos), CI A `42155415514` y CI B `43461764790`. |
| M2 · criterios 6–7 | Segmentos nullable y pausa sin desplazar el WAV | Cinco recorridos con proveedor fake, procedencia y seek de marcas en WAV sintético | Verificados automáticamente en focos de tarea 2 y catálogo implementado en tarea 3; full4 y review técnica final aceptados; sin certificación de captura/proveedor |
| M2 · criterio 8 | Migración transaccional, backup administrado y rechazo de esquema futuro | FK/integrity, rollback de DDL y snapshot SQLite API con WAL comprometido | Verificado automáticamente en local: M2A-T1-LOCK-GREEN-20261105 y M2A-T1-FINAL-20261105, más CI final A980/2/307,46 s |
| M2 · criterio 14 | Busy tipado y acotado, sin trabajo de proveedor/archivos en transacción | Segunda conexión real con bloqueo de escritura y EXCLUSIVE sobre lecturas | Nivel 2. `M2A-T1-LOCK-GREEN-20261105`, `r62-green-3-61a5088c` y `b5-full2-six-failures-focus-6e5183bb`, confirmados en CI `43461764790`. |
| M2 · criterio 15 | Suite completa en CI de Windows sin credencial real ni display | Corrida hospedada sobre el head exacto del PR M2 B | Nivel 2. CI `43461764790` pasó 1273 pruebas y omitió dos smokes de wheel, que pasaron en la corrida no editable. Head `55d68e2`. |
| M2 | Deletion clears managed memory without resurrection | DB/FTS/files/backup inspection after restart | Nivel 2 en `r62-green-3-61a5088c` (110 pases) y CI `43461764790` (1273 pases). Incluye la matriz R42 de kill/reinicio y orígenes externos. Revisión independiente y PR #25 mergeados. |
| M2 · 0.3.0 | Installed wheel and Windows package | Fresh wheel and stable installer artifact with checksums | Nivel 2. `m2-030-wheel-a4e464a319f7-a98d6f06` pasó 4 smokes. Package `43461764783` pasó la instalación estable con datos sintéticos y publicó el artefacto `14056018512`; sus seis hashes fueron verificados. |
| M3 | Listing/filter/search and original moment navigation | End-to-end Qt selection and seek plus real WAV marker playback | Cerrado en 0.4.0 con PR #30, merge `7239ba64`. Suite local `m3-b-r76-full-063d974`, CI Windows `46039586001` y paquete `46039585947` de nivel 2. Seek aceptado por R78 a partir de `m3-b-seek-912f63f-20261127` (nivel 3) y equivalencia comprobada (nivel 2). |
| M3 | Large library remains responsive | 1,000 meetings/100,000 segments benchmark and event-loop check | M3 A cerrado a nivel 2 por PR #28, merge `a1a8362`. Gates locales en `7b04f76`: 397,395940002 ms p95 (5+40 válidas) y heartbeat Qt de 9,462 ms. CI Windows `46032934133` y paquete `46032934126` verdes en el head exacto revisado `3a9cc11`. En M3 B, `063d974` pasó con 395,381 ms p95 y 13,2683 ms de heartbeat. |
| M4 | Multi-meeting answers/extractions with valid evidence | Source-resolution and semantic synthetic corpus, provider smoke | Open |
| M4 | Uncertainty/injection/cancellation/deletion remain honest | No-evidence, invalid-citation, concurrent delete/redaction tests | Open |
| M5 | Offline first run, settings, tray/startup and safe exit | Qt, process concurrency and Windows settings tests | Nivel 2 de M5 A en PR #36, CI 46666741965 y paquete 46666742024. El primer inicio instalado en máquina limpia queda para M5 C. |
| M5 | Portable data including optional audio and citations | Export/import on a fresh root, hashes and hostile ZIP tests | M5 B integrado en `b4f07a5` (PR #38). Niveles 1 y 2 en `05ed02b`, CI 46697090181 y paquete 46697090102. El smoke de exportación/importación del 1.0.0 instalado queda en nivel 3 de M5 C. |
| M5 | Install/update/uninstall preserve user memory | N to N+1 installation and separate uninstall test | Nivel 2 del paquete 0.5.0 de M5 A en 46666742024, con canario sintético. Nivel 3 de instalación limpia y upgrade 0.2.0 a 1.0.0 pendiente en M5 C. |
| All | PR groups reviewed and merged | PR URLs, reviewed heads, CI and merge SHAs, applicable review threads | M2 A mergeado en `53712c5` (PR21), M2 B en `b4b3d1b` (PR25). M3 A mergeado en `a1a8362` (PR28). M3 B mergeado en `7239ba64` (PR30). M4 A mergeado en a626190 (PR32), M4 B en ad110cc (PR34) y M5 A en a417059 (PR36). M5 B mergeado en `b4f07a5` (PR #38). M5 C sigue pendiente. Ruling 64 omite Copilot. |

## Checkpoint de integración M3 A · 2026-11-13

El candidato `31488693152067ae58eeacec08f0b01f47085fe4` reunió búsqueda y
Biblioteca. La revisión independiente reprodujo duplicados FTS, un cursor de
consulta larga que el propio servicio rechazaba y el uso de otro catálogo
durante la recuperación del adaptador directo. Los tres hallazgos tienen
corridas RED y GREEN focales. Queda pendiente la suite completa sobre la
integración corregida.

| Corrida y fuente | Resultado de nivel 2 | Alcance |
|---|---|---|
| `r63-query-benchmark-1` en `ca80f49`, fuente `64013ade` | Falló. p95 879,4833999891125 ms frente a 500 ms. Mediana 809,5637999940664 ms, cinco precalentamientos y 40 consultas medidas. | Fixture sintético original de 1.000 reuniones y 100.000 segmentos. XML SHA-256 `94F2CEA4A1025D397B3B618D49D57B601246DB3890B7756A527E5DB6E825EBD8`. |
| `r52-b-r58-integrated-1` en `2ece845` | 107 pasan, 52,308 s en XML. Heartbeat máximo 7,6934 ms, 1.894 ticks y ocho consultas entregadas, con todos los workers drenados. | Windows 11 10.0.26300, AMD64 Family 25 Model 80, 16 CPUs lógicas, Python 3.13.15 y Qt 6.11.2 offscreen. Ejercitó la búsqueda bajo R50, el render y el drenaje sobre el fixture 1.000/100.000. XML SHA-256 `97013543102B24FA907A9B8E41A34B3B6436C3EA77FBAF4A8520018B0662275B`. |
| `task-2-delete-ack-green-1` en `d8fb75b` | 2 pasan, 5,438 s en XML. | Una página tardía y un detalle tardío quedan invalidados tras el borrado. XML SHA-256 `9B1C89FFFA3307496EFFAA92450E32774254D0C49214CE57F3E10197031E10FD`. |
| `m3-final-functional-1` en `3148869` | 1.538 pasan, 19 fallan, 21 omitidos, 769,32 s. | El lanzador fijó `TRANSCRIPTIONS_DIR` (nueve fallos) y `HERE_SETTINGS_FILE` (dos), y dejó `HERE_R61_ORACLE_PATH` presente con valor vacío (ocho). XML SHA-256 `BD72E33597A46AA414FFF4AA1E7671CA1E18DCAD896D39AD63CADB010CD26E1C`. |
| `m3-review-environment-focused-1` en `3148869` | 31 pasan, una omisión intencional de captura de oráculo. | Los 19 casos previos pasaron sin cambios de código y con las variables corregidas. XML SHA-256 `7B09CD7759DDBFB4154B60F3D42E781812BC2762D69BE37515446AAF71A879AD`. |
| `m3-review-search-red-1` en `b146aae` y `m3-search-correctness-green-1` en `0c0f77b` | Tres fallos esperados en RED. En GREEN 260 pasan, una omisión intencional de captura de oráculo. | Deduplicación con rangos iguales y distintos, continuación larga, cursores v1/v2 y oráculos de generación. XML GREEN SHA-256 `11938D6CABBDED3CD45EB31B3ED82C84E77FE8F9201AD95BB1C8F6087BC70208`. |
| `m3-review-adapter-red-1` en `7c73be5` y `m3-adapter-root-green-1` en `064b339` | Dos fallos esperados y un pase fake en RED. En GREEN 32 pasan. | Recuperación con catálogo inyectado y regresiones de R52, ACK, Qt y entrypoint. XML GREEN SHA-256 `6626B3ABE22C23AB43FD4E4CFDE92FDC2D30C143CBD89B57ED99BC95195D5C44`. |

Cada corrida conserva el alcance de su fuente. El p95 y el heartbeat se
midieron en fuentes distintas. Quedan pendientes la suite completa del
candidato integrado, el seek real y la aceptación de M3. Sin nueva
certificación de nivel 3.
Dos horas sigue **omitida por ruling 5**.

### Diagnóstico aislado R66

El worktree de diagnóstico partió de `ca80f49a4427c1a047cac4c06d7d16c606560c88`.
La primera corrida de controles por argumentos dio 264 pases y cuatro fallos.
Los cuatro esperaban un error al invocar una función desde una vista TEMP.
La corrección ajustó esa expectativa del arnés. Los resultados conservan
alcance diagnóstico, con los desempates de tipos y la integración en el
producto pendientes.

| Corrida | Resultado | XML SHA-256 |
|---|---|---|
| `m3-native-argument-controls-2` | 268 pasan en 60,46 s. | `D03FC477E9BC3D71510A735BCDCA80C5A98D5A6462AE1C62F43BE0232C4C228D` |
| `m3-native-subquery-controls-2` | 268 pasan en 68,20 s. | `101CF4910CB6296FB9047F70AC26759FBCA4B979F472055B143BD9667F2939D7` |
| `m3-native-subquery-p95-2` | Falló. p95 621,3700499982224 ms frente al límite de 500 ms. | `16FC1A7061EE45BDB835564434DE5E8FBC6EAF12AFF79421223252B3CCA77A18` |

El p95 usa cinco precalentamientos y 40 consultas medidas sobre el corpus
original de 1.000 reuniones, 100.000 segmentos y 98.901 documentos FTS, con
220 registros R50 y 221 IDs suprimidos. Los logs y XML están en
`.superpowers/sdd/M3_SEARCH_PLAN/` del worktree del chat M3 A. Los controles
son evidencia de nivel 2 para el diagnóstico. El criterio de rendimiento
del producto sigue abierto con el mismo umbral.

El PR documental [#27](https://github.com/srodriguez-lefebre/here/pull/27)
mergeó en `94e175f` desde `dbc9d16`, con evidencia de nivel 2 para ese head.
M3 B conserva pendiente el despacho de implementación sobre el PR revisado de A.

## Cierre de M2 · 0.3.0 · 2026-11-13

Nivel 2. PR #25, head `55d68e2`, merge `b4b3d1b`. El full local corregido
`b5-full2-ec572046c277-38b8014c` pasó 1257 pruebas con 18 omisiones, incluidas
16 por privilegio local de symlinks. CI ejecutó esas 16 y omitió los dos smokes
que pasaron en el wheel instalado. [PR #25](https://github.com/srodriguez-lefebre/here/pull/25) ·
[CI Windows](https://github.com/srodriguez-lefebre/here/actions/runs/43461764790)

| Criterios de M2 | Corrida y alcance |
|---|---|
| 1, 3–5 | CI `43461764790`: identidad, revisiones activas e históricas, import idempotente y dos identidades con audio idéntico. |
| 2, 6–7 | `M2A-T2-FINAL-20261105` y CI `43461764790`: productores, segmentos con tiempos nulos y offset de pausa sobre WAV sintético. |
| 8 | `M2A-T1-FINAL-20261105` y CI `43461764790`: integridad, FK, migración, backup y esquema futuro. |
| 9–10 | `r62-green-3-61a5088c` y CI `43461764790`: kill, replay local, conservación de evidencia y aviso de catálogo pendiente. |
| 11–12 | CI `43461764790`: matriz R42 de barrera, purga y reconstrucción, FTS, backups, WAL y origen externo. |
| 13 | CI `43461764790`: rutas inseguras y aislamiento de entradas vecinas, con symlinks y junctions. |
| 14 | `b5-full2-six-failures-focus-6e5183bb` y CI `43461764790`: Busy, traducción SQLite y liberación de la vista. |
| 15 | CI `43461764790`: 1273 pasan, 2 omisiones de wheel, 456,71 s. `m2-030-wheel-a4e464a319f7-a98d6f06`: 4 pasan, 10,46 s. |
| 16 | PR #25 contiene README, arquitectura, plan, notas de versión y corridas nombradas. Package `43461764783` verifica el artefacto 0.3.0. |

La instalación hospedada del paquete es verificación automatizada con datos
sintéticos. La máquina Windows independiente, captura física y proveedor real
conservan sus filas de M5. Dos horas sigue **omitida por ruling 5**.

## Checkpoint B-R59-PRODUCER / M3-R61 — 20261106

Evidencia posterior al checkpoint b8d35fa y contrato R62 de DELIVERYdd59c82;
no nuevas corridas de este autor, no resultados sumados para fabricar un full.

### B: reader R59 verificado, handoff writer aún pendiente

Productor DIRTY/uncommitted service SHA256
`5926969BA9466288AC1F1A96EACE91CC7ED677A944A0128CC6736D44BA8038E4`, test estilizado
`F70551A820D2568196DB0A88996AFF08D559341F11D75DF948F7C72367DB04E6`.
Ejecución en `b5-w2-red/here`/HEAD05c9fed, con65 fuentes copiadas mecánicamente
desde MAIN y71 pins/0mismatches: el source Git624 del runner es solo BASE, no los
bytes del productor ejecutado. No se atribuye GREEN al test originalAC636.

| Corrida nombrada | Resultado observado | Alcance y límites |
|---|---|---|
| task-5-r59-producer-green-2 ·20261106 | 40 pasan/0F/0E/0S/13,85s; XML40/interno13,818s; exit0 | Archivo completo del reader/módulo/delegación, aliases/legacy, errores exactos del caller, Busy/recursos y contender real de exclusión; no consumidor W3 ni handoff writer |
| task-5-r60-scope-controls-1 ·20261106 | 4 pasan/11,55s; XML4/0F/0E/0S/interno11,520s; exit0 | WTm2-native-owner-red, sourceC20E/test814BF580;71 pins/0mismatches y release28939. Foreign SQL, unknown sin SQL, complete+unknown nuevo y pre-barrier sin rechazo global; controles de primer pase, no RED inventado ni resultado sobre5926 |
| task-5-r59-w3-partial-1 ·20261106 | 7 pasan/11,33s; XML7/0F/0E/0S/interno11,266s; exit0 | WT b5-w3-red, source5926/C234, siete casos originales W3/C5; GLOBAL RELEASE10689, sin timeout. Review acotada pendiente y writer R62 abierto; no SOURCE COMPLETE ni aceptación del consumidor completo |

El apéndice vigente de `task-5-r59-producer-review-report.md` declara productor
R59 SPEC/calidad APPROVED con GREEN2 y0 hallazgos nuevos; sucede a su encabezado
histórico NOT_RUN. GLOBAL RELEASE53479 precedió lectura/reportes. Consumer
`C2349242B4766FCED54FA63B21A6D66A05631C0D577FAAB81DC3359B5A337387` sigue parcial:
un marker None/opaco realmente unmapped no prueba un lease. R62 fija WRITER del
mismo servicio/root, fuera del read guard, exclusión/revalidación antes de material/
marker y reuso privado ya locked; su RED independiente está asignado. Los40
pases del reader no prueban ese writer ni aceptan consumer/W3/C5/Task5/B/M2.
`task-5-r60-scope-controls-actual-1-report.md` confirma los cuatro cuerpos completos,
dos hijos síncronos exit73 y GLOBAL RELEASE28939 antes de análisis. Su snapshot
C20E es independiente de5926/C234/R62; recibo del mismo reviewer aún separado.
R62/dd59c82 tiene APPROVED estático en el análisis raíz, no GREEN de su writer.

### M3: controles R61 y oráculo real, p95 original fallido

WT `m3-search-green/here`, HEAD `2e69c117c66f2ed1763b4e507c76947729dd9647`, src
`04f3fd9802b378efc588df393d92e238915f203f`, tests
`1ebd4f67002a13300f454e18dcb49580d9d416e0`, config
`7143d4deff5acb55e524baa5ee15c101bce9b3b5`. Existentes10+240 corrieron antes en
HEADab837/testsa2ac con la misma producción04f3/config7143 y helpers originales;
se conservan como corridas distintas, no repeticiones sobre2e69 ni source primary.

| Corrida nombrada ·20261106 | Resultado observado | Alcance y límites |
|---|---|---|
| r61-generation-controls-1 | 10 pasan/4,95s; XML10/0F/0E/0S/interno4,829s | Controles existentes sobreab837/source04f3, no un RED nuevo |
| r61-regression-1 | 240 pasan/52,48s; XML240/0F/0E/0S/interno52,394s | Search/fallback/guard/facade/scale, selección acotada, no full |
| r61-baseline-capture-1 | 1 pasa/1,78s; XML1/0F/0E/0S/interno1,656s | Captura REAL old7821/sourcee198/queryf303; medición baseline, no equivalencia del candidato. Freeze posterior solo data08e15/blob657c, oráculo SHA11E2CF6B75992CE2863FDC9E0F485A48BB1142FFE3C57707C89CFC046F671718 |
| r61-row-controls-1 | 8 pasan/1,96s; XML8/0F/0E/0S/interno1,912s | En2e69, capture node DESELECTED explícito, cero skips; siete vectores reales bytes/digest/error/factory y cursor viejo público.84 bindings invariantes; primer pass es control, no RED inventado |
| r61-query-benchmark-1 | 1 falla/49,08s; XML1/1F/0E/0S/interno48,730s; exit1 | Cinco warmups+40 consultas públicas correctas, p95 inclusivo848,6797799909255ms FALLA requisito<500ms; muestras completas, no fallo de setup ni medición parcial |

Benchmark original sin instrumentación, mismo corpus físico1000/100000/98901FTS,
220 registros/221 IDs y44 hits esperados; setup11,002631799987284s fuera del warm.
Los84 bindings y siete hashes de source/input emitidos por el test permanecieron
iguales; recomputación p95 coincide, ningún outlier excluido ni rerun. Release
GLOBAL92885 precede análisis. R61 no estaba integrado en primary al reporte;
R58/source12774 max8,9216ms aprobado conserva otro snapshot/scope, sin pase
combinado R58/R61 ni reinterpretación de los fallos1303/902/848. Propuesta query
posterior es solo texto; R52 UI RED en preparación no prueba handoff aceptado.

Reports/raw en los ledgers respectivos: `task-5-r59-producer-green-2-actual-report.md`,
review productor y `r59-unmapped-marker-writer-handoff-analysis.md`; M3
`r61-existing-verification-report.md`, `r61-baseline-capture-1-report.md`,
`r61-row-controls-1-report.md`, `r61-query-benchmark-1-report.md`. Hashes actuales:

| Artefacto | SHA256 |
|---|---|
| task-5-r59-producer-green-2.log / .xml | `4EDED2E519879F469A346D2E594FF37A3004A686616DE92421D4D279D11613D2` / `91049799F5F095D85FA4087AE88630ADA3656F8554FA0EC6698CC40CF588F0F0` |
| r61-query-benchmark-1.log / .xml | `EE3B28D357AFE5D8E35DD9775C6C91BB3E8348D6CBFEC939FFD449B0736C38E5` / `0FC076C9B1EC36C8CAE1FAEFA05AAF2EB651ACEE3E8B78D82204D952F7162EE5` |
| r61-query-benchmark-1-measurements.json | `1D345294F931214C359988B74FB9980451E47F2386D3DEF944570F84F55F4AFB` |

Implementado/verificado automáticamente solo en esos scopes; sin certificación
de hardware/proveedor/instalación limpia, sin full/types/grupo/hito/versión nueva.
La prueba de dos horas sigue **omitida por ruling 5**, no aprobada.

## Checkpoint M3-R58-UI-2b66246-20261106 — dos corridas independientes

Ejecución real en `C:/Users/savar/.codex/worktrees/m3-ui-implementation/here`,
HEAD `2b66246198965eaca7a3df5d326837f4851b8942`, src
`12774a1e6702ab943934280d05d0de6897e8378d`, tests
`a2acb894f96523dae6e871fc65a9e13d6c7eb4e5`, config
`7143d4deff5acb55e524baa5ee15c101bce9b3b5`. No fue una corrida de primary31e9;
la fuente todavía no estaba integrada allí al emitirse el reporte. Los83 pins
reales de ese checkout permanecieron iguales antes/después, incluidos los EOL
distintos ya declarados; no se normalizaron fixtures ni se trasladó evidencia.

| Corrida nombrada · fecha20261106 | Resultado observado | Alcance y límites |
|---|---|---|
| r58-ui-focus-1 | 44 pasan/0F/0E/0S/16,36s; XML44/interno16,294s; exit0 | Archivos UI library/lifecycle sin cambiar tests: callbacks obsoletos, latest-before-old-finish, consumidores R48/título/Busy/Retry y cierre real de workers; no suite completa |
| r58-ui-heartbeat-1 | 1 pasa/0F/0E/0S/23,56s; XML1/interno22,725s; exit0 | Nodo original sin observer: ocho SearchPage callbacks y ocho render/drain completos, IDs3–10, errors=[], drained=True. Assertion estricta<50ms alcanzada y aprobada en este snapshot |

Gate real con1000 reuniones/100000 segmentos,220 registros/221 IDs suprimidos con
alias; mismo controller/adapter/MemoryService y raíces sintéticas. Timer completo:
1788 ticks,1790 puntos/1789 gaps,8941,6032ms de ventana, máximo8,9216ms; propiedades
crudas y recomputación exacta retenidas. Setup11,5722745s queda fuera de esa ventana.
Host exclusivo/offscreen/key sintética; opt-in solo para el nodo final. Los dos
checks Ruff/formato previos pasaron, sin cambios de fuente/tests/fonts/flujo/
timeout/threshold. Release GLOBAL inmediato tras sesión66172 y cierre de workers.

Reporte completo y artefactos bajo `2710/here/.superpowers/sdd/M3_SEARCH_PLAN/`:
`r58-ui-verification-report.md`, logs/XML de los dos nombres de corrida, métricas
y bindings pre/post. SHA256 inspeccionados:

| Artefacto | SHA256 |
|---|---|
| r58-ui-focus-1.log | `9A99F4EB58BFAD8A3C1B53CFC1B61795240FAB1DA4CDBAE57F7C3EE94BDD3DF8` |
| r58-ui-focus-1.xml | `8EBE316ED7EB1EC780D0430E0DDCC46CBD6FD70B69590F18130E823480E7C0F8` |
| r58-ui-heartbeat-1.log | `BBFAAF3AA7C73240238E99D04D551A174EE77DA69A4694943BA157B61BA23956` |
| r58-ui-heartbeat-1.xml | `45DE1541E507541903E4BA5CBFD697EDAB5265253A3D1F10624CFA5BADC187F1` |
| r58-ui-measurements-1.json | `5CD9E1487C8255121805096AB49D2AAAC1196F543A0A95E55932079EBE7782AA` |
| r58-ui-validation-1-pre-bindings.json | `7BD7B651671C158711355CFA6D9BD809102496AC9E678B228E41AB0B4CFBE008` |
| r58-ui-validation-1-post-bindings.json | `28307902E2A3B009DC3A46A19B7DEE5426128A3DA724AEAE1CBD16AE22329665` |

Nivel implementado y verificado automáticamente para este gate; la review posterior
`r58-ui-review-report.md` APRUEBA el suplemento R58 acotado en el mismo2b/source12774,
sin Critical/Important/Minor, sin integración ni cierre Task2. Page/page, título/read, cross-view y ownership externo mantienen sus
límites. Las dos corridas no se suman a un full ni prueban integración B5/global.
Se conservan los fallos históricos de performance/UI y sus bases: el p95 R55
902,413285ms sigue FALLIDO<500ms; ningún perfil diagnóstico es aceptación p95.
R61 solo autoriza trabajo de fuente query sobre representación local del cursor
y equivalencia de bytesv2, sin p95 nuevo. Full/tipos/hosted/Task2/grupo/M3 abiertos;
sin certificación de hardware/proveedor/instalación limpia ni cambio de versión.
La prueba de dos horas permanece **omitida por ruling 5**, nunca aprobada.

## Checkpoint local B5 y performance M3 — 2026-11-06

**Snapshot histórico anterior a mypy-v2 y a las corridas R55.** Los resultados
posteriores aparecen en la tabla actual y STATUS; los pendientes de este bloque
describen aquel momento y no anulan ni transfieren evidencia posterior.

Este checkpoint registra corridas existentes, no una nueva ejecución de docs.
Los nombres de la tabla son los stems reales de sus logs/XML, con fecha20261106.
Los resultados son independientes: no se suman para inventar una suite completa.
Fuente/version vigente0.2.0; B/M2 y M3 siguen abiertos, sin aceptación de0.3.0.

### B5: ownership, staging y compatibilidad R52/R54

Fuente exacta `624be55f2101450e458824739de8c8bfb80d0ba5`, src
`d4575d1a70a2fb2579acb669012cfb8510caa1d5`, tests
`c0a23fdec146fdeb9eeb1eb6d5ffe6e1d1672d0b`. La misma re-review independiente
`task-5-r52-r54-fix-2-re-review-report.md` declara R54-R1 ADDRESSED, SPEC/calidad
APPROVED solo en `aa16784..624be55`, sin nuevos Critical/Important/Minor. No es
review global de Task5, transferencia R52 a consumidores ni cierre del grupo.

| Corrida nombrada · fecha20261106 | Resultado observado | Alcance y límites |
|---|---|---|
| task-5-r52-r54-fix-2-green-1 | 9 pasan/0F/0E/0S/5,49s; XML9/interno5,422s | Cuatro variantes de referencia staging dot/case y cinco controles; bytes, owner real, row/outcome, orphan genuino y before-stage con exit73. No repetido dentro de los cinco focos v2 |
| task-5-r52-r54-native-v2 | 31 pasan/4 skips/22,82s; XML35/0F/0E/4S/interno22,715s | Dos archivos native-owner/tail; cuatro symlinks sin privilegio omitidos, no aprobados |
| task-5-r52-r54-corecompat-a-v2 | 98 pasan/5 skips/99,03s; XML103/0F/0E/5S/interno98,925s | Borrado/FTS y cinco nodos CLI de delete/reindex; cinco symlinks sin privilegio omitidos |
| task-5-r52-r54-corecompat-b-v2 | 47 pasan/29,45s; XML47/0F/0E/0S/interno29,342s | Reconcile/rebuild, participantes/lineage y nodos de recuperación; foco de compatibilidad, no toda la suite |
| task-5-r52-r54-service-full-v2 | 13 pasan/9,66s; XML13/0F/0E/0S/interno9,391s | Archivo test_memory_service completo, incluidos cinco cortes reales before-stage/after-rename/before-commit/after-commit/before-complete; no full de producto |
| task-5-r52-r54-guard-remainder-v2 | 20 pasan/37,16s; XML20/0F/0E/0S/interno36,203s | Recovery/privacy/legacy/group y dos nodos de ownership; no cobertura exhaustiva de consumidores |

Los cinco comandos v2 finalizaron exit0 secuencialmente bajo grant exclusivo,
offscreen/key sintética/raíces temporales y `.env` ausente; sin proveedor ni datos
privados. XML/logs permanecen en `faab/here/.superpowers/sdd/M2_LIFECYCLE_PLAN/`.
`task-5-r52-r54-validation-v2-results.md` y
`task-5-r52-r54-fix-2-immutable-checkpoint.md` vinculan los árboles, comandos y
hashes; lectura de los cinco logs/XML confirma sus conteos/tiempos y omisiones.
Las nueve omisiones son de privilegio symlink, no pases ni certificación.

Se conserva la procedencia previa: RED real4F/3,31s sobreaa167, distinto del
intento4F/3,03s por falta de import json en el arnés; GREEN7 y native35/compat2
anteriores mantienen sus fuentes y fallos. Ningún resultado anterior se relabela
como ejecución de624. La higiene/tipos/full finales B5 no tienen resultado
conocido en este checkpoint. Consumidor M3, UI/player ACK/invalidation, review
global Task5/docs, CI/Copilot/merge y criterios B/M2 siguen pendientes.

### M3: p95 fallido, UI incompleta y perfil separado

Fuente `0bea8879682c59f3aa5b7dbede9eba1ec78760f0`, tests
`13c5f8c06be88b4260b03151a18be3dd416e4855`, config
`7143d4deff5acb55e524baa5ee15c101bce9b3b5`. Performance ejecutada en árbol
`89c628f569eeef03236ce29c5194f0c46d722815`, HEAD0c4098a más formato de tres tests;
el commit posterior `ec800c271b6a5dafd2ab269dd7cc28edba42db5d` tiene ese árbol,
pero no era el HEAD de invocación. Corpus sintético físico1000 reuniones/100000
segmentos/98901 documentos FTS,220 registros y221 IDs resueltos con alias;
documentos suprimidos permanecen presentes. Host quieto/exclusivo, sin proveedor.

| Corrida nombrada · fecha20261106 | Resultado observado | Alcance y límites |
|---|---|---|
| guarded-query-perf-1 | 1 falla/0P/0E/0S/72,70s; XML1/interno72,625s; exit1 | Cinco warmups y40 consultas públicas con resultados correctos; p95 inclusivo1303,482595ms falla<500ms. Todas las muestras retenidas; setup fuera de tiempos warm |
| guarded-performance-ui-1 | 1 falla/0P/0E/0S/16,17s; XML1/interno16,137s; exit1 | Busy en library-page requests3/4, cero respuestas de búsqueda; objetivo de ocho consultas no alcanzado. Workers drenados;115 ticks/578,164ms/max11,2069ms son diagnóstico parcial, NO heartbeat aprobado; assertion final<50ms no alcanzada |
| guarded-query-cost-profile-1 | exit0; shell4,6053457s; control1266,980200ms y llamada perfilada1878,714000ms | Dos llamadas públicas sobre catálogo existente; NO pytest, sin XML/conteo de tests ni nuevo p95. Perfil tiene overhead; no reemplaza ninguno de los dos fallos |

Logs/XML, métricas y bindings están en
`2710/here/.superpowers/sdd/M3_SEARCH_PLAN/`; reportes
`guarded-performance-first-run-report.md` y `guarded-query-cost-profile-report.md`.
El perfil corrió sobre HEAD docs-only `7cf0347efc55f8572d3a084a0b9450c37ffd74ee`,
con los mismos source/tests/config y79 archivos vinculados. Su summary/exit
confirman catálogo/registro sin cambios y diez resultados iguales en ambas
llamadas. `_generation` fue el subtree dominante medido; tiempos inclusivos
anidados no se suman ni predicen el rendimiento de un algoritmo nuevo. Tampoco
demuestran la causa concurrente del Busy UI.

La optimización R55 está SOURCE PREPARED, sin verificación en este checkpoint:
no hereda pases ni tiempos de0bea. p95 sigue FALLIDO y heartbeat INCOMPLETO;
full/tipos, integración B, UI-delete, previews y gates hospedados/globales de M3
siguen abiertos. Budgets, corpus, guards y flujo no cambian.

| Nivel | Estado y límite de este checkpoint |
|---|---|
| 1 · Implementado | B5 tiene fix624 con review R54-R1 acotada; Task5/grupos no aceptados. R55 solo preparado |
| 2 · Verificado automáticamente | B5 GREEN9 y cinco focos distintos con omisiones explícitas; M3 p95 FALLA/UI INCOMPLETA. Perfil es diagnóstico, no aceptación |
| 3 · Certificado | Sin nueva certificación de hardware/proveedor/instalación limpia; prueba de dos horas **omitida por ruling 5** |

## Checkpoint local M2 B — tarea 4, 2026-11-06

Tarea4 aceptada en coordinación local: fuente4e1b2cead486563516b69e09fb45543ee85b53aa,
src4ca55bbe7e88ff59f79dee47e8740fef2253718e y testsbf4f471a87ad84df8ac41f8da375f8fd1025f42e.
Docs de otro autor96e8aed255a442acb14bbdff5c32877ec201c628 mantienen esos árboles.
Nivel implementado y verificado automáticamente con datos sintéticos, sin
certificación nueva. B5/borrado, integración B5 en M3, performance, wheel nuevo,
CI/Copilot/merge de B y cierre M2/0.3.0 siguen pendientes.

| Corrida nombrada | Resultado observado | Alcance y límites |
|---|---|---|
| M2B-T4-R1-FULL-4e1b2ce-20261106 | 1043 pasan/9 skips/390,03s; XML1052/0F/0E/9S/interno389,952s | Full local offscreen/key sintética/raíces temporales; dos smokes wheel sin entorno y siete casos sin privilegio symlink omitidos, nunca aprobados |
| M2B-T4-R1-MYPY-4e1b2ce-20261106 | Baseline9e10→4e1:79→79 errores heredados; delta normalizado vacío | Mismo config y mapeo, comparación de multiset archivo/mensaje; no es una base type-clean |
| M2B-T4-R1-COMPAT-20261106 | 128 pasan/1 falla/86,28s de129 | Mismo source927A3A; fallo de conteo global del journal conservado, sin agregarlo a otra corrida |
| M2B-T4-R1-OWNER-20261106 | Caso único1 pasa/3,15s | Conserva publicación original exacta y exige persist_state completo/sin prepared; no equivale a un nuevo129 verde |

Review original identificó B4-R1; la misma re-review acotada lo cerró ADDRESSED,
SPEC/R49 y calidad APPROVED, cero hallazgos abiertos. El journal existente registra
snapshot en la transacción de estado/evento y repara postcommit sin reemplazar
IDs/occurred_at. La full histórica1036/9 en9e10 tenía R1 abierto y no verifica el fix.
`M2_LIFECYCLE_EVIDENCE.json` conserva comandos/hashes, RED y fallos históricos.
State2 reconstruye atribución vinculada; participantes globales no vinculados
conservan durabilidad SQL. No cerrar filas del hito completo con esta tarea.
La prueba de dos horas sigue **omitida por ruling 5**, nunca aprobada.

## Current execution scope

**M2 A cerrado y mergeado**, implementado y verificado automáticamente, sin nueva
certificación real. PR[#21](https://github.com/srodriguez-lefebre/here/pull/21),
head8a498e207812592ff84a0acc5ba4e9f392e02373, merge53712c5beedafc2d40e2abf10c13362a1c3c9f78
el2026-11-06T03:22:06Z. M2 sigue abierto hasta B y sus criterios/version0.3.0.

| Corrida nombrada | Resultado observado | Alcance y límites |
|---|---|---|
| M2A-CI-FINAL-8a498e2-20261106 | 980 pasan/2 skips en307,46 s, run42155415514 | Suite completa Windows offscreen/key sintética/raíces temporales sobre8a exacto; skips son ambos wheel sin HERE_WHEEL_PYTHON, no pases |
| M2A-PACKAGE-FINAL-8a498e2-20261106 | Success, run42155415501 | Workflow Windows de bundle/installer sobre8a; no certifica instalación limpia ni upgrade real |
| M2A-COPILOT3-WHEEL-c59ae33 | Distribución4 pasan/7,51 s, incluidos CLI y GUI instalados | Fuente exacta byte-igual al merge; ejecución local distinta de CI, no aumenta el conteo980 |

Review independiente final sourcec59ae33/docs3fdbd05 APPROVED. Copilot5795325438
COMMENTED recibido2026-11-06T03:20:34Z sobre8a, sin issues abiertos/C5 resuelto;
las cinco observaciones tienen respuesta y sus hilos están resueltos. Root ejecutó
merge commit con --admin --match-head-commit tras CI verde exacto. Ledger completo
en DELIVERY; log real `.superpowers/m2a-ci-42155415514.log`. Esta documentación
inspecciona resultados existentes y no afirma una nueva ejecución de tests.

C5 actual implementado c59ae331ebf124400ef3e476e5f0fcc029e83999 desdee8bd181:
src5c66169c0a93a8f0606a011bd9570bbdd9137903 y testsfb958d021eaf7d149c00a3a1be174e36fbef2a1c.
R44 conserva metadata legada visible con aviso fijo no reintentable cuando falla
resolver ownership, sin leer material sensible ni inferir identidad; dueño real y
paths inseguros siguen bloqueados y materialize falla cerrado. Review final de
fuente/docs APPROVED; el CI exacto y merge A constan arriba. Las siguientes corridas
locales conservan su fuente y límites; sin certificación nueva ni cierre de M2.

| Corrida nombrada | Resultado observado | Alcance y límites |
|---|---|---|
| M2A-COPILOT3-RED-20261106 | 2 fallos/3 controles pasan en10,98 s; ambigüedad adicional1 fallo/2,95 s | Seis casos distintos sobre5b, tres RED/tres PASS en dos corridas; corrupción SQLite real None/opaco y origen ambiguo FK-válido. No fue un único run de seis |
| M2A-COPILOT3-GREEN-20261106 | 6 pasan/4,24 s | Metadata/bytes intactos, cero probes protegidos, stale materialize y guard real del adapter; sin catálogo y lock OS mapeado real como controles |
| M2A-COPILOT3-AFFECTED-20261106 | 169 pasan/114,05 s, cero skips | Diecisiete archivos de recuperación/ownership/controller/UI/capture faults; no suite completa |
| M2A-COPILOT3-WHEEL-c59ae33 | Probe65 fuentes iguales, no editable/schema2/FTS5; distribución4 pasan/7,51 s | XML4/0F0E0S/interno7,456; CLI3,996/GUI2,757/mutex0,007/path0,559. FK/integrity correctos informados por root; no instalación limpia |

Ruff/format2 limpios; mypy canónico5b/current79/79 en65 fuentes/20 archivos, sin
mensajes nuevos; la base global no está limpia. Probe de2026-11-06T03:08:14.816511Z:
`.superpowers/m2a-wheel-catalog-probe-c59ae33.json`; logs/XML
`.superpowers/m2a-copilot-3-wheel-smokes.log`/`.xml`. Wheel SHA256
`2c49dd9d896ce4b46d932bddc2f58cfb09380c7a22fe6d0d6a1f2e2f2c096de5`;
sdist `952b4706e290bc8e9134e61def5dadc09b341edf311ca136c46923ba8b7ee9a4`.
Docs leyó logs/probe y parseó XML; no ejecutó runtime. R43/R44 mantienen la suite
completa obligatoria en Windows CI del nuevo head antes del merge, sin full local7
duplicado. CI5b42151367541 pasa974/2 wheel skips/349,23 s y package42151367491 pasa:
históricos para C5. Copilot5795057762 sobre5b confirmó C4 y abrió C5/4488473222;
C5 fue respondido/publicado y recibió nueva review/CI exacto antes del merge,
como consta arriba. Los estados pendientes anteriores conservan alcance histórico.

Checkpoint histórico C4 56af525 desde 0a28842, src a17ec107c212d62e1984bb1cede094b579db5137 y
tests c6a29f96af9ffc1e0c488ca73a430ef9a99b86b6. RED 6 fallan/2 controles pasan/
6,69 s; GREEN 8/8,18 s, afectado 124/90,52 s sin skips. Ruff/format 2 limpios y
mypy D23/current 79/79 sin nuevos. Probe fresco no editable 65 archivos iguales,
schema 2/FTS5 y FK/integrity informados por root. Distribución4 pasan 7,44 s, XML 4/
0F/0E/0S/interno 7,314 s; wheel CLI 3,928/GUI 2,748, mutex 0,005 y path 0,570 pasan.
Wheel SHA256 `cdc99d7b0b76bdce2d8c606edb7adabcd335984be4fc0bce000690648a5bc37a`;
sdist `df30e3ffc9aa4e33d4b5b995f982d1c52097541ff1633b0035ee00074d686eb3`.
Logs `.superpowers/m2a-copilot-2-wheel-smokes.*`, probe 56af525 de 02:26:03.485121Z.
Review final APPROVED con docs58176ce; C4 reply4488439090/hilo resuelto y confirmado
por Copilot5795057762; suite5b completa pasa974/2/349,23 s. R43 conserva el gate de suite completa: Windows CI sobre
el head exacto nuevo antes del merge; no duplicar con local full6. Full5CDF y
CI_D23 (966 pasan/2 wheel skips/331,02 s,42147566672; package42147566683 pasa)
son históricos. Copilot 5794829768 sobre D23 resolvió C1–C3 y abrió C4, después
resuelto como se registra arriba. Sin cierre ni certificación.

Checkpoint histórico PR #21: fuente c3cdf08 integra C1/C2/C3 bajo R40, desde
61fb8e2, con src b465d3198840f96d5d15a85eeb45e4312e4c4dec y tests
293bc5038bae501dee07631704899e5f385e9025. RED independiente 5 fallos/3 controles
pasan/8 casos/26,91 s; GREEN 8 pasan 9,77 s; afectado 325 pasan/1 symlink skip/
141,36 s. Ruff/format 6 limpios, mypy comparativo339/current 79/79 sin nuevos.
Full 5 pasa 961/7/371,80 s; review acotada final pendiente. C1–C3 provisionalmente ADDRESSED por inspección de fuente, sin veredicto final aún.
La review/full4/CI previos conservan su fuente; no prueban el código nuevo.

Probe fresco c3cdf08 de 2026-11-06T01:47:42.753122Z: 65 módulos iguales, no editable,
schema 2/FTS5 y FK/integrity informados por root. Wheel SHA256
`acbc092001eda20bcf980bf9d74d2c53c01698322641e9f8a9d313c34efec051`, sdist
`f7d80d8612aa6e2de13662324c16f670baa5022a2ad4dfcd976df1e6847b33ab`.
Full 5 comenzó solo a 2026-11-06T01:47:43.289345Z, logs/XML
`.superpowers/m2a-integrated-final-5.*`: **961 pasan/7 skips/cero fallos en 371,80 s**.
Lectura independiente de log/XML: 968 casos/0F/0E/7S/interno 371,710 s. Ambos smokes
wheel CLI 3,747/GUI 2,978 s pasan sin failure/skip; root confirma exit0. Siete skips
son privilegios symlink, no aprobaciones. CI Windows339 run 42142394863:958 pasan/2 skips wheel/250,79 s;
package 42142395026 pasó sobre 339 solamente. Faltan respuestas a Copilot 5794475912,
nueva solicitud/recepción en head corregido, CI exacto y merge guardado.

La instrucción explícita del 2026-11-05 (ruling 20) autoriza implementar y entregar
M2–M5 completos en nueve grupos, empezando por M2 A. No altera las definiciones de
terminado ni convierte verificación automática local en certificación de hardware,
proveedor o instalación limpia. La prueba de dos horas permanece omitida por
ruling 5, nunca aprobada. Las exclusiones históricas de M1 conservan su procedencia;
ninguna observación corta certifica una ejecución larga.

Los checkpoints locales de tareas 1/2 no cierran M2. La implementación de tarea 3
aporta ingestión, FTS, revisiones inmutables e integración de productores. Su
primer candidato pasó la suite estable y recibió siete correcciones. Reviews
acotadas de rondas 1–3 marcan F1–F7/NB1/NB2 addressed; full histórico 8087e25 pasa
940/7. La review global única terminó changes requested por GR1–GR3. La tanda
R38 está integrada en 7bfd0cb, con foco final 26/34,46 s y probe wheel nuevo;
full 3 fallido por wrappers permanece histórico. Corrección test-only ef70f78
pasa foco13/24,82 s y full4:953/7/358,94 s; review final técnica APPROVED sobre
docs8845877, GR1–GR3 ADDRESSED. B/CI/merge del grupo siguen abiertos. Los smokes reales de proveedor
autorizados por ruling 19/20 usan solo audio y texto sintéticos; no se ejecutaron
en estos checkpoints. No se leyó el
`.env` real, la biblioteca del usuario ni grabaciones privadas. La matriz y las
corridas históricas de M1 mantienen sus resultados y límites originales.

## Corridas locales de M2 A — tarea 1, 2026-11-05

Entorno observado en los logs: Windows, CPython 3.13.15, pytest 9.1.1,
PySide6/Qt 6.11.2, `QT_QPA_PLATFORM=offscreen`, `OPENAI_API_KEY` sintética,
DBs y raíces temporales. Implementador y reviewer independiente son distintos;
esta documentación registra su evidencia, no una nueva ejecución del autor.
Fuente corregida de tarea 1: `9a80060` (`codex/m2-catalog`). El grupo aún no tiene
CI ni merge propios; el resultado local no se atribuye a un head futuro integrado.

| Corrida nombrada | Resultado observado | Alcance y límites |
|---|---|---|
| M2A-T1-RED-20261105 | Autor RED: 27 fallos en 0,64 s; confirmación del implementador: 27 fallos en 3,32 s | `here.memory` ausente; fallos de feature, sin errores de colección |
| M2A-T1-INITIAL-GREEN-20261105 | Foco: 26 pasan/1 skip en 2,30 s; suite completa: 768 pasan/9 skips en 174,94 s | Antes de la corrección de lecturas Busy; dos smokes de wheel omitidos y siete skips por symlinks |
| M2A-T1-LOCK-RED-20261105 | 8 fallos/9 deseleccionados en 2,51 s; foco completo: 8 fallos/26 pasan/1 skip en 18,45 s | EXCLUSIVE real en segunda conexión con journal DELETE; se filtraba `OperationalError` en migración y siete lectores |
| M2A-T1-LOCK-GREEN-20261105 | 34 pasan/1 skip en 4,70 s | Busy tipado, retorno acotado, recuperación al liberar lock e integridad; symlink omitido por privilegio |
| M2A-T1-FINAL-20261105 | 778 pasan/7 skips en 173,68 s | Suite completa corregida; `HERE_WHEEL_PYTHON` apunta a entorno aislado no editable y ambos smokes de wheel pasan; seis skips de symlink preexistentes más uno nuevo de memory |

Comandos de prueba usados por los autores, con las variables anteriores:

```powershell
.venv/Scripts/python.exe -m pytest tests/test_memory_database.py tests/test_memory_repository.py -q --tb=line
.venv/Scripts/python.exe -m pytest tests/test_memory_repository.py -k exclusive_lock -q --tb=short
.venv/Scripts/python.exe -m pytest tests/test_memory_database.py tests/test_memory_repository.py -q -rs
.venv/Scripts/python.exe -m pytest -vv
```

Los reportes y logs inspeccionables viven en el ledger local del worktree del
grupo: `.superpowers/sdd/M2_CATALOG_PLAN/task-1-red-report.md`,
`task-1-root-red.log`, `task-1-full.log`, `task-1-fix-red-report.md`,
`task-1-fix-green.log` y `task-1-final-full.log`. La review inicial
`task-1-review-report.md` pidió corregir Busy; `task-1-fix-review-report.md` acepta
el arreglo y no deja hallazgos accionables de tarea 1. Lint y formato de los
archivos de tarea 1 pasan. El chequeo mypy normal encuentra el problema de layout
plano conocido. Un chequeo posterior con copias intactas de los cuatro módulos de
`memory` y el validador de rutas en un paquete temporal canónico devolvió
`Success: no issues found in 4 source files`, sin ignorar imports faltantes:
`mypy --follow-imports=silent --no-incremental -p here.memory`, con `MYPYPATH`
limitado a ese temporal. Log `task-1-mypy-layout-checked.log`; root retiró después
solo ese temporal propio verificado. Es un chequeo de tipos acotado a memory,
sin cambios de dependencias/producción y sin presentar el mypy global como limpio.

Esta evidencia demuestra contratos locales de DB, backups, esquema, DTOs y
repositorio. No demuestra todavía publicación de archivos tras process-kill,
ingestión completa, borrado de backups ni funcionamiento sin dependencia del
catálogo durante una captura. No hay certificación nueva ni cierre de M2.

## Corridas locales de M2 A — tarea 2, 2026-11-05

Fuente exacta revisada: `037fc036ef43467136bcf7b8e95c6f8395d1aa5e`, integrada
sin cambios a sus archivos como `1cdaadb`. La review independiente de SPEC y
calidad pasó sin hallazgos (`task-2-review-report.md`); el reviewer no repitió la
suite. La evidencia corresponde a la rama de tarea 2 sobre su base `878e7d4`, no
a una futura suite conjunta de las tres tareas del grupo.

| Corrida nombrada | Resultado observado | Alcance y límites |
|---|---|---|
| M2A-T2-RED-20261105 | 82 fallos/153 pasan/1 skip en 21,18 s | Faltaban segmentos de texto solo, procedencia temporal y raw separado; fallos de feature, sin errores de colección |
| M2A-T2-RAW-RED-20261105 | 2 fallos/112 deseleccionados en 2,12 s | Fallo de replace de metadata dejaba raw nuevo huérfano o reemplazaba bytes anteriores; ambos casos pasan en el foco final |
| M2A-T2-FOCUS-20261105 | 310 pasan/1 skip en 24,60 s | Cinco recorridos reales con proveedor fake, texto fuente/limpio, tiempos inválidos/unilaterales, rollback raw y seek de segundo fragmento sobre WAV tras pausa virtual de 300 s; skip de symlink |
| M2A-T2-FIRST-FULL-20261105 | 8 fallos/775 pasan/8 skips en 171,12 s | Ocho wrappers de faults rechazaron el nuevo keyword `raw_text`; se corrigió su forwarding sin cambiar fases de kill ni assertions |
| M2A-T2-CAPTURE-RECOVERY-20261105 | 68 pasan en 25,64 s | Incluye los cuatro kills reales y cuatro fronteras de crash sintético antes falladas; ningún skip |
| M2A-T2-FINAL-20261105 | 783 pasan/8 skips en 160,71 s | Windows, CPython 3.13.15, Qt offscreen, key sintética; seis skips de symlink y dos smokes no editables sin `HERE_WHEEL_PYTHON`; `pwsh` presente |

Comandos del implementador, con `QT_QPA_PLATFORM=offscreen` y clave sintética:

```powershell
uv run --no-sync pytest -q tests/test_transcription_service.py tests/test_application_processing.py tests/test_output_session_writer.py tests/test_segments.py tests/test_cli.py tests/test_desktop_cli_recovery.py --tb=short --show-capture=no
uv run --no-sync pytest -q --tb=short --show-capture=no
```

La evidencia inspeccionable del ledger local incluye `task-2-red-output.txt`,
`task-2-green-output.txt`, `task-2-full-first-output.txt`, `task-2-crash-output.txt`,
`task-2-full-output.txt`, `task-2-implementation-report.md` y
`task-2-review-report.md`. Ruff y formato pasan en los 13 archivos tocados.
Comparación mypy sobre los siete archivos de producción: 60 diagnósticos de base,
58 actuales, sin mensajes nuevos; no se presenta como una base mypy limpia.
`M2_CATALOG_EVIDENCE.json` conserva resultados y límites de ambas tareas.

`raw_transcript.txt` conserva el texto anterior al cleanup; el transcript de
presentación puede diferir. Los cinco recorridos lo publican junto a segmentos por
`SessionProcessor`, y la CLI ya no escribe artefactos directamente. Texto solo
retiene segmento sin tiempo/hablante inferidos; `timing_source` es opcional y
nullable en documentos históricos. La procedencia nueva es `provider` si queda
algún límite válido y `absent` si no queda ninguno; `imported_explicit` se conserva
en el contrato de metadata. El rollback por errores I/O restaura bytes raw, pero
no es una transacción de filesystem frente a muerte de proceso o escritores
concurrentes. Publicación de revisiones de catálogo y reconciliación son tarea 3.
No hay CI hospedado de M2 A, certificación nueva, cierre de grupo ni cierre de M2.

## Tarea 3 — candidato con suite local verde y review solicitando cambios

Fuente candidata en `m2-ingestion`, base `1cdaadb`: fixture
`efb73a92ea89bc53318ce1a811eaf61129a76fbf` y Task3
`6c422f0b8671d2f736645abb6835d351783cbcc7`. Los 27 hashes coinciden con
`task-3-candidate-files.json`, verificado de forma independiente por este autor
de docs sin ejecutar código. Commits locales solo para fijar FIX_BASE, todavía
sin integrar en root ni aprobar tarea/grupo. Los focos históricos siguientes
pertenecen a estados de fuente distintos y no se suman. La suite estable posterior
pasó, pero review solicita siete cambios; aún no hay CI/Copilot del grupo.

| RED o corrección | Resultado observado y alcance |
|---|---|
| Servicio/artefactos/controlador | 31 fallos/18 pasan en 2,50 s; root confirma en 4,25 s; faltaba `here.memory.service`, sin error de colección |
| CLI e integración inicial | Ocho fallos CLI en 5,94 s; conjunto root 39 fallos/18 pasan en 7,33 s |
| Propiedad/recovery y volumen | Siete fallos por feature ausente en 1,44 s; el caso de volumen remoto mapeado falló en 2,00 s por WAL en lugar de DELETE; conjunto ocho fallos en 1,21 s |
| Rebuild/archivo fallido | Dos fallos en 5,99 s en preparación (servicio ausente y archivo fallido sin catálogo); el implementador reprodujo dos brechas concretas en Green en 6,41 s |
| Privacidad | Dos intentos de acceso a credencial sintética detenidos antes de leer/probar, 2,58 s contra Green; implementador reproduce dos fallos en 3,37 s. No se leyó un secreto real |
| Warning UI | Tres fallos en 5,65 s por ausencia del campo aprobado `memory_warning`; UI real, sin error de colección/teardown |
| Procesamiento/owner y retry fallido | Cuatro fallos concretos en 9,78 s; implementador reproduce cuatro en 9,26 s: faltaba estado/propiedad real durante proveedor e intención durable de desenlace fallido |
| Retry legado | Un fallo concreto en 7,58 s: el retry explícito duplicaba UUID de origen v1 sin ID, después de preservar audio y metadata compatible |
| Fechas UTC | Dos fallos concretos en 2,46 s: instantes correctos todavía guardaban offset -03:00; no era error de instante ni de bytes fuente |
| Compatibilidad de identidad nueva | El full diagnóstico encontró expectativa vieja `meeting_id=None` en un nuevo archivo externo; el autor cambió solo ese caso a UUID canónico estable y conservó identidad exacta de sesiones existentes; tres variantes pasan en 10,99 s |
| Limpieza desconocida | Un fallo concreto en 2,43 s: reconcile borraba un archivo no reconocido dentro de staging UUID. Registro de plan/limpieza diferida incluidos luego en foco 122/108,36 s y suite del candidato |
| Roles de receipt/pending/inventario y estados | Tres fallos concretos en 5,00 s y uno de `states/.env` en 3,08 s, detenidos por guards sintéticos antes de leer; roles y nombres generados corregidos antes del snapshot revisado |

| Foco GREEN intermedio | Resultado observado |
|---|---|
| Servicio/artefactos/controlador inicial | 49 pasan en 28,07 s |
| CLI y procesamiento | 50 pasan en 36,99 s |
| Propiedad/recovery y política de almacenamiento | Ocho pasan en 22,78 s |
| Rebuild/servicio/artefactos/propiedad | 34 pasan en 53,42 s |
| Warning UI y controlador | 27 pasan en 9,61 s |
| Privacidad/preflight y capture recovery | 70 pasan en 86,61 s |
| Ocho archivos de memoria combinados | 48 pasan en 51,99 s |
| Procesamiento/propiedad/recovery/CLI/controlador | 85 pasan en 79,17 s |
| Retry legado y procesamiento | Cinco pasan en 14,10 s |
| Fechas UTC | Dos pasan en 1,83 s |
| Foco estable tras registro de staging | 122 pasan en 108,36 s |
| Guards de roles/estado y recovery | 46 pasan en 66,62 s; foco anterior relacionado 31 pasan en 34,78 s |

Los cinco cortes de publicación ejecutan hijos reales con `os._exit(73)` en las
fronteras copy/rename/activation/commit/completion. Propiedad usa procesos/locks
reales y muerte del dueño; Busy usa otra conexión SQLite real y los paths incluyen
junction temporal real. No son certificación de micrófono, proveedor o instalación.
Los reportes `task-3-*-red-report.md`, `task-3-identity-compatibility-report.md` y
el draft `task-3-implementation-report.md` conservan IDs, comandos y límites de
cada corrida. El autor de docs leyó esa evidencia, sin ejecutar tests nuevos.

### Fallos diagnósticos de captura y arnés sintético

| Corrida | Resultado y límite |
|---|---|
| Full diagnóstico inicial | 34 fallos/822 pasan/9 skips en 363,35 s, con fuente cambiando y otros checks superpuestos. Catorce fallos expusieron catálogo inicializado antes del preflight rechazado; luego se corrigieron sin quitar assertions. No es el full final |
| Aislado diagnóstico posterior | 21 fallos/12 pasan en 75,37 s; registro de cada ID/traceback en `task3-isolated-diagnostic.txt` |
| Candidato quieto a 21:06:32 UTC | 17 fallos/16 pasan en 87,56 s, mayormente lease de apertura y un journal replace WinError 5; no se atribuyen todos a carga |
| Base con intérprete y paquete propios | 15 fallos/18 pasan en 87,08 s; demuestra presencia anterior de fallos del arnés, sin probar una causa global |
| Comparación aislada de un caso previa | Base 7,41 s y candidato 7,68 s pasan, pero el hijo aún resolvía el paquete Green instalado: no era aislamiento completo de fuentes. Un `[read]` había fallado una vez |
| Foco del arnés corregido | Cuatro pasan/29 deseleccionados en 19,71 s, sin otros workloads pesados |
| Aislado completo del arnés corregido | 33 pasan en 126,10 s, sin skips y sin otros workloads pesados |

H1 se observó en un lanzamiento fake sano: el lease original de 1,5 s expiró en
imports, antes de request, journal o dispositivo. H2 reprodujo el mecanismo de
sharing de Windows en un journal desechable: un lector abierto causó WinError 5 y
al cerrarlo el mismo writer funcionó. No se trazó ese solapamiento en el fallo
original, por lo que H2 no se presenta como su causa demostrada.

El fixture espera una confirmación real de bootstrap con presupuesto sintético
acotado de 10 s antes de devolver el helper. No emite un `ready` de protocolo ni
cambia el timeout de apertura/lectura/cierre/watchdog del producto. El progreso de
los dos tests de backpressure se observa tras checkpoints reales mediante marcas
independientes; el journal final se lee después del reap del hijo. No cambió ningún
deadline ni escenario de stall del producto. Review independiente del fixture por
`capture_diagnostics`: SPEC/calidad PASS sin hallazgos, SHA256
`665181979ffd5b0d354c473de9a6e1f12fbc3209f42561e1af5f99b0dad67ca1`.
El reviewer no repitió suites; su aceptación cubre solo ese fixture, no tarea 3.

Antes de la última enmienda de staging, Ruff/format pasaron sobre 24 archivos y
el mypy con layout temporal canónico comparó 79 diagnósticos de base/79 actuales
(62/64 módulos) sin errores nuevos en archivos tocados. El raw mypy plano reportó
232 errores/43 archivos; no se presenta una base limpia. Después de las enmiendas
de staging/roles, Ruff/format/diff pasaron sobre 27 archivos y mypy canónico quedó
79/79, sin mensajes nuevos en archivos tocados. Los guards de roles antes de
hash/read y de nombre de estado antes de lectura están en el candidato revisado;
la observación anterior de ausencia de esos guards quedó superada.

### Suite estable y review inicial — checkpoint histórico, superado por ronda 1

| Corrida nombrada | Resultado y alcance |
|---|---|
| M2A-T3-STABLE-FULL1-20261105 | Seis fallos/877 pasan/9 skips en 486,12 s, 892 casos en XML (seis failures, cero errors, nueve skipped). Fallan solo `test_postcommit_audio_cleanup_fault_preserves_committed_outcome`, read/missing_metadata/invalid_json × completed/failed, por contador de dos lecturas en lugar de una |
| M2A-T3-CLEANUP-AUTHOR-20261105 | Diez pasan en 16,76 s: el autor RED acota inyección/contador al delegado real `_cleanup_replaced_audio`, preservando exact-one, corrupción JSON real, resultado, causa original y bytes/rutas |
| M2A-T3-CLEANUP-GREEN-20261105 | Los diez casos transferidos pasan en 17,10 s; ahora se ejecutan también sus assertions de bytes posteriores al contador |
| M2A-T3-CANDIDATE-FULL-20261105 | 883 pasan/9 skips en 598,56 s, 892 casos en XML (cero failures/errors, nueve skipped), ejecutado solo con fuente congelada. No equivale a aprobar siete contratos estáticos abiertos |

Logs y XML permanecen separados en el worktree Green:
`.superpowers/task3-full-final.txt`/`.xml` y
`.superpowers/task3-full-final-2.txt`/`.xml`. Las duraciones anteriores son las
resumidas por pytest; el atributo interno de tiempo JUnit es 485,253 s y 592,473 s,
respectivamente. Los nueve skips son siete de privilegio de symlink y dos smokes
del wheel no editable sin `HERE_WHEEL_PYTHON`; no se afirma que CI vaya a omitirlos
ni que ese wheel haya sido certificado en esta corrida.

La corrección de instrumentación está documentada en
`task-3-cleanup-instrumentation-report.md`: publicación de catálogo relee metadata
legítimamente después del cleanup; la inyección global antigua contaba también ese
consumidor independiente. No se cambió código productivo, deadline ni assertion
para arreglar el contador. El primer full fallido y sus límites se conservan.

La review estática inicial `task-3-review-report.md` contra los 27 hashes
exactos solicitó cambios de SPEC y calidad; el reviewer no ejecutó tests. La tabla
conserva el estado de ese checkpoint; la re-review vigente está abajo:

| ID | Prioridad | Contrato abierto en la review inicial |
|---|---|---|
| F1 | P1 | Relación explícita e inmutable revisión/audio, incluyendo A→B→A con assets reutilizados; ruling 31 autoriza migración 2/recibo v2/show/rebuild, todavía pendientes |
| F2 | P2 | `here trans` sobre sesión v1 importada con ID None no debe inventar otra identidad ni reescribir la opcional; el test GUI de legacy no cubría esa ruta CLI |
| F3 | P2 | Retry explícito con evidencia idéntica debe completar estado/revisión; no quedarse processing y luego interrupted |
| F4 | P2 | Fallo de housekeeping posterior al commit no puede reportar rechazo precommit cuando la revisión nueva ya está activa |
| F5 | P2 | Adquirir ownership antes de mutación/proveedor y excluir/revalidar dueño vivo en discovery/materialize antes de recuperar o limpiar |
| F6 | P2 | Marcadores JSON array/null o revisión no-string se rechazan sin abortar recovery de vecinos válidos |
| F7 | P2 | Categorías tipadas separan entrada inválida (2), conflicto (3) e I/O/integridad (4), sin inferirlas del texto de warnings |

F5 incluye la ruta concreta segunda instancia → discovery → materialize →
persistencia/cleanup. La discovery por sí sola no cambia la fila de catálogo; no
se observó ni se afirma borrado real de audio. Ese alcance pertenece a propiedad
de M2 A, no se difiere al borrado/edición de B. Correcciones: RED independiente,
GREEN, re-review y suite de fuente corregida; luego review del grupo y gates de
GitHub. En ese checkpoint los commits del candidato no estaban integrados en root;
el resultado de la integración posterior se registra abajo.

| Nivel | Estado del checkpoint histórico inicial |
|---|---|
| 1 · Implementado | Existe candidato local `6c422f0` con suite pasando; la tarea está sin aprobar por siete contratos abiertos |
| 2 · Verificado automáticamente | Suite local 883/9 y focos con datos sintéticos; siete omisiones de symlink explícitas y wheel opt-in ausente; hosted CI del grupo pendiente |
| 3 · Certificado | Sin nueva certificación de hardware, proveedor, instalación limpia o wheel del candidato |

M2 A y M2 siguen abiertos. Versión vigente 0.2.0; 0.3.0 solo al cerrar B/M2.
El PLAN de B se ajusta en su PR de documentación antes de implementar, conservando
contratos y los gates estrictos del grupo A.

### Histórico de ronda 1 — NB1 y cinco fallos en ese checkpoint

Fuente Green revisada `c28472b5bd651f4d7f7fe2f40449f5a23e325f67`, fixes
`16263c4` + `c28472b`, integrada en root
`1f1bc88513840b84c388a61d9c077907cf2fba2e`. Los árboles Git src
`780529d42936c979740443c51f1022fd2bb99a5e` y tests
`d226358ec038837dba6e40790c77eac74e74b538` son idénticos entre ambos, confirmado
por lectura Git de este autor. Source/config/scripts/workflows no tienen diff.
Los 40 nuevos casos RED pasan juntos en 69,70 s; Ruff/format de 20 archivos
limpios y mypy 79/79/sin mensajes nuevos son evidencia del implementador.

`task-3-fix-1-review-report.md` es re-review estática independiente: originales
F1–F7 **ADDRESSED**, pero **Important NB1/P2 sigue abierto** y bloquea aceptación.
Controller + SessionProcessor pueden publicar el mismo retry comprometido otra
vez; el marcador retenido tras commit tampoco distingue replay de un intento
nuevo, queda con parent obsoleto y warning/conflicto. RED de ronda 2 en
`tests/test_memory_publication_replay.py` está en preparación/ejecución, sin
resultado entregado en este checkpoint. No se acepta parent arbitrario obsoleto,
ni se omite la revisión nueva de un retry idéntico ni se borra intención incierta sin
prueba durable para resolverlo.

`M2A-INTEGRATED-FULL1-20261105`: **5 fallos, 920 pasan, 7 skips en 553,39 s**.
Log/XML `.superpowers/m2a-integrated-final-1.*`; XML 932 casos, cinco failures,
cero errors, siete skipped (tiempo interno JUnit 552,876 s). Ambos smokes de wheel
pasaron. Los siete skips requieren privilegio de symlink; no se promete cero skips
en CI ni se presenta esta suite fallida como verde.

| Fallo observado | Estado |
|---|---|
| `test_failed_manifest_copies_with_same_uuid_are_both_discoverable` | Snapshot incluye nuevos `.capture_owners`/`.owners`; diagnóstico/fix pendiente |
| `test_retry_copied_session_preserves_independent_capture[canonical-interrupted]` | Snapshot incluye lease nuevo; diagnóstico/fix pendiente |
| `test_retry_copied_session_preserves_independent_capture[canonical-failed]` | Snapshot incluye lease nuevo; diagnóstico/fix pendiente |
| `test_trans_command_completes_failed_session_audio` | Stub sf.info sin subtype; exit 1 observado, diagnóstico/fix pendiente |
| `test_legacy_audio_only_session_still_retries` | Retry legacy solo-audio exige session.json ausente; compatibilidad pendiente de diagnóstico/fix |

No se omiten casos, relajan assertions ni declaran como simple ruido. La review de
NB1, estos cinco fallos, la suite corregida y la review del grupo son gates antes
del PR/Copilot/CI/merge. La re-review de originales addressed no aprueba tarea/grupo.

### Wheel y source histórico de 1f1bc88

Wheel y sdist frescos construidos con CPython 3.13.15. Probe
`M2A-INTEGRATED-WHEEL-20261105`, off-repo con `-I`, entorno no editable:
65 archivos Python byte-idénticos al source, versión 0.2.0, schema 2,
FTS5 disponible y `foreign_key_check`/`integrity_check` correctos.
Evidencia `.superpowers/m2a-wheel-catalog-probe.json` y script correspondiente;
este autor los inspeccionó sin ejecutar imports, tests o builds.

| Artefacto | SHA-256 |
|---|---|
| `here-0.2.0-py3-none-any.whl` | `bb7a49a9f5b5c6a6b25f48f39b036badc489bee3870c69b0024af8f0d61dd7bd` |
| `here-0.2.0.tar.gz` | `8ebd3a3a44d48df68d94dcb8748adf8af52dfde334465bc2bcecfa0d95513358` |

Es verificación automática local de distribución/importación/catálogo, sin audio
hardware ni proveedor y sin certificar instalación limpia o M2. No convierte en
éxito la suite integrada fallida.

| Nivel en el checkpoint histórico de ronda 1 | Resultado |
|---|---|
| 1 · Implementación | Código de ronda 1 integrado y originales addressed; tarea completa no aprobada por NB1 y cinco fallos |
| 2 · Verificación automática | Foco 40 pasan, wheel/source verificables y full con 920 pasan/5 fallos/7 skips; hosted CI pendiente |
| 3 · Certificación | Sin nueva certificación real de hardware, proveedor o instalador/upgrade limpio |

Ruling 35 requiere cerrar A con todos los gates antes de crear dos chats de
proyecto M2 B/M3 A. Bases de merge, IDs, ramas/worktrees y responsables futuros
siguen pendientes en STATUS; no se creó ni inició ningún frente. Los PRs docs de
contratos necesarios preceden al despacho, y los criterios/privacidad/calidad de
cada hito no cambian.

### Checkpoint histórico 8087e25 — rondas 2/3 y full integrado 2

Root `8087e252112fd2e6de1efeff1d0f3f531d4be77d` equivale a Green
`4a3cb7ced77a73046098e20cb34aeb00af0e6f61`; src tree
`948efa342c9569ca751cffb4718d82f3dd872de6`, tests tree
`30c62e6f7e9e0a818e125a6c7762db91335b47f1`. Lectura Git independiente confirma
árboles iguales y diff source/config/scripts/workflows vacío.

R36/R37 implementados: marker 2 con token/source_kind; receipt 3 con prueba exacta
(token/padre/origen/huella/revisión comprometida) y restauración de operaciones
completas durante rebuild, manteniendo receipt 2 compatible sin inventar prueba.
El controller consume una vez el handoff privado real; durable replay independiente
cubre crash real tras commit, con evidencia igual/cambiada y DB presente/reconstruida.
Reserva audio-only canónica con origen revision NULL/cero revisiones históricas y
source_kind durable mantiene fechas captura NULL, también tras retry/rebuild.
Schema DB 2, procesos/protocolos/deadlines/dependencias/versión sin cambios.

`task-3-fix-2-review-report.md` marca NB1 y regresiones de integración ADDRESSED.
Foco congelado: 61 pasan/68,06 s; controller/procesamiento/UI: 69/23,02 s; Ruff/format de 10 archivos
limpios, mypy 79/79/sin nuevos. Los snapshots no se relajaron: inspección metadata-only
no crea locks, materialización con journal adquiere/retiene lease antes de mutar.
El stub CLI fue reemplazado por WAV PCM16 real por su autor independiente, sin
fallback artificial en producción. Full 1 fallido permanece histórico arriba.

El foco intermedio de replay dio 16 pasan/1 falla en 315,60 s por timeout de hijo de
30 s antes de prueba/replay. Mismo caso sin cambios pasó aislado en 5,02 s y en foco
final de 61 casos (call 2,72 s). Causa no probada; no cambió timeout ni assertion, ni se
presenta ese fallo como prueba de un mecanismo identificado.

`task-3-fix-3-review-report.md`: NB2 ADDRESSED, sin nuevo Critical/Important en su
diff. Guard UUID en rama sin metadata precede construir/sondear journal; manifiesto
existente conserva identidad opcional/opaca. RED: 2 fallan/1 control pasa/2,45 s;
GREEN: 3/2,40 s y foco de 27/20,86 s. Ruff/format de 2 archivos limpios, mypy 79/79/sin nuevos.
Reviews estáticas independientes inspeccionan evidencia, sin rerun del reviewer.

**M2A-INTEGRATED-FULL2-8087e25: 940 pasan, 7 skips, cero fallos en 325,09 s**.
Inició solo a 2026-11-06T00:01:58Z sobre fuente 8087e25, con wheel no editable nuevo.
Log/XML `.superpowers/m2a-integrated-final-2.txt`/`.xml`: 947 casos, cero failures/
errors, siete skipped, tiempo interno JUnit 325,029 s. Ambos smokes wheel CLI/GUI
pasan; siete skips requieren privilegio symlink. Lectura independiente de XML y
summary confirma resultados; no certifica hardware/proveedor ni promete cero skips CI.

Wheel/sdist CPython 3.13.15 nuevos, probe
`.superpowers/m2a-wheel-catalog-probe-8087e25.json`: 65 archivos Python byte-idénticos,
off-repo `-I`/no editable, schema 2/FTS5/foreign_key_check/integrity_check correctos.
Los probes de 1f1 y 2a3 permanecen históricos con sus hashes propios.

| Artefacto de 8087e25 | SHA-256 |
|---|---|
| here-0.2.0-py3-none-any.whl | `4f37ca61d50df87e588ecdd1c2e9221690fd3aa9472dc33081c4116600147ad8` |
| here-0.2.0.tar.gz | `b5110b1dd0c78c485e52a738e147f21a5a64e6dfaa5aaf515ae68b8d10de5271` |

Review de todo A por `catalog_group_review` en curso contra 763a891..8087e25.
Tres Important provisionales: metadata completed puede comprometerse antes del primer
memory_pending marker, dejando un kill sin replay y estado interrupted; rebuild
puede llamar `.get` sobre receipt JSON array y abortar vecinos válidos; cancelación
aceptada durante persistencia del fallo de captura deja UI/manifest cancelled,
catálogo failed y conflicto/marker atascado. `group-review-report.md` registra
GR1/GR2/GR3 Important/P2 **OPEN**, source verdict **changes requested**. El estado
global sigue provisional hasta inspeccionar el suplemento docs comprometido; sin
fix de esos tres caminos. El full verde no los resuelve: faltan
RED/GREEN/re-review y verificación posterior, aceptación del
grupo y todos los gates de PR/Copilot/WindowsCI/merge.

| Nivel en ese checkpoint histórico | Resultado y límite |
|---|---|
| 1 · Implementado | Fuente 8087e25 y fixes acotados con suite pasando; tarea/grupo aún sin aceptar por review global pendiente |
| 2 · Verificado automáticamente | Focos 61/69/3/27, full 940/7 y wheel exacto; evidencia local sintética, hosted CI pendiente |
| 3 · Certificado | Sin nueva certificación hardware/proveedor/instalador o upgrade limpio |

R35 conserva prioridad: cerrar/mergear A y PRs docs de contratos antes de crear los
dos chats de proyecto B/M3 A. IDs/ramas/worktrees/base mergeada/responsables pendientes;
ninguno creado. Versión 0.2.0; meta final 1.0.0 y requisitos de calidad/privacidad intactos.

### Checkpoint histórico 7bfd0cb — tanda única de fixes GR1–GR3

Root `7bfd0cbf477a42aacc44b83b3d2da1e438801756` integra Green
`ec55b9564d3af01247d3367675a340a361f6b6ef`. Lectura Git independiente confirma
src tree `2b4036f7deb905efb0a8836f378d267a066564b4` y tests tree
`a4310416bd10dc922b49e010d8495a98bfdfd585` iguales. La review global única de
763a891..8087e25 y suplemento e00dd08 terminó **changes requested** para GR1–GR3;
GD1/GD2 Minor se corrigieron en7be93af. La misma review acotada final de tanda,
fixture y docs8845877 es **APPROVED**, GR1–GR3/GD1/GD2 **ADDRESSED**, sin nuevo
Critical/Important ni defecto fuente accionable. Tarea3 aceptada técnicamente,
grupo/hito aún pendientes de gates y alcance restantes. Reporte `group-fix-review-report.md`.

R38 implementado: marker 3 con token/padre/source kind/intent y hashes exactos del
manifiesto prospectivo y artefactos con roles validados se persiste antes del
replace final de metadata. Evidencia final ausente/distinta o manifest pending
se conserva con aviso, sin adoptar resultado anterior ni llamar al proveedor;
el aviso pending aparece en `RecoveryCandidate.error_summary`. El controller real
difiere la primera publicación de fallo de captura hasta sellar cancelación
aceptada, conservando una identidad/revisión parcial y audio/causa originales.
Receipts malformados se retienen y avisan por meeting sin abortar vecinos válidos.
Readers marker 1/2, receipts 2/3, schema 2, privacidad, conflictos y fechas NULL de
audio-only se conservan; no cambia proceso/deadline/dependencia/versión.

| Corrida local | Resultado real | Límite |
|---|---|---|
| RED independiente 8087e25, cuatro logs secuenciales | 11 fallan/1 control pasa, 12 casos; 27,48 s sumados | Control13 posterior autorado sin ejecución baseline |
| Primer GREEN, 12 casos | 12 pasan/21,67 s | Antes del control adicional |
| Compatibilidad afectada, 21 archivos | 404 pasan/1 symlink skip/159,03 s | Antes únicamente del último fix de aviso pending-v3; no ejecución post-fix |
| Control extra sobre candidato antes del fix de aviso | 1 falla/5 deselected/3,93 s | Falta aviso visible; R1/interrupted/bytes/marker preservados |
| Foco final de grupo y recovery | 26 pasan/34,46 s | Todos los 13 casos de grupo más malformed-marker/legacy ownership/NB2; no suite completa |

Logs `.superpowers/group-fix-focus.txt`, `group-fix-compatibility.txt`,
`group-fix-seal-warning-red.txt`, `group-fix-final-focus.txt`; reportes retenidos
`group-red-report.md` y `group-fix-implementation-report.md` en el ledger local.
Lectura de summary RED/GREEN confirma resultados; docs no ejecutó tests/imports.
Ruff/format de nueve archivos pasan; mypy canónico baseline 8087/current: 79 errores/
20 archivos/65 fuentes en ambos, mensajes nuevos `{}`. Es no regresión comparativa,
no una base mypy global limpia.

Wheel/sdist nuevos CPython3.13.15 y probe off-repo `-I` no editable en
`.superpowers/m2a-wheel-catalog-probe-7bfd0cb.json`, observado
2026-11-06T00:43:49.472905Z: 65 archivos Python byte-idénticos, schema 2/FTS5;
root informa foreign_key_check vacío/integrity_check=ok. Lectura del probe confirma
head, hashes, formato no editable y ausencia de hardware/proveedor.

| Artefacto de 7bfd0cb | SHA-256 |
|---|---|
| here-0.2.0-py3-none-any.whl | `e2f9c3ff09a5d5b41fcec9c35c1fab149294e9901f276e042bd2ce0bd12b0827` |
| here-0.2.0.tar.gz | `499d9249202451e95dafb3718dd78f2004bc825659f5810659f401a5707e92ee` |

**Full 3: 8 fallan/945 pasan/7 skips en 364,23 s**, iniciado solo a
2026-11-06T00:44:04.5472024Z con wheel nuevo; logs/XML
`.superpowers/m2a-integrated-final-3.txt`/`.xml`. Lectura independiente confirma
XML 960 casos/8 failures/0 errors/7 skipped/interno 362,276 s; los dos casos de
wheel cli_main/gui_main no tienen failure/skip y pasan (3,593 s/2,747 s).

Los ocho fallos son TypeError por `before_metadata_commit` no aceptado por dos
wrappers de `tests/test_capture_recovery.py`, en el hijo real y `publish_at`
simulado. Afectan fases reales pending/final_before/final_after/remove y simuladas
pending_before/pending_after/final_before/final_after. El autor RED corrige solo
forwarding del keyword opcional en ambos wrappers conservando assertions y cortes
de crash. Corrección autor `c3a3ccbcf2928502cbf0d0881fdfee3d7f86d84a` integrada en
root `ef70f78cfc9c8f2910e77b2b2818ce2e6b4d71ae`, solo tests; foco 13 (6 reales/
7 simulados) pasa en24,82 s, leído en log real. Autor compara 114 assertions
idénticas por AST; lectura del diff confirma wrappers y cortes intactos. SHA del
archivo `5E542C069A811CC3F209B55815EC52B5D953ED5F977699AF18D7C86B9582E134`;
reportes `capture-fixture-forwarding-report.md`/`capture-fixture-forwarding-focus.txt`.
Source tree sigue `2b4036f7deb905efb0a8836f378d267a066564b4`; tests tree nuevo
`30c88848b3cf42c9ce4443328e3c8e0100e2af44`. Full 4 empezó solo a
2026-11-06T00:54:42.9822634Z, log/XML `.superpowers/m2a-integrated-final-4.*`;
**953 pasan/7 skips/cero fallos en 358,94 s**. Lectura independiente de log/XML:
960 casos/0 failures/0 errors/7 skipped/interno 358,621 s; ambos wheel CLI/GUI
pasan sin failure/skip (3,018 s/2,634 s). Root confirma exit 0. Los siete skips son
los mismos privilegios symlink, nunca tests aprobados. No cambia producto; el wheel/probe 7bfd sigue
siendo exacto para fuente sin cambios. El full anterior940/7 no prueba este head.

| Nivel vigente | Resultado y límite |
|---|---|
| 1 · Implementado | Tanda R38 fuente7bfd y fixtureef70 con full4 pasando; tarea3 aceptada por review técnica final, GR1–GR3 ADDRESSED; grupo/merge pendientes |
| 2 · Verificado automáticamente | RED/GREEN/foco 26, fixture 13, static sin nuevos errores, wheel/probe exacto y full 4:953/7/358,94 s con ambos smokes pasando; full 3 fallido conservado; CI pendiente; datos sintéticos |
| 3 · Certificado | Sin nueva certificación hardware/proveedor/instalador/upgrade limpio; dos horas omitida por ruling 5 |

R35 exige merge A y PRs docs de contratos antes de chats B/M3 A; siguen sin crear.
Versión 0.2.0, criterios, calidad/privacidad y meta 1.0.0 intactos. Copilot sobre head
actual, CI Windows exacto y merge guardado pendientes. Todas las suites fallidas
anteriores y el timeout de causa no probada conservan fuentes y límites originales.

## Runs

Sanitized, versioned observations from the real synthetic-provider runs are in
[`M1_PROVIDER_EVIDENCE.json`](M1_PROVIDER_EVIDENCE.json). Only authored fixture
content, source formats, provider segments and audio hashes are included; no local
session paths, credentials or private recordings are published.

- 2026-10-03: original main `2bdb6ef`, 163 tests passed (Python environment in original
  checkout), and fresh managed worktree baseline 163 passed (Python 3.14.7, 42.19 s).
- Windows default device enumeration: microphone `Microphone (3- Arctis Nova 7P)`,
  44100 Hz, two channels; loopback `Headphones (3- Arctis Nova 7P) [Loopback]`,
  48000 Hz, two channels. Enumeration only; no claim of captured content.
- 2026-10-03 01:44 America/Montevideo: configured real provider, model
  `gpt-4o-transcribe-diarize`, accepted a generated Windows TTS fixture (~11 seconds).
  Production SessionProcessor preserved audio, four correct source utterances, four
  provider timestamp ranges and speaker A with request/chunk scope in `segments.json`.
  Evidence is local ignored `.superpowers/provider-smoke/result.json` plus session
  `20261003_014354`. No private recording was uploaded; no credential was displayed or
  written to evidence. This verifies single-request provider integration, not speaker
  identity across requests or full long-duration acceptance.
- 2026-10-03 02:05 America/Montevideo: alternating Windows David/Zira voices in two
  synthetic stereo sources at 44,100/48,000 Hz (26.159 seconds) passed the actual
  mixing, normalization, provider and artifact path. Seven provider segments retain
  timestamps and alternating A/B speakers in request scope; source format/frame
  provenance and normalized audio are preserved. Local evidence:
  `.superpowers/provider-multisource/result.json`, session `20261003_020516`.
  A spurious quote in the first utterance is preserved as original provider output.
  The first returned start precedes its synthetic source offset by 300 ms; later
  utterance starts are within 40 ms. This measures provider estimates, not an exact
  acoustic alignment guarantee, physical capture or long-meeting certification.
- Capture correctness suite at review-fix commit `4860095`: 211 passed, including
  ten regressions for the two Copilot findings. Changed-file Ruff and diff checks pass.
  Hosted Windows/Ubuntu tests and wheel/source builds passed at CI correction head
  `545174e`, run `37099618688`.
- Hosted review-fix CI at `240858e`, run `37103530702`: 266 tests passed in Windows
  (8.35 s) and Ubuntu (7.71 s), including the locally skipped symlink test; wheel and
  source builds passed. This is evidence for that immutable head, not later commits.
- 2026-10-03 05:37 UTC, code `5ec4e92`: short actual default-device capture with an
  authored TTS fixture on loopback, pause/resume and stop. Wall duration 8.281 s,
  pause 2.000 s, stop latency 0.107 s. Microphone: 271,360 frames at 44,100 Hz,
  stereo (6.153 s); system loopback: 295,936 frames at 48,000 Hz, stereo (6.165 s).
  Persisted, returned and live frame counts matched for both sources; nonzero loopback
  signal observed. No provider call; probe-owned raw audio was removed. The original
  probe used raw integer samples for peak, so no calibrated amplitude/clipping claim
  is made. This verifies a short device/control path, not long capture, journal recovery
  or installed-runtime behavior.
- Corrective code `7ed996a`: one full local offscreen suite, 385 passed/6 skipped in
  10.62 s. New tests reproduce external-entry recovery routes, partial output writes
  and reversed timing across aliases/objects/typed serialization. Real hardlinks and
  junctions passed; six symlink cases require local Windows privileges. Hosted checks
  for the final PR head are recorded in the PR and evaluated before merge.

- First M1 capture group merged 2026-10-03 07:52:15 UTC: PR #12, exact reviewed
  head `3162a74`, merge `ca07aed`. Current-head CI `37107198007` passed 469 tests
  on Windows (14.24 s, no skips), 467 on Ubuntu (7.97 s, two Windows-only junction
  skips), and wheel/source builds on both. All six locally skipped symlink cases
  ran successfully on both hosts. Local final-code suite: 463 passed/6 skipped in
  12.98 s; independent review accepted the two latest corrections. Final Copilot
  review `5399598693` confirms the fixes and records the legacy private CLI helper
  limitation assigned to desktop Task 1; no full-M1 completion is claimed. Details:
  [`M1_CAPTURE_EVIDENCE.json`](M1_CAPTURE_EVIDENCE.json). Short physical observations
  retain their original code provenance in
  [`M1_NATIVE_EVIDENCE.json`](M1_NATIVE_EVIDENCE.json).

## Measurement decisions

Desktop source `76d317a` passed 558 tests with six existing local symlink-privilege
skips (53.72 s), separate Task 1/2 independent reviews and a bounded native Qt check.
The native check observed actual 44.1/48 kHz default-device names, asynchronous
three-second quiet microphone and authored-tone loopback diagnostics, credential-free
local recovery and a paused save-exit with intentionally injected local transcription
failure. Audio remained locally retryable until probe-owned cleanup; no provider call
was issued. The maximum Qt heartbeat gap was 49.6 ms. This is source-runtime evidence,
not frozen or long-provider acceptance; details and limits are in
[`M1_DESKTOP_EVIDENCE.json`](M1_DESKTOP_EVIDENCE.json).

Whole-branch corrective source `490b77c` passed 569 tests with six existing local
symlink-privilege skips (56.92 s) and scoped independent acceptance. A native Qt
authored-WAV probe confirmed recovery when the normalized file is already absent,
retained choices after missing-key failure, and an explicit retry after editing the
effective configuration in the same window. It rebuilt 240 frames while preserving
identity/selected filename/raw bytes; no physical capture or provider was used.


PR [#13](https://github.com/srodriguez-lefebre/here/pull/13) is open. Initial hosted
checks at `ef7010e` failed: Ubuntu exposed eager PortAudio initialization in pure
subprocess imports and a Windows-only path assumption in a test; Windows reported a
native Qt teardown exception whose cause remains unconfirmed. Commits `cc947e0` and
`98e19b1` defer unrelated Linux hardware loading, make platform tests explicit, and
address Copilot review `5400263899`/inline `4172753832`: retain the original child
capture error once instead of obscuring it with a generic parent error. Real child
failure/timeout/death regressions passed. The final committed-source suite on actual
Python 3.13.15/Qt 6.11.2 passed 581 tests with six existing local privilege skips
(56.67 s); scoped independent review accepted the corrections. Bounded Qt diagnostics
did not reproduce the native exception; verbose hosted diagnostics were added without
a speculative product patch. A new current-head Copilot review and hosted checks
still precede merge. Installer and long-duration M1 acceptance remain open.


A second hosted run at `62089a4` exposed a post-stop read-watchdog race and repeated
the native Qt teardown failure. Copilot review `5400371073` also identified the
watchdog issue in its body. Commits `0b29897` and `63030f0` use the dedicated closing
deadline after stop, deliver background results only after actual worker-thread exit,
and retain/drain test desktops before widget destruction. Three deterministic failing
regressions verify the closing cause and normal/closed job ownership; six corrected
cases pass. Final source `63030f0`, Python 3.13.15/Qt 6.11.2: 585 passed, six existing
local privilege skips (56.93 s), scoped independent acceptance. A native Windows 11
Qt authored-WAV recovery/retry/exit check also passed with actual cleanup, no provider
or hardware, and 41.8 ms maximum heartbeat gap. These contract corrections do not
prove the original access-violation cause; new-head hosted checks and Copilot review
remain merge gates. M1 installer and long-duration acceptance are still open.


Hosted CI at `bd90996` passed 591 Windows tests (50.64 s, no skips), 588 Ubuntu
tests (33.28 s, three Windows-only skips), and wheel/source builds on both. Copilot
review `5400431791` then identified a high-severity postcommit cleanup defect and a
medium empty-directory-variable defect; both were accepted. Commits `f141189` and
`e3b8917` stage obsolete files before metadata-last publication, restore on handled
precommit failure, retain failed-rollback evidence, and keep owned cleanup failures
from falsifying committed success; empty LOCALAPPDATA/XDG uses the home fallback.
Thirteen RED cases became fifteen GREEN cases. Final committed-source suite:
600 passed, six existing local privilege skips (57.67 s), with scoped independent
acceptance. New-head hosted checks and Copilot review remain merge gates. Retained
owned backups and handled-I/O rollback are explicit limits; no atomic process-kill
transaction or full-M1 completion is claimed.


Hosted checkpoint `9299d59` passed 606 Windows tests (56.09 s, no skips),
603 Ubuntu tests (33.85 s, three Windows-only skips), and wheel/source builds.
Copilot review `5400522452` then found two medium body issues. Both are fixed:
`7b5a124` scopes recovery identity to its validated directory and journal
reservation; `3100d3e` makes only completed capture-file cleanup best effort,
preserving completed artifacts and persisted events even when residual WAV/path
validation or deletion fails. Direct discard/cancellation, precommit/provider/
publication failures and actual live/native closure remain strict. Seventeen RED
failures became twenty-four GREEN cases at `3100d3e` (624 passed, six existing
local privilege skips, 63.45 s). Scoped review exposed a copied-session retry
association defect: `e6e93a0` associates only the exact journal reservation,
leaving foreign bytes intact and invalid journal/path guards strict. Two RED
public-flow failures became nine GREEN cases. Final committed-source suite:
633 passed, 6 existing local privilege skips
(64.53 s); scoped corrective review accepted.
Residual capture evidence can remain after cleanup faults. Current-head hosted
checks and Copilot are still required before merge; full M1 remains open.


Copilot body review `5400663671` identified loss of original child-device errors
in a running controller: persistence and the UI selected the IPC wrapper even
though the journal retained the original cause. The accepted correction at
`9b21f57` derives capture errors from current validated journal events and
uses the persisted capture metadata in the desktop, preserving type, message
and occurrence time. Restart recovery uses the same persistence selection;
no-journal/parent-only failures retain a valid fallback. Meaningful regressions:
7 RED failures became
18 GREEN cases. Final committed-source suite:
654 passed, 6 existing local privilege
skips (68.06 s), with scoped independent acceptance. Previous
`35aed69` hosted CI passed 639 Windows/636 Ubuntu tests and both builds; new-head
Copilot and hosted checks are still required. Raw recovery and actual worker
ownership remain intact; no full-M1 or installed-runtime completion is claimed.


Copilot body review `5400816114` identified retryable audio candidates blocked by
a malformed optional meeting ID being used as a capture-journal locator.
Correction `0ca9a3a` checks canonical UUID form before journal lookup; absent,
malformed or noncanonical optional IDs associate no journal. Selected audio and
metadata remain validated, with their original identity values preserved. Canonical
journal document/path/media checks and exact reservation ownership remain strict.
This M1 compatibility rule grants no journal authority and does not certify M2
canonical catalog identity. Regressions: 15 RED
failures became 32 GREEN cases. Final source
suite: 677 passed, 6 existing local
privilege skips (71.7 s); scoped independent review accepted.
New-head hosted checks and Copilot remain merge gates; full M1 remains open.


Copilot body review `5400937500` identified CLI failure exits before actual worker
completion and pause requests hiding stalled device readers. Correction `662baba`:
CLI failure and interrupt exits cancel only active work and independently await unfinished actual worker completion in finally, so cancellation races cannot skip the fence and FAILED is not destructively cancelled. Original failures retain exit 1; original KeyboardInterrupt retains exit 130 with ordinary cleanup failure logged, without claiming a failed wait completed or catching BaseException.
Each actual child reader advances one monotonic counter only after active IO/write or paused availability/drain operations complete. Existing bounded ticks carry those counters separately from audio/live frames; parent deadlines renew only for strictly increased counters of that source. Missing, stale or lower values preserve history; sender activity and parent pause cannot mask a stalled reader. The separate post-stop closing deadline is unchanged.
Reader health originates from each actual child reader; parent pause state and
sender activity cannot certify device progress. Terminal failure does not grant
destructive cancellation. Real-gated CLI regressions reproduced four premature exits and two interrupt cleanup failures; final CLI/controller coverage passed 53 cases. Nine intended real-child watchdog failures became 16 passing pause cases, including either stalled source, blocked paused drain/availability, stale/missing/rollback ticks, healthy pauses, resume and paused stop with actual child/worker closure.
Final source suite: 705 passed, 6
existing local privilege skips (114.77 s); scoped independent
review accepted. New-head hosted checks and Copilot remain required; full M1 is open.
Actual Windows 11 two-source smoke at this source passed: 44.1/48 kHz stereo, 4.007 s healthy pause with a 3 s reader deadline and unchanged primary frame counts, both sources resumed, then paused stop in 0.262 s. Actual helper/owned threads closed; provider calls were zero and owned raw audio was removed after closure. This is short native reader/IPC proof, separate from GUI, frozen and long acceptance.


Copilot review `5401125631` identified healthy inserted-silence catch-up being
classified as a stalled reader and prior normalized WAVs remaining orphaned after
managed raw-audio retries. Both findings were accepted. Final source `1fa3688`:
Each reader advances its progress counter after each successfully inserted silence write and live delivery. Per-block stop/pause checks, explicit scheduling-gap journal evidence, independent reader watchdogs and the distinct closing deadline remain in place; blocked writes still time out.
Only after final completed/failed metadata publication, cleanup considers the prior validated recoverable normalized filename (audio.wav or audio_<32 lowercase hex>.wav). It rereads committed metadata, verifies final status/identity/current audio, protects selected input, current output/recoverable references and prior/current capture sources, revalidates containment/link safety, and removes only that single unreferenced prior file. Unknown files/names remain. Expected cleanup faults warn without replacing committed success or the original provider failure. Managed normalization failure preserves all prior manifest/error/audio bytes; new-session failure publication is unchanged.
Three real-child healthy catch-up RED failures became five passing catch-up cases; reader guards passed 107 cases. Thirteen authored-PCM cleanup/normalization RED failures with two existing publication-retention guards led to a final 243-case CLI/output focus with six existing privilege skips; unknown/current/raw references and cleanup faults are covered.
Final committed-source suite on CPython 3.13.15 / Qt 6.11.2: 734
passed, 6 existing local privilege skips, 138.64 s.
Changed-file lint/format and diff checks passed; scoped independent review accepted.
New-head Windows-only CI and formal Copilot review remain required before merge.
The user explicitly omitted two-hour capture/resource and long generated-audio
transcription acceptance; neither is run or claimed as passing. Finish remaining
Windows distribution and revised-scope M1 closure, then stop.


Copilot review `5402529641` found message-less background exceptions becoming
empty error strings and being treated as successful diagnostics/retry. Source
`843279c` now preserves nonempty messages and reports the actual exception type
when its message is empty; `None` remains the success sentinel. Actual worker/QTimer
ownership and closed-job delivery semantics remain unchanged.
Three actual Qt empty-message RED failures became 22 passing background/desktop cases, including visible diagnostic errors and retained explicit retry selection. The test-only pause diagnostics separately passed real-child failure-reporting experiments and all 33 isolated-capture cases.
Final committed-source Windows suite: 740 passed,
6 existing local privilege skips in 140.88 s;
changed-file checks and scoped independent review passed.
Historical Windows CI `37150084536` at `d89a386` failed one pause-marker assertion
with 739 other cases passing. The exact case and 12 bounded real-child repetitions
passed locally; its original cause remains unconfirmed. Test-only commit `0576648`
adds failure diagnostics after actual owned reap without changing timeouts,
watchdogs or active journal access. Its isolated-capture focus passed 33 cases.
New-head Windows CI and formal Copilot review remain gates. User-omitted long
capture/resource and long transcription cases remain omitted, not passed.

Long meeting means at least 7,200 seconds of recording wall time excluding deliberate
pauses. Compare known playback markers and recorded durations; do not require exact
hardware-clock synchronization between two sources. Initial marker seek tolerance is
250 ms. Memory must remain bounded by queue and current-chunk budgets; metadata may
grow with the number of chunks. Set a concrete hardware memory budget after measuring
the bundled application's idle baseline, and report baseline plus delta.

Clean-install verification must use an independent Windows environment without the
developer virtual environment or repo on PATH. A bundled executable launched from a
temporary directory tests independence but alone does not prove a clean installation.


## 2026-11-27 — M3 A · R75 distribución nativa Windows y rendimiento

Nivel 2 en el candidato local `4ba043ec4a4ee0f55281fde78a1678eb237f0aa4`.
La revisión independiente estática aprobó ese head. Su corrida pública
`r75-public-p95-4ba043e` falló con p95 de 530,14 ms frente al límite
estricto de 500 ms. Completó cinco precalentamientos y 40 muestras
válidas. SHA-256 del JUnit
`d6ee080d7f82121b6e09ab5c113a47a39b7b3150e7451e1baf0a0d177230fd6e`.

- Paridad v2 y R50 en `ed571ed`: 160 pases y una omisión intencional
  de captura de oráculo. El smoke del paquete staged ejercitó dos lotes
  nativos FTS para 257 filas y reprodujo el oráculo v2.
- El build aislado de `2ee8ac6` compiló con Zig fijado y descartó
  variables de compilación inválidas del entorno padre. El RED del
  bundle anterior registró dos errores de setup por ausencia de la DLL.
  El RED de carga `7f78f1d` dio un fallo y dos pases. Su GREEN dio tres
  pases e incluyó la recuperación canónica dentro de la misma vista R50
  ante el rechazo de SQLite y errores visibles de configuración.
- Diagnóstico instrumentado separado del mismo head, 2+8. Medianas
  de 246,94 ms para ACTIVE, 116,78 ms para FTS nativo y 2,78 ms para carga
  de la DLL. R76 aborda el encoding de ACTIVE. La instrumentación queda
  acotada al diagnóstico de nivel 2.

La corrida diagnóstica de paquete real `46028557240` sigue pendiente en
este checkpoint. El candidato combinado todavía debe medir p95 público y
heartbeat Qt. [Paquete 46028557240](https://github.com/srodriguez-lefebre/here/actions/runs/46028557240)

Recibos `build-2ee8ac6.json`, `package-red.xml`,
`load-refusal-red-7f78f1d.xml`, `load-refusal-green-02.xml`,
`r75-public-p95-4ba043e{.log,.xml,-exit.json}` y `phases-4ba043e.json` en
`C:/Users/savar/.codex/evidence/here/m3-native-windows-distribution-20261127/`.
Los recibos `green-focused-fixed.xml` y `staged-package-smoke.xml` están en
`C:/Users/savar/.codex/evidence/here/m3-search-native-v2-equivalence-01/`.


### Seguimiento R75 · Paquete diagnóstico Windows 46028557240

Nivel 2 para el paquete construido sobre el head exacto
`4ba043ec4a4ee0f55281fde78a1678eb237f0aa4`, con
`tracked_tree_dirty: false`. El workflow terminó en verde. El foco
Windows pasó 88 casos con cero fallos, errores u omisiones. Los seis
recibos de CLI y GUI confirmaron activación nativa sin API key, fuera
del repo, tras instalar y tras reinstalar. Se verificaron los SHA-256 de
los seis archivos publicados, incluidos wheel y archivos de procedencia.

| Componente | SHA-256 |
|---|---|
| DLL nativa | `a5d7b4e9fa6e54705645ed0a3047c7a0662ba2021ce165d62376a9cb92331e0b` |
| Instalador | `e47793c9435f884c828c81c8df47587253e162be42f7aa6967ef75998842f6c0` |
| ZIP portable | `6d5d6bae825cc79adfae704623c6cedb1feb777b89fd0d3057a49b1b3ec68e10` |
| Inventario | `7fe85bc3a939e0d840d146e86760c13737a2baa7b55710c58fafa5480cac139a` |

El p95 público de 530,14 ms sigue fallido. Quedan pendientes los gates
Windows, el p95 público y el heartbeat Qt del head combinado con ACTIVE.
Recibo `package-46028557240-receipt.json` en
`C:/Users/savar/.codex/evidence/here/m3-native-windows-distribution-20261127/`.
[Paquete 46028557240](https://github.com/srodriguez-lefebre/here/actions/runs/46028557240)


### R76 · Gates locales de búsqueda en el candidato combinado

Nivel 2 en `7b04f768ca633a2e42e52b65fe92328721e99aef`, con aprobación
estática independiente. Un solo proceso ejecutó ambos gates en serie
sobre el mismo candidato. El JUnit registró dos pases, cero fallos,
errores u omisiones. Pytest emitió dos avisos por la marca `slow`.

- Búsqueda pública: 397,395940002 ms p95 frente al límite de 500 ms,
  con cinco precalentamientos y las 40 muestras válidas.
- Heartbeat Qt: gap máximo de 9,462 ms frente al límite de 50 ms,
  988 ticks, ocho consultas entregadas, cero errores, todos los workers
  drenados y tres sellos de corpus iguales.

El foco ACTIVE `r76-active-green-02.xml` de `44c1bc1` registró 175 pases
y una omisión. El SHA-256 del C compilado, idéntico en la integración, fue
`7a860838c875bf4d25b95c98558ef465f9d5a1474b5af4f0e72d40ad28b0981b`.
El RED de la semilla del smoke `91417c5` produjo un fallo. El GREEN
obtuvo un pase con un único resultado real de búsqueda sin degradación.
SHA-256 de la DLL staged
`62a302398c119baa1b2db4d508a9b6cd76ebe210aa2433a375754684bbef7ab4`.

Los gates locales de rendimiento pasaron. La suite completa local
`r76-full-7b04f76` seguía en curso al registrar este checkpoint.
Quedan pendientes los gates Windows finales y el merge. La corrida
fallida de `4ba043e` sigue registrada como evidencia histórica.

Recibos `r76-product-gates-7b04f76.xml`, su log y exit JSON,
`r76-active-smoke-red-91417c5.xml` y `r76-active-smoke-green-01.xml` en
`C:/Users/savar/.codex/evidence/here/m3-native-windows-distribution-20261127/`.
SHA-256 del JUnit de gates
`C8619BBBF4BF5AA418FAF0C31C8BB27562F350ED9C768EF8CC63EF38B573AB28`.
El foco ACTIVE está en
`C:/Users/savar/.codex/evidence/here/m3-native-active-v2-20261127-01/`.


### R76 · Suite local con DLL real y corrección del control FTS

Nivel 2 en `7b04f76`. La suite `r76-full-7b04f76` terminó con 1.699
pases, un fallo, 23 omisiones y dos avisos, sin procesos remanentes.
El control stock de inversión FTS esperaba el SQL de escaneo por rowid
ascendente cuando se seleccionaba el camino nativo. Las comprobaciones de
digest y replay canónicos pasaron. `2286bd7` fuerza el camino stock solo
en ese test y conserva todas sus aserciones. El foco pasó 13 casos con
el mismo perfil de DLL y cubrió replay stock y nativo.
`0d45b03` solo cambió el formato del test.

El paquete diagnóstico Windows `46031147574` terminó en verde sobre
`c7695c791cddd16ced8721b36d297963115dc359`. Los gates Windows finales
sobre el descendiente con la corrección de test y documentación siguen
pendientes. [Paquete 46031147574](https://github.com/srodriguez-lefebre/here/actions/runs/46031147574)

Recibos `r76-full-7b04f76.xml`, `r76-full-7b04f76.log` y
`r76-stock-native-inversion-2286bd7.xml` en
`C:/Users/savar/.codex/evidence/here/m3-native-windows-distribution-20261127/`.
SHA-256 del JUnit de la suite
`533309B72A746F0639940876E0E48468D5C525C0C5BDB12F6BF1FE381C4B9187`.


### Cierre de M3 A · PR #28

Nivel 2 para búsqueda y Biblioteca de M3 A. El merge protegido
`a1a83629cdfab64dd249f877cdd443e7f7d96b08` coincidió con el head
revisado `3a9cc11afe7e11c76d4bc197968d09b1b1ef9dc7`. Ambos tienen el
árbol `f40b16f902f5f7313aff7d04fa5a77cf846e21a5`. En ese head exacto,
CI Windows pasó con 1.619 casos y 104 omisiones. El paquete Windows
0.3.0 pasó 110 casos nativos y seis smokes de activación real en
ejecutables congelados, con CLI y GUI fuera del repo, instaladas y
reinstaladas. La procedencia identifica el head exacto y un árbol
limpio. Se comprobaron seis hashes externos y las 736 entradas
del inventario del ZIP.
[PR #28](https://github.com/srodriguez-lefebre/here/pull/28) ·
[CI Windows 46032934133](https://github.com/srodriguez-lefebre/here/actions/runs/46032934133) ·
[Paquete Windows 46032934126](https://github.com/srodriguez-lefebre/here/actions/runs/46032934126)

El wheel no editable del mismo head pasó cinco casos y devolvió un
resultado real sobre un corpus sintético. El wheel ordinario se publicó
sin manifiesto ni DLL nativos y la búsqueda usó la ruta Python.

| Componente o recibo | SHA-256 |
|---|---|
| DLL Windows | `2eae69fcdbfcdf42ca0709c8697fa3f434de7bde4eafc606dab175faa456e566` |
| Instalador | `639cc43ecc3f5bbc5648bb86b5a4cd0cb986a1985dace9af7ae140fd7232e88c` |
| ZIP portable | `d42dd62fc86560e1cd4d02b9dbc6eadb7750d8fc66658c3ad0db32e387ddfc89` |
| Inventario | `5920e08f860efe7383afa5e59510db03197f9c1eb3126a7e7b77b88275d11723` |
| JUnit nativo | `ddba77068d9115aab1d57e332323ae0fd8e9fbed6d0a091255c9e87ba7249e2d` |
| `package-46032934126-verified.json` | `af049dadb41acf542bdf9828d1352ce52b0528241c2ef46f925cd3ca699fd67a` |
| `r76-wheel-search-3a9cc11.json` | `3908660974d4d9b244de650ddbf78b33e460aa61f52f79a65b3ce541cf68df64` |
| `r76-wheel-3a9cc11.xml` | `3892e83d7999c345bb0580e26c6fba2ba60ddf55efa6431aa81703a558526877` |

Los recibos están en
`C:/Users/savar/.codex/evidence/here/m3-native-windows-distribution-20261127/`.
Los gates de p95 y heartbeat conservan el recibo local de `7b04f76`.
La suite histórica de 1.699 pases, un fallo y 23 omisiones y el
foco corregido de 13 pases conservan sus propios resultados.
La navegación integrada de M3 B y el release 0.4 siguen pendientes.

## M3 B · Candidato integrado para 0.4.0

Nivel 2 en `063d974f66ac42da85a82474cfc900a1335e54f3`. La búsqueda
pública obtuvo 395,381 ms p95 frente al límite de 500 ms y el heartbeat
Qt registró un gap máximo de 13,2683 ms frente a 50 ms. El workflow de
paquete Windows integrado terminó en verde sobre ese mismo head.
La suite local exacta en Windows terminó con 1.801 pases, 24 omisiones y
dos avisos en 708,50 s. El recibo de salida registró código 0 y cero procesos
remanentes. El alcance de nivel 2 incluye resolución y navegación de evidencia,
seek del adaptador con backend simulado, cambio de reunión, controles durante
captura, contrato CLI y accesibilidad. CI Windows sobre el head final de PR #30,
merge y release 0.4.0 siguen pendientes.

Recibos `m3-b-r76-full-063d974.xml` y `m3-b-r76-full-063d974-exit.json` en
`C:/Users/savar/.codex/evidence/here/m3-native-windows-distribution-20261127/`.
SHA-256 del JUnit
`21A46BD91C6D5E99D8F18CE54DF3F0C8EE5431D61948EE74393A74978FBB9EF4`.
[Paquete 46036939106](https://github.com/srodriguez-lefebre/here/actions/runs/46036939106)

La prueba de seek del 27 de noviembre sobre el paquete de `912f63f`
es evidencia histórica de nivel 3. Registró cuatro marcas a 1×,
con máximo de 36,2448 ms de error absoluto más incertidumbre frente
al límite de 250 ms, en render Media Foundation con loopback Windows
por proceso. Los recibos están en
`C:/Users/savar/.codex/evidence/here/m3-b-seek-912f63f-20261127/`.

### M3 B · Adjudicación de seek real por equivalencia (R78)

La corrida real `m3-b-seek-912f63f-20261127` es la evidencia de nivel 3
para el criterio 13. En Windows 11 Home Single Language 10.0.26300,
AMD Ryzen 9 5900HS, Media Foundation renderizó a 1× cuatro marcas del WAV
sintético. Su cota máxima de error absoluto más incertidumbre fue
36,244753 ms frente al límite de 250 ms. SHA-256 del WAV
`eac58e90b86607135ad0a30562a36f68b2914b95dc81e77a3553b7b664b4cabc`.

La revisión independiente comprobó la equivalencia entre ese paquete y el
integrado `063d974` (nivel 2). Se conservaron el código de audio, UI,
player, bridge, resolver y hook Qt. El preflight R50 preserva la ruta
válida. Coincidieron por ruta y SHA-256 155 componentes Qt, PySide,
Shiboken, Python y CRT, incluido el único plugin Media Foundation.
Las 154 entradas de `base_library.zip` también coincidieron. El inventario
registró siete archivos cambiados (ejecutables, ZIP, metadata y avisos)
y cuatro agregados de la distribución nativa. En la suite integrada
pasaron 143 controles funcionales de citas, R50, UI, reproducción y CLI.

El escritorio bloqueado impidió medir un render nuevo sobre `063d974`.
R78 acepta el criterio 13 con la medición real histórica y la equivalencia
verificada. La corrida de paquete integrado `46036939106` permanece como
evidencia separada de nivel 2.

Recibos `playback-package-equivalence.json` y
`frozen-stdlib-equivalence.json` en
`C:/Users/savar/.codex/evidence/here/m3-b-seek-063d974-20261127/`.
[PR #30](https://github.com/srodriguez-lefebre/here/pull/30)

### Cierre de M3 · 0.4.0 · Criterio 18

El PR #30 mergeó a las 14:21 de Montevideo como
`7239ba64e03e7e3230b36b5d8d952cefbbe54e47`. El head revisado
`d29f83a1c7f69caa3261bb7ddab579a75d4bc4b9` y el merge comparten el
árbol `edd59e8088c01d1343e32f58e69f85509ea51f4a`.

CI Windows pasó en modo offscreen con credencial sintética, con
1.720 pases, 105 omisiones y dos avisos en 633,87 s. También pasó la
construcción de wheel y sdist. El paquete Windows 0.4.0 del mismo head
publicó el artefacto `15219935874` con procedencia de árbol limpio.
Se verificaron seis hashes externos, 776 entradas del inventario del
ZIP, 110 controles nativos y seis smokes con activación nativa sin
credencial real. Pasaron el control QtMultimedia, instalación y
reinstalación con conservación de datos.
[PR #30](https://github.com/srodriguez-lefebre/here/pull/30) ·
[CI 46039586001](https://github.com/srodriguez-lefebre/here/actions/runs/46039586001) ·
[Paquete 46039585947](https://github.com/srodriguez-lefebre/here/actions/runs/46039585947)

La distribución y CI aportan nivel 2. La comparación con el paquete
`46036939106` verificó 156 rutas de ejecución con hashes idénticos,
incluido el único plugin Media Foundation. El nivel 3 corresponde al
render de `m3-b-seek-912f63f-20261127`, adjudicado por R78. La instalación
limpia independiente de M5 conserva su gate abierto.

Recibos `ci-46039586001-verified.json`,
`package-46039585947-verified.json` y
`package-46039585947-playback-equivalence.json` en
`C:/Users/savar/.codex/evidence/here/m3-native-windows-distribution-20261127/`.

## Checkpoint local de M4 A · 2026-11-30

**Nivel 2 parcial, con datos sintéticos en Windows.** Las filas de M4
siguen abiertas. Los focos cubren selección explícita, recuperación
acotada, cobertura y revalidación en T1. En T2 cubren evidencia local
con citas, abstención, extracción conservadora bilingüe y cancelación.
La revisión estática independiente aprobó las fuentes exactas de T1 y T2.

| Corrida | Fuente exacta | Resultado |
| --- | --- | --- |
| `t1-fixed-focus` | `429c88be3c34741873505a1a9f3dbd4c31189458` | 311 pases, sin omisiones, fallos ni errores. |
| `t1-full` | `429c88be3c34741873505a1a9f3dbd4c31189458` | Fallida. 1.737 pases, 121 omisiones, tres fallos y un error de preparación. Los 37 casos de modelos y recuperación de T1 pasaron. |
| `t1-full-deadline-replay` | `429c88be3c34741873505a1a9f3dbd4c31189458` | Los cuatro casos de captura, limpieza y borrado pasaron con los plazos originales. La causa de los vencimientos en la suite completa sigue abierta. |
| `t2-final-focus` | `a06ce017d9c584559b78e0bf1e935581424c7ad8` | 68 pases, sin omisiones, fallos ni errores. |
| `t2-full` | `a06ce017d9c584559b78e0bf1e935581424c7ad8` | Interrumpida al 19 %, con salida −1 y sin JUnit. |
| `t2-full-resumed-02` | `a06ce017d9c584559b78e0bf1e935581424c7ad8` | Suite local verde. 1.772 pases, 121 omisiones, dos avisos y cero fallos o errores en 868,14 s. |
| `t3-mock-red` | `072fbda4aec4750687689320b92eff153fc3acf2` | RED previo a la implementación. 17 fallos, 13 errores de preparación y una omisión del smoke opt-in R19. |

Los recibos de salida y los JUnit disponibles están en
`C:/Users/savar/.codex/evidence/here/m4-grounded-20261130-01/`.
La suite completa local acredita nivel 1 para T2 en esa fuente exacta.
El candidato integrado de T3 `46d740be60ac964ac4c342c4ec54a531ca422de0`
recibió aprobación independiente. Su verificación automatizada sigue en
curso. Para M4 A quedan pendientes la suite completa integrada, CI
Windows y el merge. El smoke con proveedor real sigue pendiente para
nivel 3. La prueba de dos horas permanece **omitida por ruling 5**.

## Seguimiento de revisión de M4 A y RED de M5 B · 2026-11-30

**Nivel 2 parcial en Windows con datos sintéticos.** La revisión del grupo
identificó un P1 de revalidación R50 antes del primer envío al proveedor y
de cada reparación, y dos P2 sobre metadatos opcionales ligados a la
acción y fechas locales que describen el objeto.

| Corrida | Fuente exacta | Resultado |
| --- | --- | --- |
| `t3-focus-resumed` | `46d740be60ac964ac4c342c4ec54a531ca422de0` | 104 pases y una omisión del smoke R19 en 8,18 s. |
| `t3-full-resumed-02` | `46d740be60ac964ac4c342c4ec54a531ca422de0` | Detenida al 10 % al sustituir el candidato por el hallazgo P1. Salida −1, sin JUnit. |
| `t3-p1-egress-red-causal` | `32714be7ebb7e02a2d555f44212acac6f2bf0a34` | Cuatro fallos causales del P1 en 3,56 s. |
| `t3-p1-egress-focus` | `ae5151ec20d6fccb293948986fbc6de19ff31394` | 38 pases en 5,22 s y aprobación estática independiente de la corrección P1. |
| `t3-extraction-review-red` | `550d219d1ae0c49673b8602643e012045880960d` | Cuatro fallos esperados de los P2 y tres controles positivos en 2,22 s. |
| `t3-final-focus-81846b4` | `81846b4c085678a7cf18407779b701980536cc04` | 115 pases y una omisión del smoke R19 en 8,50 s. |
| `t3-final-full-81846b4` | `81846b4c085678a7cf18407779b701980536cc04` | Suite local verde. 1.819 pases, 122 omisiones, dos avisos y cero fallos o errores en 747,29 s. |

Los recibos están en `C:/Users/savar/.codex/evidence/here/m4-grounded-20261130-01/`.
La revisión independiente de `m4_grounded_group_review_sol` aprobó esa
fuente exacta y dio por resueltos los tres hallazgos. La suite completa
local acredita nivel 1 para esa fuente integrada. El foco sintético sigue
siendo evidencia parcial de nivel 2. Quedan pendientes CI y el paquete
de Windows sobre el head exacto, y el merge.

**Nivel 3 · Smoke real R19.** El 2026-11-30 (UTC), el único smoke opt-in
en `81846b4c085678a7cf18407779b701980536cc04` pasó la preparación, la
ejecución y el cierre, con código de salida 0. Usó solo texto sintético.
La certificación se limita a la salida estructurada de Responses con
`gpt-6-luna` y evidencia literal verificada. El proveedor informó 542
tokens de entrada, 60 de salida y 602 en total. El recibo
`t3-r19-provider-smoke-81846b4.json` está en el directorio indicado arriba.
Su SHA-256 es
`D132B906D73C12C147CCBC6C75A4E72A9319F3E4408F7A01B3256A90C79E7761`.

**M4 A, nivel 2 · Criterios 1 (proveedor simulado) y 2 (resolución de citas).**
`t3-three-meeting-provider-acceptance-retry` ejecutó un caso sintético
externo sobre `81846b4c085678a7cf18407779b701980536cc04`, árbol
`44b799c6935799a663a51a64dd39c1a67270ca9b`. Pasó en 3,69 s con código
de salida 0 y sin omisiones, fallos ni errores. De tres reuniones
elegibles citó dos distintas, con un POST simulado. `MemoryService`
resolvió las citas a la evidencia exacta y verificó un tiempo de inicio
medido en cero y un inicio ausente. El primer intento terminó durante la
recolección con código 4 por el parseo de una ruta de Windows. Ambos
recibos y el script revisado están en el directorio indicado arriba.

**M5 B, RED sintético.** En `37e1fa7ba8f090aa3b8ed1126184a71dc79e60af`,
`m5-b-mixed-playback-red-37e1fa7` registró un fallo causal y un control
positivo en 5,84 s. La cita de la revisión nativa posterior a una
importación de solo texto resolvió a `missing` donde se esperaba
`current`. Claims y aceptación de producto siguen abiertos. Recibo,
JUnit y logs en `C:/Users/savar/.codex/evidence/here/m5-b-windows-foci-20261130/`.

**M5 B, nivel 2 acotado.** El foco sintético
`m5-b-mixed-playback-green-750e7bb` en
`750e7bb1ff75dd368fb967c4a3ee1afef721c58a` pasó los dos casos ordinarios:
reutilizar el WAV importado y reproducir el WAV de la revisión nativa
posterior a una importación de solo texto. JUnit registró dos pases, sin
fallos, errores ni omisiones, en 3,592 s. El árbol coincide con Git y los
resultados coinciden con stdout. El recibo identifica los artefactos por
ruta y carece de hashes de referencia. Las demás filas y la verificación
de claims siguen pendientes.

## Checkpoint de M4 B T4 · 2026-11-30

**Nivel 1, persistencia y caché de T4.** La suite completa local de
Windows sobre el candidato aislado `6e102aabb4bc2a0455b2060c33f405b2dc4eb2d2`
terminó con 1.852 pases, 122 omisiones, cero fallos, cero errores y cinco
advertencias en 775,20 s. La fuente y las pruebas de T4 coinciden con la
integración `7adffb3af17d4f114faebedbb189963210b10d59`, aprobada en
revisión independiente por `m4_t4_review_sol`.

**Nivel 2, foco sintético de T4.** El mismo candidato pasó 118 casos y
omitió uno por falta de privilegio para enlaces simbólicos, en 153,12 s.
El alcance incluye persistencia atómica, revalidación R50 para reutilización
e historial, purga R51 de respuestas con fuentes incluso sin cita y los
dos lados del punto de corte de cancelación del writer. El RED ampliado
en `1148eb9` registró 31 fallos causales y cero errores. El RED del
punto de corte en `c188d5a` registró dos fallos causales.

Los recibos `t4-final-focus-6e102aa.xml`, `t4-full-6e102aa.xml`,
`t4-full-6e102aa.log`, `t4-full-6e102aa.exit.txt`,
`t4-final-red-1148eb9.xml` y `t4-cancel-cutover-red-c188d5a.xml`
están en `C:/Users/savar/.codex/evidence/here/m4-product-20261130/`.
T5 y los cambios transversales posteriores de presentación quedan fuera
de la suite de T4. La aceptación de producto de M4 sigue abierta. La
certificación de proveedor R19 corresponde a la corrida registrada de M4 A.

## Checkpoint de M4 B T5 · 2026-11-30

**Nivel 1, suite local integrada de M4 B.** En Windows x64 con Python
3.13.15, Qt offscreen y clave sintética, el head exacto
`e15b144b061ad2fa56c910fe229ac3fd1ef06daf` terminó con exit 0,
1.886 pases, 122 omisiones, cero fallos, cero errores y cinco
advertencias en 755,92 s. Los recibos `m4-product-full-e15b144.log`,
`m4-product-full-e15b144.xml` y `m4-product-full-e15b144.exit.txt`
están en `C:/Users/savar/.codex/evidence/here/m4-product-20261130/`.

**Nivel 2, focos sintéticos de Qt, CLI y presentación.** Sobre
`e15b144b061ad2fa56c910fe229ac3fd1ef06daf`, el GREEN transversal pasó
13 casos, sin fallos ni omisiones, en 21,04 s de reloj. El foco ampliado
pasó 259 casos, omitió uno por falta de privilegio para enlaces
simbólicos y registró cero fallos, en 87,63 s de reloj.
`m4_t5_review_sol` y `m4_product_contract_review_sol` aprobaron el
head exacto en revisión independiente.

El primer RED transversal en `2d097ca` registró 13 fallos, incluidos
cuatro con problemas de fixtures. Con los fixtures corregidos,
`fd757d5` registró dos fallos causales y dos controles aprobados.
Los recibos `t5-transverse-red-2d097ca.xml`,
`t5-transverse-repaired-red-fd757d5.xml`, `t5-transverse-green-e15b144.xml`
y `m4-product-focus-e15b144.xml` están en
`C:/Users/savar/.codex/evidence/here/m4-product-20261130/`.

El foco cubre la conservación de campos opcionales en Qt y JSON,
incluidas marcas ausentes y medidas en cero (R81). El checkpoint de
0.5.0 y el smoke R19 de la fuente final se registran más abajo.

### Seguimiento de tipos sobre `0709cbe`

El ajuste de tipos en `0709cbede8a2440446c419400655a161fd98f16b`
se limita a `src/cli.py`, `src/intelligence/store.py` y
`src/ui/intelligence.py`. `m4_t5_review_sol` aprobó la fuente exacta.
Ruff y diff-check pasaron. Mypy con el layout mapeado registró
117 diagnósticos tanto en la base `7701250` como en el candidato,
con el mismo multiconjunto y cero diagnósticos nuevos o retirados.
El script reproducible `compare-mypy-layout.ps1` y el resultado
`mypy-comparison-0709cbe.json` están en la carpeta de recibos.

**Nivel 2, foco exacto de Windows.** Los módulos `test_cli`,
`test_intelligence_store` y `test_ui_intelligence` dieron 104 pases,
cero omisiones, cero fallos y cero errores en 39,71 s, exit 0.
Los recibos `m4-product-typing-focus-0709cbe.xml` y
`m4-product-typing-focus-0709cbe.exit.txt` están en
`C:/Users/savar/.codex/evidence/here/m4-product-20261130/`.
La suite completa de nivel 1 corresponde a `e15b144`.

### Candidato 0.5.0 y smoke real R19

En la fuente `688a49cb5816faa76315d60693c972bca5e02d87`,
`uv lock --offline --check` pasó con 59 paquetes. La sincronización
offline con Python 3.13.15 pasó y los metadatos de la instalación
editable confirmaron `here==0.5.0` y el checkout exacto.

**Nivel 3, proveedor real.** El 2026-11-30 (UTC), el smoke opt-in R19
sobre esa fuente pasó preparación, ejecución y cierre con salida 0.
Verificó la salida estructurada de Responses y la evidencia literal con
`gpt-6-luna`, usando solo texto sintético. El proveedor informó 542
tokens de entrada, 60 de salida y 602 en total. Recibo
`m4-product-r19-688a49c.json` en el directorio indicado arriba, SHA-256
`DDB0673F844761D7184E911BFBDA80F0D42E306BC50FAFDD47E4F4A6693CE2D5`.

La suite completa local de nivel 1 corresponde a `e15b144` y el foco de
tipado de nivel 2 a `0709cbe`. CI Windows, el paquete del head exacto y el
merge siguen pendientes.

## Cierre de M4 · 0.5.0 · 2026-11-30

M4 cerró con el PR #34 a las 15:00:40 de Montevideo, merge
`ad110ccf8424bce9fceca25b518ab3388c738999`. El head revisado
`d852d967c1ea18a9f901751b55329181a2691b29` es su segundo padre y
comparte el árbol integrado. Los checkpoints anteriores conservan
el estado al momento de cada corrida.
[PR #34](https://github.com/srodriguez-lefebre/here/pull/34)

| Criterios | Evidencia auditada |
| --- | --- |
| 1–2 | Nivel 2. `t3-final-focus-81846b4` cubrió la consulta local y la resolución de citas. `t3-three-meeting-provider-acceptance-retry` citó dos de tres reuniones con un POST simulado y resolvió los tiempos cero y ausente. El foco Qt de B cubrió la navegación al detalle. |
| 3–5 | Nivel 2. `t3-final-focus-81846b4` cubrió abstención local y con proveedor simulado, alcance explícito y límites/cobertura en 50 reuniones y 2.000 coincidencias. `m4-product-focus-e15b144` cubrió presentación pública. |
| 6–9 | Nivel 2. `t3-final-focus-81846b4` cubrió rechazos, una reparación, aislamiento de las instrucciones, extracción conservadora y campos opcionales sustentados por la cláusula de acción. `m4-product-focus-e15b144` cubrió la presentación del fallo y la opción local. |
| 10–11 | Nivel 2. `t4-final-focus-6e102aa` cubrió persistencia y purga, rollback y replay. `t5-transverse-green-e15b144` y `m4-product-focus-e15b144` cubrieron invalidación durante la consulta y descarte en Qt, incluso por fuentes sin cita visible. |
| 12–14 | Nivel 2. Los focos finales de A y T4 y `t5-transverse-green-e15b144` cubrieron cancelación, historial tras cambio de revisión e identidad y cobertura de caché. |
| 15–17 | Nivel 2. `m4-product-focus-e15b144` cubrió canarios, alcance, progreso, cancelación y navegación de citas en Qt, así como los modos, JSON y códigos de salida de CLI. `m4-product-typing-focus-0709cbe` repitió el foco afectado de CLI, persistencia y Qt. |
| 18 | Nivel 1 local en `e15b144`, nivel 2 en CI y paquete Windows del head `d852d96`, y nivel 3 R19 en `688a49c`. |

La suite local de B pasó 1.886 casos y omitió 122. CI Windows pasó
1.902 casos, omitió 106 y registró dos avisos en 823,38 s. `uv build`
produjo wheel y sdist 0.5.0. El paquete Windows publicado como
`here-0.5.0-windows-x64` tiene ID `15405767152` y digest de subida
`sha256:51cc3576ad6b1ec0490e6dfc4ef5b2d864bd33bb1207b57df210a54d59637459`.
El digest identifica el archivo subido. La aceptación en una máquina
Windows limpia queda pendiente para M5 C.
[CI 46476864478](https://github.com/srodriguez-lefebre/here/actions/runs/46476864478) ·
[Paquete 46476864901](https://github.com/srodriguez-lefebre/here/actions/runs/46476864901/artifacts/15405767152)

El nivel 3 se limita al smoke real R19 de Responses con evidencia literal
verificada y texto sintético en `688a49cb5816faa76315d60693c972bca5e02d87`.
La prueba de dos horas permanece **omitida por ruling 5**.

## Checkpoint de M5 A T1 · Arranque y preferencias · 2026-11-30

**Nivel 2, foco local sintético.** En Windows con Python 3.13.15,
Qt offscreen y raíces temporales, se ejecutaron `test_config_paths.py`
y `test_config_preferences.py`. La fuente exacta fue
`64748b49e538cc7b9f3c6eb73078a75d9d6992fb`, árbol
`76b48dd9ec87939462da831b7e2fee4ce6c5418e`. El foco cubrió la selección
de raíz desde preferencias fijas (R86), el arranque sin clave, la
precedencia de configuración y la continuidad de dotenv desde la
biblioteca anterior y desde el fallback de desarrollo (R87). Cada
prueba que necesitó dotenv creó su propio archivo sintético.

| Corrida | Resultado |
| --- | --- |
| `t1-bootstrap-causal-red-4a10a76` | Siete fallos de preparación al crear directorios y cuatro controles aprobados. |
| `t1-bootstrap-causal-red-c487341` | Con la preparación corregida, siete fallos causales y cuatro controles aprobados. Los fallos cubren selección de raíz guardada, bloqueo ante preferencias inválidas, conservación de la fuente dotenv, precedencia del modelo y actualización de preferencias al iniciar una operación. |
| `t1-bootstrap-green-64748b4` | 32 pases y un fallo del arnés al detectar una instancia duplicada por el aislamiento de QSettings. |
| `t1-bootstrap-green-isolated-64748b4` | Con QSettings aislado en el lanzador y el mismo árbol de código, 33 pases, cero fallos, errores u omisiones, salida 0, 5,22 s de pytest y 7,41 s de reloj. |

Cada corrida conserva `receipt.json`, `pytest.xml` y `pytest.log` bajo
`C:/Users/savar/.codex/evidence/here/m5-settings-20261130-01/`.

**Revisión de fuente pendiente de resolución.** La revisión de
`64748b4` pidió aislar el anclaje de preferencias en
`src/distribution.py::_isolated_environment` (P1, a cargo de Root)
y emitir un diagnóstico claro sobre el manifiesto aun cuando haya
una raíz habilitada por override (P2). La integración queda pendiente
de esos cambios. La suite completa, CI, paquete y certificación en
hardware quedan fuera de este foco.

### Ronda de revisión de arranque y preferencias

**Nivel 2, foco local sintético.** El RED
`t1-bootstrap-review-red-c57fa53`, commit
`c57fa533f0cb0737987561be68b13468ff79754d`, registró dos fallos
causales y un control aprobado, salida 1. Los casos cubren el
aislamiento del anclaje de preferencias en distribución y el
diagnóstico de un manifiesto ilegible aun con una raíz autorizada
por override.

El GREEN `t1-bootstrap-review-green-1f5ab27` registró 35 pases,
cero fallos, errores u omisiones, salida 0 y 4,62 s de pytest.
`m5_bootstrap_reviewer_sol` aprobó en revisión estática independiente
ambas correcciones en el commit exacto
`1f5ab2715fce459ae36f8c216557d02ba0934c53`, árbol
`097ba687ef47c91e93468e3654d4547dca010a8d`. Queda pendiente presentar
el error tipado en Qt y CLI. La suite completa, CI y paquete se
verifican por separado.

### RED de traslado

El foco sintético `t1-relocation-red-2e92108`, commit
`2e92108c4e1a232871913d3add2dc9869b07310e`, árbol
`ce46ac179c1132cb0358a24dd97cc521e91cd7c4`, terminó con salida 1,
12 fallos causales por implementación ausente, un control aprobado y
una omisión por privilegios de enlaces simbólicos. El GREEN queda
pendiente.

Cada corrida conserva `receipt.json`, `pytest.xml` y `pytest.log` bajo
`C:/Users/savar/.codex/evidence/here/m5-settings-20261130-01/`.

### Núcleo de traslado y exclusión de operaciones por raíz

**Nivel 2, focos locales sintéticos.** La activación de la biblioteca
verificó el reemplazo de las preferencias fijas (R86), la conservación de
la fuente dotenv (R87) y el rechazo ante cambios concurrentes de raíz o
fuente. El foco integrado cubrió también la conservación del origen, el
rechazo de destinos inseguros y el fallo o cancelación antes de activar.

| Corrida | Resultado |
| --- | --- |
| `t1-activation-red-d18020f` | Tres fallos causales y un control aprobado. |
| `t1-activation-green-89c919a` | 11 pases. |
| `t1-relocation-review-red-and-baseline-89c919a` | Tres fallos causales, 14 pases y una omisión por privilegios de enlaces simbólicos. |
| `t1-relocation-integrated-green-a81ffb0` | 31 pases y una omisión. La revisión estática pidió corregir el fallo de cierre posterior a la activación y preservar los datos opacos del origen. |
| `t1-relocation-unwind-red-c39b1c4` | Dos fallos causales y un control aprobado. |
| `t1-relocation-unwind-green-8aa8329` | Siete pases en 9,50 s de pytest. Verificó que el destino sigue activo ante un fallo al liberar el bloqueo de preferencias después del corte y que el traslado conserva la identidad de reintento y los bytes nativos opacos. |
| `t1-root-admission-red-046e398` | Cuatro fallos por ausencia de la API de exclusión. Los controles cubren operaciones compartidas y exclusión del origen y del destino, incluso entre procesos. |

`m5_relocation_reviewer_sol` aprobó el núcleo verificado en el commit
exacto `8aa8329d8f2b9a4b2582927121c6caf0df18f128`, árbol
`d0968d32c7b30692c10a0f0f21db6ce13fa859f8`. La ejecución del GREEN de
exclusión y su revisión quedan pendientes. También quedan pendientes la
integración en los puntos de entrada de producción, el borrado R88 y la
evidencia del criterio 13 y de portabilidad M5 B.

Los archivos `receipt.json`, `pytest.xml` y `pytest.log` de cada
corrida están bajo
`C:/Users/savar/.codex/evidence/here/m5-settings-20261130-01/`.

En el foco sintético de exclusión por raíz, el RED
`t1-root-admission-review-red-f2be659` registró un fallo causal por borrar
un archivo ajeno con nombre similar al de un marcador de trabajo y cinco
controles aprobados, salida 1. El GREEN `t1-root-admission-review-green-9a21dd8`
registró seis pases en 8,16 s de pytest, salida 0.
`m5_root_admission_reviewer_sol` aprobó la primitiva en revisión estática
independiente del commit exacto `9a21dd8c702a79073fb9aa7fffdcd21adfeaf310`,
árbol `70ce87af0eb5312948ce1934cf2de700d8a590a9`. Ambos focos son de nivel 2
y conservan `receipt.json`, `pytest.xml` y `pytest.log` en el directorio
de recibos de M5 A. Quedan pendientes la integración en los puntos de
entrada de CLI, Qt y portabilidad (M5 B) y el control que rechaza
operaciones con una generación anterior.

### Foco del grupo y primer arranque en Qt

**Nivel 2, focos locales sintéticos.** `t1-settings-baseline-7f39c7e`
pasó 137 pruebas en 62,82 s de pytest, con una omisión por falta de
privilegios para crear enlaces simbólicos de directorio y salida 0.
Corresponde al commit `7f39c7ebd75386414e372df0cb29d063a1509acd`,
árbol `40421a51c085f4a1dd6a3da9b5d63ee0b04ac12d`. El alcance
figura en `test-files.txt`. La suite completa, la integración
del primer arranque en Qt y R88 quedan fuera de esa corrida.

| Corrida | Resultado |
| --- | --- |
| `t1-qt-first-run-wiring-red-fbff35a` | Cinco fallos causales de integración y cuatro controles de widgets aprobados. |
| `t1-qt-first-save-review-red-4a6e972` | Un fallo por conservar el color de acento anterior y nueve pases. |
| `t1-qt-dismissal-red-e6c9762` | Intento histórico con un fallo, 11 pases y dos errores de desmontaje del arnés. |
| `t1-qt-dismissal-causal-red-4fb7818` | Con el arnés corregido, dos fallos causales al cerrar el diálogo o pulsar Escape y 11 pases. |
| `t1-qt-first-run-wiring-green-faaaeae` | 15 pases en 5,53 s de pytest, salida 0. Cerrar el diálogo o pulsar Escape guarda preferencias. El cierre de la aplicación y un fallo de escritura conservan la ausencia del archivo en los casos probados. |
| `t1-r88-relocated-deletion-red-631bb28` | Tras un traslado real de una biblioteca sintética, dos fallos esperados por la ausencia de la integración de borrado en ambas raíces. El GREEN de R88 queda pendiente. |

`m5_qt_wiring_reviewer_sol` aprobó la integración de primer arranque
en el commit exacto `faaaeae5099b7a8cbb3cde0060bc2b0a383f180c`,
árbol `2be22d7dc6b808b7b0cf9f8b45b8e7be46e60dad`. El foco de grupo
conserva `exit.txt`, `tree.txt`, `test-files.txt`, `pytest.xml`
y `pytest.log`. Las demás corridas conservan `receipt.json`,
`pytest.xml` y `pytest.log` bajo el mismo directorio de recibos de M5 A.

### Admisión en consola y diagnóstico desde Ajustes

**Nivel 2, focos locales sintéticos.** En consola, el RED
`t1-console-admission-review-red-1166403` registró dos fallos causales
y 15 controles aprobados. Con preferencias ilegibles, las entradas
normales de CLI y grabación debían rechazar la operación con un
diagnóstico seguro. El GREEN `t1-console-admission-review-green-6187605`
pasó 17 pruebas en 4,55 s, salida 0. `m5_root_admission_reviewer_sol`
aprobó el commit `6187605c94c109b023749ed56861c6bb93a86709`, árbol
`e831b4d6c17757e05fa21c7aa4d3d830e7879845`.

En Qt, el RED inicial `t1-qt-settings-red-60080d0` registró un fallo
por falta de una acción accesible de Ajustes. El RED de revisión
`t1-qt-settings-review-red-7e15121` registró dos fallos causales y un
control aprobado. Los casos exigían rechazar la vista previa y la
escritura del ZIP de diagnóstico cuando había cambiado la biblioteca
activa. El GREEN `t1-qt-settings-review-green-863209d` pasó ocho
pruebas en 7,63 s, salida 0. `m5_qt_settings_reviewer_sol` aprobó el
commit `863209d2640a3395abdea86aebdb92e42a7c71ac`, árbol
`65dc4d40aa8cae2b3282d4fff1e7780ca098fb37`.

Cada corrida conserva `receipt.json`, `pytest.xml` y `pytest.log`
en el directorio de recibos de M5 A.

### Borrado confirmado después de un traslado (R88)

**Nivel 2, foco local sintético de un solo traslado.** El RED inicial
`t1-r88-relocated-deletion-red-631bb28` registró dos fallos al probar el
borrado de ambas copias verificadas y el reintento de la limpieza pendiente
después de reiniciar. `t1-r88-review-red-88834e1` registró tres fallos
causales y dos pases. Cubrió el rechazo ante preferencias ilegibles,
la negativa de la barrera activa y la prueba de pertenencia más allá
de un marcador mínimo. El RED `t1-r88-acceptance-boundary-red-ef2b873`
registró dos fallos causales y cinco pases. Cubrió el retiro de la
intención persistida cuando el reintento se rechaza y nunca hubo una
barrera activa, y el bloqueo del borrado si cambia la raíz durante
la confirmación de liberación.

`t1-r88-acceptance-boundary-green-51d44ca` registró siete pases en
32,65 s de pytest, salida 0. `m5_r88_core_review_sol` aprobó el núcleo
en el commit exacto `51d44ca9c0b93e4e9b8d8b6a2843ae16996ea9cc`, árbol
`0761b60071a9e528c53795b8ed7fb3d989018f73`.

### Borrado después de varios traslados (R91)

El RED `t1-r91-multihop-red-b7dea3c` registró dos fallos causales.
La copia más antigua seguía visible tras el borrado confirmado y
su indisponibilidad debía mantener la limpieza pendiente hasta un
reintento verificable. `t1-r91-multihop-green-28e7e7b` registró
46 pases en 48,79 s. La revisión independiente halló un P1 en ese
candidato. La selección persistida podía reactivar la raíz anterior.
La aprobación de R91 queda pendiente.

Cada corrida conserva `receipt.json`, `pytest.xml` y `pytest.log`
en el directorio de recibos de M5 A.

### Revisión de selección de raíz anterior (R91)

**Nivel 2, focos locales sintéticos.** El RED
`t1-r91-selection-review-red-6ec837d` registró cuatro fallos causales.
Cubrió el rechazo al reactivar por selección implícita un origen con
limpieza pendiente, tanto en la lectura como en la escritura de
preferencias, y la continuidad de una raíz explícita independiente.

`t1-r91-selection-review-green-0721ed0` registró 49 pases y un fallo,
salida 1. La aserción anterior esperaba que una edición implícita
inválida durante la confirmación de liberación cambiara la raíz
seleccionada. El contrato R91 exige rechazar esa edición.
`m5_r88_core_review_sol` aprobó la fuente de producción exacta
`0721ed0d8b7e0c15cfc010d8dbfc5ecd317782f0`, árbol
`b2b2ef83115543f6e61345e48b2381dbacc0f66b`. El foco
`t1-r91-selection-contract-aligned-db2554e`, con esa misma fuente y
la aserción alineada, pasó los cinco casos en 35,09 s de pytest,
salida 0. Corresponde al commit
`db2554e114ccfd6cded3987f766c83da85b9dc74`, árbol
`21e326c3a76a5ac45a963c38568687f08225d0d2`.

### Admisión de operaciones en Qt

`t1-qt-admission-red-51d3af1` registró tres fallos causales en la
admisión antes de abrir el catálogo, la protección hasta que termina
la recuperación y el rechazo de consultas desde una ventana de la
biblioteca anterior tras activar el destino.
`t1-qt-admission-green-c0cf633` registró 51 pases y dos advertencias
preexistentes de JUnit en 6,32 s de pytest, salida 0. La revisión
independiente mantiene pendiente un P1 de reproducción nativa desde
una ventana obsoleta. El RED específico `09994c0` sigue pendiente
de ejecución.

Cada corrida medida conserva `receipt.json`, `pytest.xml` y
`pytest.log` en el directorio de recibos de M5 A.

### Acciones de biblioteca, reproducción y edición de preferencias en Qt

**Nivel 2, focos locales sintéticos.** Las corridas conservan
`receipt.json`, `pytest.xml` y `pytest.log` en el directorio de
recibos de M5 A.

| Corrida | Resultado |
| --- | --- |
| `t1-qt-library-actions-red-96e244a` | Dos fallos en 10,71 s al probar el traslado y el borrado confirmado. |
| `t1-qt-library-actions-candidate-fd29e9f` | Dos pases y tres fallos en 26,20 s. Dos fallos se debieron a una colisión entre solicitudes de diagnóstico. El tercero usó un fixture que exigía borrar material nativo heredado en el origen fuera del alcance de R91. |
| `t1-qt-library-actions-review-red-9ed31d8` | Dos fallos causales en 11,05 s. Cubrieron el retiro de la ventana anterior aunque se cierre Ajustes después de confirmar el traslado y la identificación de reuniones con el mismo título al confirmar el borrado. |
| `t1-qt-library-actions-review-green-838d576` | Seis pases en 17,70 s. `m5_qt_settings_reviewer_sol` aprobó el commit `838d57677d7baf63b3173218be456f2a4214c08e`. |
| `t1-qt-playback-admission-red-09994c0` | Dos fallos causales en 5,34 s. Cubrieron el bloqueo del traslado mientras hay un WAV cargado y el rechazo de un WAV de la raíz anterior tras el cambio de biblioteca. |
| `t1-qt-playback-admission-green-f57c5bb` | 74 pases en 25,28 s. `m5_root_admission_reviewer_sol` aprobó estáticamente el commit `f57c5bbc8f802c3e77708efbe9b1283588de440f`. |
| `t1-qt-preferences-editor-red-cc9832d` | Un fallo por ausencia del editor en 3,77 s. |
| `t1-qt-editor-disjoint-review-red-f394858` | Un fallo causal en 4,30 s. Un editor abierto podía sobrescribir cambios ajenos hechos en otro editor. La fuente corregida se revisó en `1c37a87`. |
| `t1-qt-settings-r91-integrated-e01b2eb` | 23 pases y un fallo en 34,45 s por una columna incorrecta en el fixture de R91. |

El foco final `t1-qt-settings-candidate-bf7ddf7` pasó 26 pruebas en
29,37 s de pytest, salida 0, sobre
`bf7ddf7cec1b21e268c004380fd15074f77e67c1`, árbol
`3952605fd6a30494d9e975befca342c87ae8d23d`. Incluyó el alcance corregido
de R91 para el material heredado, la desvinculación diferida de Qt tras
el traslado y la conservación de cambios en campos distintos al guardar
desde dos editores. La verificación en disco tiene evidencia separada.

### Precheck de arranque con preferencias ilegibles

**Nivel 2, foco local sintético.** Los recibos
`m5-settings-20261130-01/t1-startup-precheck-red-b957fdc` y
`m5-settings-20261130-01/t1-startup-precheck-green-cf25ebb` conservan el
resultado del precheck. El RED en
`b957fdc3286fec8b581a000306a9814dc4b2f71e` dio tres fallos causales y
un control aprobado en 4,19 s. El GREEN en
`cf25ebbec05c97987237a950e96a976274e3c42c` pasó 35/35 en 6,38 s.
`m4_product_contract_review_sol` dio GO estático sobre ese commit exacto.

El parser de preferencias y el sink usan los mismos niveles de log
válidos. Un valor desconocido deja los bytes del archivo intactos.
Con un override válido, CLI y `record` continúan con valores seguros
y emiten el diagnóstico en stderr, conservando la salida del comando
y su código de salida. El canario integral de privacidad queda
pendiente.

### Foco integrado de T1 y revisión pendiente

**Nivel 2, foco local sintético.** `t1-settings-integrated-gate-414a533`
registró 239 pases en 178,59 s de pytest, salida 0, dos advertencias
preexistentes de pytest por el formato xUnit2 y una omisión por falta de
privilegios para crear enlaces simbólicos de directorio en Windows.
La corrida abarcó los 27 archivos identificados en `receipt.json`, en
el commit `414a5332a89a38e83231221cd05bc7057defbcba`, árbol
`527f5959a105a71722b56e18cc3c814109e6afdd`. La revisión independiente
detectó un P2 de duración. El cálculo de la huella del WAV mantenía
tomado el bloqueo R50. El hallazgo deja pendiente el cierre de T1.

| Corrida | Resultado |
| --- | --- |
| `t1-qt-exit-detach-red-a5a9e84` | Un fallo en 4,57 s. La salida debía esperar tanto la desvinculación fallida del reproductor como el trabajo en segundo plano. |
| `t1-qt-exit-detach-green-ec5bc39` | 50 pases en 16,25 s, antes de detectar la carrera de detención. |
| `t1-qt-exit-stop-race-red-dac5f8a` | Un fallo causal en 5,30 s cuando la captura fallaba entre la lectura de su estado y la solicitud de detenerla. Fuente corregida revisada en `4801d32`. |
| `t1-unregistered-recovery-red-29245ae` | Un fallo causal en 7,65 s. Una sesión nativa recuperable sin registrar debía impedir la activación. |
| `t1-recovery-open-failure-red-a0faa6e` | Un fallo causal y un control aprobado en 7,26 s. El fallo al abrir audio de recuperación temporal debía impedir la activación. Fuente de recuperación revisada en `6716f09`. |
| `t1-library-usage-review-red-32729b3` | Tres fallos y dos pases en 5,78 s. Cubrió la creación involuntaria del catálogo, la conservación del modo de journal y el cómputo del WAV verificado con borrado pendiente. |
| `t1-library-usage-qt-candidate-8f7f603` | Seis fallos en 16,27 s por faltar el import de SQLite. Cinco fueron `NameError` y uno fue un timeout de Qt. |
| `t1-disk-race-red-import-aligned-7b4b6b1` | Un fallo causal y cinco pases en 7,58 s. La medición podía combinar tamaños de antes y después de un checkpoint de WAL. |
| `t1-library-usage-qt-green-707316a` | Siete pases en 7,06 s y revisión de la fuente. |

Los archivos `receipt.json`, `pytest.xml` y `pytest.log` se conservan
en el directorio de recibos de M5 A.

### Medición de uso sin abrir WAV y nuevo foco integrado de T1

**Nivel 2, focos locales sintéticos.** El RED
`t1-library-usage-no-audio-read-red-ca1aec3` registró un fallo causal
en 4,46 s de pytest, salida 1. La medición abrió un WAV registrado
mientras se mantenía el bloqueo R50. Pasó el control que excluye un
WAV sin registro válido aunque exista una fila en el catálogo.

`t1-library-usage-no-audio-read-green-5765da9` pasó 21 pruebas en
39,43 s de pytest, salida 0. El foco comprobó el cómputo del WAV
registrado sin abrirlo y la exclusión del WAV sin registro válido.
`m5_r88_core_review_sol` y la revisión transversal del orquestador
aprobaron la corrección en el commit exacto
`5765da93efbc5f8d2bee3d5bf78ba66a9868d1b1`, árbol
`393c235f5c4a53f108a2057d730df42d68812d8b`.

El nuevo foco `t1-settings-integrated-gate-88255ce` pasó 241 de
242 casos en 174,51 s de pytest, salida 0, con una omisión por falta
de privilegios para crear enlaces simbólicos de directorio en Windows
y dos advertencias preexistentes de pytest por el formato xUnit2.
Se ejecutó sobre `88255ce4ce2fb5e9e78b9808ca96b65d18839189`, árbol
`1512eacd7fc5058bd7e3e27988d6076d380a167d`. El alcance conserva los
27 archivos de la corrida anterior e incorpora los dos controles de
medición de uso. Cada corrida conserva `receipt.json`, `pytest.xml`
y `pytest.log` en el directorio de recibos de M5 A.

### Helper de registro de inicio de sesión en Windows

**Nivel 2, foco local con `winreg` simulado.** El RED
`m5-settings-20261130-01/t2-windows-startup-red-b3b21c0` registró dos
fallos causales por ausencia del módulo en `b3b21c0`, en 0,65 s.
El GREEN `m5-settings-20261130-01/t2-windows-startup-green-a4614fc`
pasó 2/2 en 0,71 s en
`a4614fc79fe0b995c95ff4c86752596b1d8d74f0`.
`m4_product_contract_review_sol` dio GO estático sobre ese commit.

El foco comprobó alta y baja idempotentes, la ruta del ejecutable
entre comillas seguida de `--minimized`, la conservación de entradas
ajenas y el rechazo de alta en desarrollo sin escrituras. El criterio 9
sigue pendiente de integrar el helper con Ajustes y el arranque de la
aplicación, y de verificar el paquete Windows.


### T2 · Bandeja, instancia, captura e inicio de sesión

**Nivel 2, focos locales sintéticos de ramas aisladas.** Los tiempos de
la tabla provienen de JUnit. Cada ID identifica un directorio bajo
`C:/Users/savar/.codex/evidence/here/m5-settings-20261130-01/` con
`receipt.json`, `pytest.xml` y `pytest.log`. El recibo fija el worktree,
los nodos, la versión de Python, el árbol y el código de salida. Las
corridas usaron CPython 3.13.15 en Windows, Qt offscreen, raíces
temporales y dotenv ausente para el proceso base o sintético por caso.
El SHA-256 del lanzador de estos focos fue
`988f0ee297f13e1fa3cd9ff3a0044d7f67fa44db551a7301bb35af6c41f045c8`.

| Corrida | Commit exacto / árbol | Resultado y alcance |
| --- | --- | --- |
| `t2-single-instance-red-194bec8` | `194bec83eba9b3e29b3127d0e96c24ef93ad9e36` / `8c1159821d3dba3559972bf6f5bbd68d20001e2f` | 2 fallos causales y 3 controles pasan, 40,196 s. Dos lanzamientos simultáneos componían sendos escritorios y la instancia secundaria iniciaba el bootstrap pese a que la primaria seguía viva. |
| `t2-single-instance-green-f70768d` | `f70768d4949d728ffddaa21977ddf3574b25e942` / `854547c08e5db08e2aaa8c96ffeba8d71da1b2af` | 13 pases provisionales, 48,382 s. Instancia, entrypoint, logging y diagnóstico de arranque. |
| `t2-single-slow-red-542c89e` | `542c89e8dff3369b0d318373f1b17bd5c35e3998` / `039b8a1482d52f50f07c07968ecd644abc9371c9` | 1 fallo causal, 19,421 s. Con la composición primaria detenida en una barrera de prueba, el bucle Qt de la GUI aún no corría. El lanzamiento secundario agotó el plazo IPC de 8 s y salió con código 1. |
| `t2-tray-red-6f0b4ac` | `6f0b4ace1ed429d56c632c5958664111a018e606` / `1ac6bcb22bd138a2116fe0273a94f0d798ebeed6` | 6 fallos causales y 4 controles pasan, 5,759 s. Faltaban icono, preferencia y residencia al cerrar en reposo o terminar trabajo oculto. El caso residente de `--minimized` seguía mostrando la ventana. |
| `t2-tray-error-red-5a50b6f` | `5a50b6f586b890a30cd7e01bd1834b41a65013b2` / `55cf106141e95bf61c84052a958b8cc79b84ea69` | 1 fallo causal, 4,970 s. Nueva grabación invocada desde la bandeja dejaba oculto el error de admisión de raíz. |
| `t2-capture-red-14d259c` | `14d259cfecffbeffdfc3a04b5341ea33f9885dae` / `94025ca0b6e287ef53e360aafeb8ea11f8e62e11` | 6 fallos causales, 5,357 s. GUI, CLI y `record` alcanzaban la apertura simulada de dispositivos con otro proceso titular. El flujo no señalaba la exclusión esperada ni generaba la reserva canónica para verificar su vigencia durante la limpieza nativa. |
| `t2-capture-green-1b07038` | `1b070388e71d5685674b17d63135226db372e5c1` / `e2cf08ee4bfc62085f1abdf52156803a0341d378` | 50 pases provisionales, 22,715 s. Bloqueo de captura, controlador y admisión de raíz de aplicación y runtime. |
| `t2-startup-callsite-red-beffa9a` | `beffa9af2a3b22a423f4dc4f9f8823f0efbb67b7` / `705032a838f921f7597039ebf29261b4196f4b06` | 2 fallos de fixture, 4,173 s. El editor Qt ya había sido destruido cuando el test buscó el control. |
| `t2-startup-callsite-red-aed3859` | `aed3859cef15e953906f8be443f2eed2d137007f` / `65041672c2e5aee09abe4ee411efabed505193df` | 2 fallos causales tras corregir el fixture, 5,444 s. Ajustes carecía del control de inicio opcional tanto en modo congelado simulado como en desarrollo. |

La revisión estática de instancia aprobó
`83a4f169ecc764819fca651cd8178f3887b1d032`. El listener acepta y
confirma la intención desde un QThread independiente y encola la
restauración en el hilo GUI. La revisión estática de bandeja aprobó
`6e2e81ab9e9d3cb619b439ac1c67493bac118794` para mostrar el rechazo
de admisión tras un corte. Los hallazgos sobre captura e inicio de sesión
aún esperan su reproducción focal. En captura, un fallo al iniciar el
hilo dueño o consumidor puede dejar un helper vivo o sin señal, y la
contención en CLI requiere un diagnóstico controlado. En Ajustes, la
visibilidad del control usaba el booleano guardado en vez del estado
efectivo y la compensación de un fallo de JSON podía reescribir el
comando anterior.

Las corridas de la tabla registraron cero errores de colección y cero
omisiones. Los pases provisionales corresponden a los candidatos aislados
indicados. Quedan pendientes el foco y la suite del head integrado,
su revisión independiente y los gates de CI y paquete Windows. El
canario integral con exportación portable corresponde a la integración A+B.


### T2 · Seguimiento de revisión y focos integrados

**Nivel 2, focos locales sintéticos.** Recibos en el mismo directorio de
M5 A. Los tiempos de esta tabla son los del resumen de pytest en cada
`pytest.log`. Los JUnit registraron cero errores de colección.

| Corrida | Commit exacto / árbol | Resultado y alcance |
| --- | --- | --- |
| `t2-startup-drift-red-ac30651` | `ac3065167bbaf3f6026f7166fca831fcd272105e` / `bc5e07331ed5f8b3173a8d41fe63d7a47b1c2ade` | 2 fallos causales y 2 controles pasan, 4,52 s. Con el booleano desactualizado no se podía desactivar el valor Run activo. Un error al guardar JSON cambiaba la ruta original del valor Run simulado. |
| `t2-capture-helper-red-fc3f924` | `fc3f924308b7ca3fa7eb54dd27d8f9c349772573` / `f3fcd377d73d9eb118be471842790eacf88120dd` | 4 fallos causales y 1 control pasa, 8,72 s. El fallo de `Thread.start` del dueño o consumidor dejaba vivo al helper. CLI y `record` emitían un error genérico en vez del diagnóstico de contención. Pasó el control GUI. |
| `t2-helper-ipc-red-84def77` | `84def77d08548136e0648dd54e6b54712f37f5e1` / `5b2fea657e11b62067847e340efa5e41b878a1a2` | 2 fallos causales, 2,48 s. Ambos fallos de inicio de hilos IPC dejaban vivo al hijo simulado hasta la limpieza controlada del fixture. |
| `t2-instance-exit-red-b2fa8c4` | `b2fa8c486628eb44d1720fec908aecdd0e4bc934` / `19cd4da39b6d9f5b0bb8924131015fecd77269e9` | 1 fallo causal, 7,44 s. La instancia que drenaba por Salir confirmaba una restauración que no iba a ejecutar. |
| `t2-tray-instance-integrated-83cedc9` | `83cedc904abf4cb98a59b5a69bc2f5bb05ad1c78` / `80b22d36d6ac2279a13cb74721396f41b9a9fec5` | 59 pases, 49,14 s. Bandeja, instancia, ciclo de vida, controles de escritorio, entrypoint, primera ejecución y logging. Incluyó composición lenta y diagnóstico visible ante el rechazo de admisión. |
| `t2-capture-startup-integrated-e8c7c86` | `e8c7c86069cf6a82b592e0d02c93aca419b7e142` / `986375fcbd8be21b4ca1adcab5fa29f04068f7ae` | 85 pases y 3 omisiones opt-in, 115,42 s. Captura y controlador, helper con hijo simulado, fallos de IPC y de hilos dueño/consumidor, contención y consultas, Ajustes con registro simulado y controles de distribución. Se omitieron dos smokes de wheel y uno de onedir. |
| `t2-instance-exit-ipc-green-61571b9` | `61571b97cdd2d30fbc987f894b9ed120eb8201d4` / `4cd5f17815eb4215896cf0efe1685a4dbb0f15a9` | 4 pases, 4,95 s. El nuevo lanzamiento toma la instancia tras el drenaje sin recibir una confirmación falsa. El cuerpo de captura espera la salida efectiva del hijo y lo recoge cuando falla el inicio IPC. |

Las revisiones independientes aprobaron las fuentes de captura
(`m5_t2_capture_review` en `0ba7c2014467ba63137e0bd8c991bed639b7fa0c`),
inicio (`m5_t2_startup_review_sol` en `348546576a08f09f5e861d369ae021875854920a`)
e instancia (`m5_t2_single_review` en `fac93cfed780efdd18bdc4bff8c40e2ef21a8824`).
La revisión del ensamblado dio GO estático en
`7262be1a299f145c1e2660eeff47e17e8642751c` (`m5_t2_single_review`).
El control de tipos de ese head detectó dos avisos en archivos del grupo y
dos de distribución. La medición final de tipos, el foco y la suite exactos
quedan pendientes. Los controles con distribución simulada se acreditan en
su propio alcance. El paquete Windows hospedado conserva su gate separado.

### T2 · Foco del candidato integrado c3417bc

**Nivel 2, foco local sintético.** `t2-integrated-focus-c3417bc`
pasó 121 casos en 70,53 s de pytest, con tres omisiones opt-in
(dos smokes de wheel, CLI y GUI, y uno de onedir) y salida 0.
La corrida usó el commit `c3417bcae52bdd3c5b614c48a2de9ec04750f7ca`,
árbol `ec785338eea88007ef97be224779e64fed6b115c`, con el mismo
lanzador, CPython 3.13.15 y Qt offscreen. El recibo lista los once módulos
del foco, con controles de bandeja, instancia, inicio de sesión, captura
y helper, ciclo de vida, rutas, admisión y distribución.

`m5_t2_single_review` dio GO estático en ese commit. Ruff pasó lint y
formato en los 18 archivos del foco de calidad, con una advertencia
preexistente sobre la ubicación de `ruff.select`. Frente al resultado
`t1-static-quality-88255ce`, `t2-mypy-c3417bc` redujo los errores
preexistentes de 84 a 82, sin errores ni notas nuevos. Mypy salió con
código 1 por los errores restantes de la base. Las comparaciones
anteriores conservan sus propios resultados y commits.

La suite completa espera los ajustes transversales y su candidato
exacto. El gate hospedado de CI y paquete, y el canario de borrado
integral con portabilidad de B, requieren sus propios recibos.

### T1 · Diagnóstico seguro en CLI

**Nivel 2, focos locales sintéticos con el sink R90 real.** El RED
`t1-cli-diagnostic-red-c72819a` tuvo cinco fallos causales y cinco
controles pasaron en 5,12 s de pytest. La enumeración de dispositivos
y las pruebas de micrófono y audio del sistema no emitían un diagnóstico
en stderr. `record` y `trans` emitían un error genérico ante la falta
de credencial. El commit fue `c72819a91cbecb574a7df9d94396970cca05e9b2`,
árbol `1d1429741ffda28fbca8091921f502865cfd3dcb`.

El GREEN `t1-cli-diagnostic-green-2328acc` pasó 23 casos en 7,58 s,
salida 0, en `2328acceed1547a270563efbc45a14af687082fe`, árbol
`209853ccbc5e9b4feb54c81cd2413ee5ff138499`, con revisión independiente
aprobada. El foco ejercitó el mensaje stderr seguro por operación, la
falta de credencial simulada, la salida intencional de CLI y el drenaje
del worker. Los recibos fijan la fuente exacta, CPython 3.13.15, Qt
offscreen y dispositivos simulados. El cambio se incorporó al candidato
`c9f7bc0`.

### T1 · Fuente dotenv en arranque instalado (R94 y R96)

**Nivel 2, focos locales sintéticos.** Los recibos del directorio de M5 A
fijan la fuente, los nodos, el entorno Qt offscreen y los resultados.
Los tiempos corresponden al resumen de pytest.

| Corrida | Commit exacto / árbol | Resultado y alcance |
| --- | --- | --- |
| `m5-a-r94-red-first` | `5e41e2f98a409a57106f3b3150b5d761dd4d78b3` / `480c7870655296f1bc6f2c8c8afc790be11a6724` | 8 fallos causales y 3 controles pasan, 9,13 s. Tras una o dos mudanzas, el modo instalado simulado heredaba el dotenv implícito del checkout. |
| `m5-a-r94-red-history` | `b5f7693f52ddb5c6f5160aeca42593e54cb02269` / `78dc137998f21e9a2b1c3e45b8ef603d1e594c59` | 1 fallo causal y 1 control pasa, 7,13 s. Un ajuste histórico que guardaba solo la ruta seguía eligiendo el dotenv del checkout. |
| `m5-a-r96-red` | `dae53e02679ee0615979d2b3b24ff45f56510205` / `1f7cdef8a51c6d51499d98c250d23a6c482fa6d2` | 7 fallos causales y 1 control pasa, 4,70 s. Las referencias históricas sin procedencia verificable desplazaban la ubicación de usuario prevista por R96. |
| `m5-a-r94-r96-green-558dae0` | `558dae06fd58723b89f77ee80840a7567c42a3a1` / `565e27348210897e9c6ac2492f7c3447345e95de` | 58 pases en 21,97 s de pytest (21,935 s en JUnit), salida 0. Arranque instalado simulado, rutas, preferencias y activación con snapshot verificado. |

El contrato R96 en SPEC y PLAN fue aprobado en
`46664380c12ec49ae8393455dd21ac514b1ce024`. La revisión independiente
aprobó la fuente exacta del GREEN. El foco comprobó el uso del dotenv
de usuario ante una referencia histórica sin procedencia, la continuidad
de una fuente anterior legítima respaldada por recibos y la prioridad de
`HERE_ENV_FILE`. Los cinco commits quedaron integrados en `f27b45a`.
La validación del paquete instalado corresponde a su gate separado.

### T1 · Advertencias de ubicación antes del traslado

**Nivel 2, RED local sintético.** `t1-move-location-red-8105bfd`
registró seis fallos causales por ausencia de aviso antes de preparar el
traslado, y dos controles pasaron en 8,72 s de pytest. El commit fue
`8105bfd576b92dca65a5bebf80e7cdd4dadf957a`, árbol
`df7a78a6424087b480869d2486500369141b166e`. Los controles conservaron
el comportamiento para una ruta local y otra con prefijo similar al
de un directorio sincronizado. El recibo contiene el nodo
`tests/test_ui_settings_move_location.py` y las condiciones de
CPython 3.13.15, Qt offscreen y dotenv aislado.

`m5_move_location_review_sol` aprobó estáticamente
`e46c4fc91ba6e96074e70f19908ba34fb44e256a`, árbol
`8153dcf2cabb49d4666ac9822d15d9d4f9a3fb77`. El aviso identifica
la sintaxis UNC y rutas dentro de una raíz OneDrive declarada,
sin sondear la red. La variante UNC extendida y la comprobación
de ocupación tras el diálogo modal se revisaron en el código.

El primer intento `t1-move-location-green-e46c4fc` sobre esa fuente
registró ocho pases y un fallo de fixture en 8,85 s. La secuencia
selección → aviso → preparación → traslado simulado fue la esperada.
El objeto Qt padre quedó fuera de alcance antes de leer el estado
de bloqueo en la aserción. Se conserva ese recibo y se repite el foco
con la corrección exclusiva del fixture.

El GREEN `t1-move-location-green-aligned-9079a9e` pasó 9/9 en
7,54 s de pytest, salida 0. El commit
`9079a9ec9dfb8d180495da3098c34dfb70dc1e3f`, árbol
`3d56ca2921e2656132384ce16fc09bc3904e0ab7`, conserva la fuente
aprobada y corrige el tiempo de vida del fixture.
`m5_move_location_review_sol` también aprobó ese commit.
El foco incluyó el control de cancelación, traslado y reinicio
sobre la biblioteca verificada. La suite completa del candidato
integrado sigue pendiente.

### T1 · Modo de inteligencia efectivo en Preguntar y Extraer

**Nivel 2, focos locales sintéticos de Qt en Windows.** Los recibos
del directorio de M5 A fijan el lanzador aislado, los nodos y los
árboles. Los tiempos son del resumen de pytest.

| Corrida | Commit exacto / árbol | Resultado y alcance |
| --- | --- | --- |
| `m5-a-mode-preference-red-da2f50e` | `da2f50efbee31e17576e908b3c690b714ab94952` / `d152387bfe87c515218fce7d1e0327f3c3a1e31e` | 4 fallos causales y 5 controles pasan, 5,84 s. Las vistas ignoraban el modo proveedor de JSON, dotenv y proceso, y una vista nueva ignoraba la preferencia recién guardada. |
| `m5-a-mode-preference-green-2e9077d` | `2e9077d1dd63fd70c81229f15d8c3ae7c0449933` / `5f3f4236be9a6b7bb3ccfccd9ffc20d26eff83cb` | 9 pases, 12,96 s. Modo local de fábrica, prioridad de configuración, apertura tras guardar, selección explícita preservada, vista previa e inyectada locales y consentimiento explícito de proveedor por sesión. |
| `m5-a-mode-preference-ui-regressions-2e9077d` | `2e9077d1dd63fd70c81229f15d8c3ae7c0449933` / `5f3f4236be9a6b7bb3ccfccd9ffc20d26eff83cb` | 14 pases, 5,68 s. Regresión de Qt de alcance, citas, resultado histórico, cancelación, invalidación y aviso de proveedor. |

Los tres recibos registran cero omisiones y cero procesos residuales.
La revisión independiente posterior al GREEN aprobó el commit exacto.
El foco verificado aquí usa un proveedor simulado.

### T1 · Borrado de originales nativos verificados (R95)

**Nivel 2, focos locales sintéticos en Windows.** El índice
`C:/Users/savar/.codex/evidence/here/m5-a-r95-native-delete-20261130/EVIDENCE.md`
conserva comandos, resultados exactos y hashes de los artefactos.

| Corrida | Commit exacto | Resultado y alcance |
| --- | --- | --- |
| RED histórico | `46a566979164dee0fad5f2b72f4c601e8e73a3da` | 4 fallos causales y 1 control pasa, 57,89 s con CPython 3.14.7. Sobrevivían los tres originales inspeccionados en la biblioteca inicial y se informaba completado con una transcripción modificada en A o C. Pasó el control de conservación de originales importados. |
| `qt-red-86b65c6` | `86b65c647570572f112ccc7753ebdea7c2319cda` | 1 fallo causal, 8,41 s. El estado de Ajustes omitía la ubicación de la biblioteca activa en el borrado pendiente. |
| `green-e4f4e83` | `e4f4e83e88a98378bb8a61a76a62ad2063db8912` | 54 pases y 1 omisión por falta de privilegios para crear symlinks de directorio, 212,23 s con CPython 3.13.15, salida 0. Árbol `1a7dc3986babb574caa11588a202199bf44368c8`. |

La revisión independiente aprobó el candidato GREEN exacto. El foco
usó PCM y transcripciones sintéticas para comprobar la purga de WAV,
transcripción final y cruda con y sin traslados A → B → C. Verificó
supresión, reintento tras reiniciar Ajustes, ACK y guardas ante cambios
de identidad, caída, unlink parcial y pérdida de autoridad SQL. Ante
prueba insuficiente, el resultado permanece pendiente y conserva la
supresión. Las ubicaciones pendientes aparecen en Ajustes. Los
controles preservaron originales importados y externos, otra reunión
y el dotenv sintético.

Este foco de R95 queda acotado a los originales nativos verificables
y su borrado confirmado. El canario integral con temporales y backups
de portabilidad, la acción «Borrar mis datos» de R93 y la suite
completa tienen alcances de verificación propios.

### R95 · Reintento nativo y recuperación tras contención del catálogo

**Nivel 2, focos locales sintéticos.** Los tiempos corresponden a JUnit.
Los recibos de reintento están en `m5-a-r95-native-retry-20261130`.
Los demás están en `m5-settings-20261130-01`.

| Fuente y recibo | Resultado y alcance |
| --- | --- |
| RED `8983b40` | Cuatro fallos y un control aprobado en 24,180 s. Cubre el borrado de originales tras cancelar un reintento en curso. |
| `supplemental-red-68245c3` | Dos fallos y un control aprobado en 11,752 s. Cubre la ruta de procesamiento con audio existente y cambio de estado. |
| `green-c431b02` | 56/56 en 128,877 s sobre `c431b02667e16e9b7523eb65ee3edc106af753a2`. |
| `t1-r95-recovery-restart-red-6ec2cea` | Tres fallos causales en 14,769 s al recuperar la custodia de originales tras contención del catálogo. |
| `t1-r95-recovery-restart-green-a3ea9c3` | 26/26 en 41,001 s. |
| `t1-r95-busy-through-materialization-red-230a82c` | Un fallo en 5,813 s cuando la contención sigue durante la materialización. |
| `t1-r95-busy-restart-red-6544671` | Dos fallos en 12,982 s al recuperar después de que SQLite vuelva a estar disponible al reiniciar. |
| `t1-r95-joined-recovery-green-793ddb2` | 45 pases, una omisión por symlink y cero fallos o errores en 225,098 s, sobre `793ddb2690d83525197f11d4451f1e2134f4372b`. |

La revisión del integrado pidió cubrir un fallo de dispositivo durante
el arranque con audio aun cuando el constructor no llegue a devolver el
handle. Ese caso sigue en trabajo en el chat D. El criterio 13 completo
también requiere el inventario de portabilidad y backups de B. Quedan
pendientes la suite completa, los gates hospedados y la certificación de C.

### R95 · Fallo de dispositivo durante el arranque de captura

**Nivel 2, foco local sintético de Windows.** En
`m5-a-r95-native-start-failure-20261130`, el RED
`red-b8c73957fd6ec528e998329e83c70440a8ac4cbd.xml` registra dos fallos
causales y dos controles aprobados en 27,100 s de JUnit. El foco ejercita
un fallo de arranque con audio antes de que el constructor entregue el
handle. El GREEN `green-e395b30` registró 18/18, cero fallos, errores
u omisiones y 70,980 s de JUnit sobre
`e395b30166f4186de6360bebca5d64b3d68177c0`, con GO de revisión para
ese foco. `src/` y `tests/` coinciden con el integrado
`da38ca07a273ac8857f839f8e7c596af364f00e5`.

El foco cubre el caso adicional pedido en revisión. La suite completa,
la revisión del grupo, los gates hospedados y la certificación siguen
pendientes. El canario integral del criterio 13 conserva su dependencia de B.

### M5 A · Suite integrada y fallos Qt dependientes del orden

La suite `m5-a-full-38a987f-02` sobre
`38a987f2c398649f5686b1f1e8fe6d1db26f7c1b` registró 2.118 pases,
dos fallos Qt, 121 omisiones y cero errores en 1.204,857 s de JUnit.
Fallaron `test_settings_move_cancel_then_accept_and_restart_on_verified_library`
y `test_closing_settings_after_move_commit_still_retires_old_desktop`.
Los dos smokes del wheel 0.5.0 instalado en modo no editable pasaron:
`cli_main` en 6,174 s y `gui_main` en 4,274 s de JUnit, evidencia
local de nivel 2 para esos casos.

En la misma fuente, `t1-qt-cutover-exit-fresh-38a987f` pasó ambos casos
en 8,661 s. `t1-qt-cutover-exit-ordered-38a987f` registró un pase y
dos fallos en 13,508 s cuando los precedió
`test_exit_does_not_quit_until_terminal_and_completion`. Ambas
mudanzas activaron su destino. La reproducción acota el orden del
fallo de salida, con causa aún por confirmar. Los tres recibos se
conservan bajo `m5-settings-20261130-01`. El nivel 1 del grupo queda
pendiente, al igual que los gates hospedados y la certificación.

### M5 A · Diagnóstico de salida Qt y reemplazo de ajustes en Windows

Los recibos están en `m5-settings-20261130-01`. Los tiempos indicados
son de JUnit.

| Corrida | Resultado y alcance |
| --- | --- |
| `t1-qt-cutover-exit-observed-ec9c080` | Un pase y dos fallos en 13,556 s. El recibo instrumentado mostró un atributo `quit` que ocultaba el método compartido. En ambos casos la aplicación despachó la salida y drenó trabajos y reproducción. |
| `t1-qt-cutover-exit-green-3581972` | Con los spies de `quit` corregidos, 46 pases y un fallo en 25,891 s. El fallo ocurrió antes de activar el destino y la corrida carece de diagnóstico del error interno. |
| `t1-qt-cutover-migration-observed-3581972` | Repetición instrumentada sobre el mismo commit: 47/47 en 25,403 s. Las siete repeticiones individuales del traslado también pasaron. |
| `t1-windows-reader-and-tray-spies-red-d042b7a` | Dos fallos y dos controles aprobados en 2,876 s. Reprodujo por separado un WinError 5 real en el caso de dos operaciones públicas de ajustes y la sombra de `exec` en el caso de bandeja. |

El WinError 5 reproducido demuestra el problema de reemplazo concurrente
por separado. La causa del fallo anterior al activar el destino en
`3581972` sigue sin confirmación. Los candidatos `5d7f4c7` (reemplazo)
y `47e9eaf` (spy de `exec`), y el control de bloqueo persistente
`ed89e7b`, formaron parte de la preparación del foco Windows.

**Nivel 2, focos locales sintéticos.**
`t1-windows-reader-and-qt-green-47e9eaf` pasó 10/10 en 8,755 s.
La revisión independiente de ese candidato detectó un P2 de cancelación.
`t1-qt-move-cancel-before-replace-red-1801363` dio un fallo causal en
3,508 s. Tras una denegación real de reemplazo y una solicitud de
Cancelar, el traslado devolvió `completed`.
`t1-atomic-cutover-and-qt-green-4b43349` pasó 94 casos, omitió uno por
falta de privilegios de symlink de directorio y tuvo cero fallos o errores
en 47,868 s de JUnit sobre `4b43349aa40c3976c9b97b4d14c6ffbfd4b4573c`.
La revisión independiente dio GO de código sobre esa fuente. La corrección
comprueba Cancelar antes de cada intento de publicar el traslado. Los
focos se limitan a sus fuentes. El nivel 1 integrado y los gates hospedados
siguen pendientes.

### M5 A · Suite local y gates hospedados de PR #36

El [PR #36](https://github.com/srodriguez-lefebre/here/pull/36) registró
los siguientes resultados en el head exacto
`8387ea77070f6a8c8b65c1ff9416b85d9e16f005`, árbol
`7653abc6dcca723305351809a71ab2041d72f059`. La revisión independiente
aprobó ese head. Copilot se omite por ruling 64.

**Nivel 1, suite local Windows.** `m5-a-full-8387ea7-01` pasó 2.123
casos, omitió 121 y tuvo cero fallos o errores en 1.030,822 s de JUnit,
con Python 3.13.15. Pasaron ambos smokes de las entradas `cli_main` y
`gui_main` del wheel 0.5.0 instalado en modo no editable. El recibo
`receipt.json`, `pytest.log` y `pytest.xml` están bajo
`m5-settings-20261130-01/m5-a-full-8387ea7-01/` en la carpeta local
de evidencia. El SHA-256 del JUnit es
`e1cbae7fabdca7a5f06f9c86da03b6981fefea97b6c20bdb719bba70170eff11`.

**Nivel 2, gates Windows hospedados.** Ambas corridas concluyeron con
fallo el 1 de diciembre de 2026 UTC. El nivel 2 del grupo sigue abierto.

| Corrida y job | Resultado y alcance |
| --- | --- |
| [CI 46552462176 · Tests (windows-latest, Python 3.13) · 142319054404](https://github.com/srodriguez-lefebre/here/actions/runs/46552462176/job/142319054404) | 2.137 aprobadas, 106 omitidas y un fallo en 664,34 s de pytest. `tests/test_application_migration.py::test_unsafe_destination_is_rejected_before_staging[alias]` devolvió `failed` cuando se esperaba `blocked`. |
| [Windows package 46552462154 · Locked Windows bundle and installer · 142319053949](https://github.com/srodriguez-lefebre/here/actions/runs/46552462154/job/142319053949) | El build y las verificaciones de SQLite y Qt Multimedia pasaron. En el paso de instalación con AppId estable, se verificaron el inventario instalado, la apertura de la GUI desde Inicio y el rechazo del reemplazo con la aplicación activa. La comprobación de salida de la GUI instalada e inactiva, que usa `CloseMainWindow()` y un límite de 10 s, falló. `scripts/smoke_windows.ps1:145` registró `Owned idle GUI did not exit safely`. |

El recibo de paquete deja indeterminado si `CloseMainWindow()` devolvió falso
o si se alcanzó y agotó la espera de salida. La condición de la línea 145
evalúa esos resultados en ese orden y se corta ante el primero que falla.

**Nivel 3.** La instalación en Windows limpio y la actualización sobre
el 0.2.0 real siguen abiertas para M5 C. Los criterios de M5 conservan
sus gates y la prueba de dos horas queda **omitida por ruling 5**.

### M5 A · Reproducciones locales de los fallos hospedados

**Nivel 2, validación del destino en Windows.** Los recibos, logs y
JUnit están bajo `m5-settings-20261130-01/` en la carpeta de evidencia.
En `661ed74763b9c4eae84d649c551deedf5795beed` el RED
`m5-a-hosted-destination-red-661ed74` reprodujo un fallo causal
(`failed` en vez de `blocked`), con tres pases y una omisión por
symlink en 16,55 s de pytest. El mismo validador rechaza
`FILE_ATTRIBUTE_REPARSE_POINT` antes de normalizar o admitir el destino.
La corrección `58d9bf61f4b86cf6c3926ecde3858725bac2ec4c` clasifica ese
rechazo tipado específico en la validación inicial y en las dos
revalidaciones. Recibió GO independiente de `m5_a_hosted_independent_sol`.

| Corrida en `58d9bf6` | Resultado |
| --- | --- |
| `m5-a-hosted-destination-green-58d9bf6` | Con el prefijo temporal más largo, ocho pases, una omisión y 14 fallos. |
| `m5-a-hosted-destination-green-58d9bf6-short` | Sobre la misma fuente, con solo el prefijo temporal acortado, 22 pases y una omisión por symlink en 31,85 s de pytest. SHA-256 del JUnit `34b13a1914ca95430a6ac5423b379dc930ad0cf2332aaa72b1cb73774a6c7590`. |

**Nivel 2, diagnóstico local de salida.** En
`m5-a-hosted-idle-exit-20261201/`, el RED
`hosted-idle-exit-red-213e46b` sobre
`213e46b5bb026495cf788c78a777e051ca7ddf54` dio un fallo en 3,54 s de
pytest. El JSON fijo del perfil invocador podía alcanzar el proceso hijo.
El recibo `portable-modal-vs-idle.json` mide el ejecutable portable del
artefacto `15442730343` de #36. Sin JSON fijo, la primera ejecución
quedó visible, la ventana principal estaba deshabilitada y
`CloseMainWindow()` devolvió falso. Con un JSON sintético aislado, la
ventana principal estaba habilitada, la solicitud devolvió verdadero y
la GUI salió con código 0 dentro del límite de 10 s. Tras la limpieza
quedaron cero procesos residuales. El recibo hospedado conserva indeterminada
la rama que falló en la línea 145. Sigue pendiente la verificación del
candidato de salida y del head integrado en CI y paquete Windows.

### M5 A · Verificación dirigida del smoke de salida en reposo

**Nivel 2, foco local Windows.** El RED suplementario
`hosted-idle-exit-red-preseed-6c96b6a` sobre
`6c96b6a7188abfdb6503e36c795360ea64fd3757` produjo un fallo causal
en 1,53 s de pytest por la falta de preferencias inicializadas.
`hosted-idle-exit-green-8276dcc` pasó 38 casos y omitió tres opt-in
(dos de wheel y uno de onedir) en 17,62 s de pytest sobre
`8276dcc99b2856733485647ec2982a60622be1fa`, árbol
`198aacc2559c9565f5d985ad1b628daf4cc88279`, con GO de revisión
independiente de Chat A.

En el script de smoke, el JSON fijo se escribe bajo un `LOCALAPPDATA`
aislado con preferencias inicializadas y bandeja e inicio de sesión
desactivados. El script valida la ventana principal real por su título,
registra el resultado de cierre y el código de salida, conserva el handle
para la limpieza y restaura el entorno. El recorrido portable del script
`8276dcc` pasó con el binario verificado de `8387ea7`, conservó los
canarios sintéticos del perfil invocador y dejó cero procesos residuales.
Los recibos se conservan en `m5-a-hosted-idle-exit-20261201/`, incluida
la corrida `portable-candidate-smoke-8276dcc`. La suite completa, el CI
y el smoke de instalación hospedada del nuevo head integrado siguen
pendientes. La instalación limpia queda para M5 C.

### M5 A · Ajustes y runtime Windows integrados · 2026-12-01

El [PR #36](https://github.com/srodriguez-lefebre/here/pull/36) se mergeó
a las 12:11:31 de Montevideo (15:11:31 UTC) en
`a417059dcd5075536da431df76a8d9f3d6b03e9a`. Su segundo padre es el head
`4565d628779f0d7ac879de2314087e0931ffb2a5`. Ambos tienen el árbol
`a976ab8b006ecbff29e783e86a76f74ea4b1b458`. La revisión independiente
de `m5_a_hosted_independent_sol` dio GO en ese head. Copilot se omitió
por ruling 64.

| Evidencia | Resultado |
| --- | --- |
| Nivel 1 y 2 · [CI 46666741965, job 142710649070](https://github.com/srodriguez-lefebre/here/actions/runs/46666741965/job/142710649070) | La suite completa de Windows offscreen del head revisado pasó 2.140 casos y omitió 106 en 666,30 s de pytest. |
| Nivel 2 · [Paquete 46666742024, job 142710649201](https://github.com/srodriguez-lefebre/here/actions/runs/46666742024/job/142710649201) | Pasaron la instalación con AppId estable, apertura real desde Inicio, rechazo del reemplazo con la app activa, salida en reposo, reinstalación y desinstalación con preservación del canario sintético. Pasaron SQLite v2 distribuido y Qt Multimedia. El smoke de reposo usa el perfil R86 aislado de R99. |
| Nivel 2 · [Artefacto Windows 0.5.0, 15498586210](https://github.com/srodriguez-lefebre/here/actions/runs/46666742024/artifacts/15498586210) | Digest `sha256:5ea275cfc89da2bcb2322289cb2298f4bfde86329c69eb064c9947d21c57cf1c`. |
| Nivel 2 · wheel local exacto | `m5-a-wheel-4565d62-01` pasó sus dos smokes en 18,84 s. SHA-256 del JUnit `e47ba8305ea1fe9930441564be25e5f8b420dc8eb3bf29943aec8c5d56261e0e`. |

La suite local `m5-a-full-4565d62-01` quedó interrumpida al 39 % durante
un caso de reproducción que había pasado antes. Terminó con código
`1073807364` y sin JUnit, con causa indeterminada. Su log registra los
dos smokes del wheel aprobados. Los recibos locales y de GitHub se guardan
en `C:/Users/savar/.codex/evidence/here/m5-settings-20261130-01`. Las
corridas históricas con fallos conservan sus propios resultados.

Los criterios 3, 5 y 13 siguen abiertos para A+B. **Nivel 3** queda
pendiente para M5 C en Windows limpio, con primer inicio del candidato
1.0.0 y actualización desde el 0.2.0 real. La prueba de dos horas sigue
**omitida por ruling 5**.

### M5 B · Relevo documental de portabilidad · 2026-12-01

El [PR #37](https://github.com/srodriguez-lefebre/here/pull/37) se mergeó a
las 12:29:45 de Montevideo (15:29:45 UTC) en
`9f0cfd898000a278b6ceb90cbee49d70a1032362`. La revisión independiente de
`m5_b_handoff_independent_sol` dio GO sobre el head exacto
`e3cb5d955f79ef3519115e1831aa03e248968ad6`. Copilot se omitió por ruling 64.

**Nivel 2 del relevo documental.** En ese head, la suite Windows pasó
2.140 casos y omitió 106 en 650,41 s de pytest. El paquete Windows
0.5.0 y las comprobaciones de instalación con AppId estable también
pasaron. [CI 46677339433, job 142748749345](https://github.com/srodriguez-lefebre/here/actions/runs/46677339433/job/142748749345) · [Paquete 46677339320, job 142748748194](https://github.com/srodriguez-lefebre/here/actions/runs/46677339320/job/142748748194) · [Artefacto 15505370909](https://github.com/srodriguez-lefebre/here/actions/runs/46677339320/artifacts/15505370909)

Siguen pendientes las pruebas integradas de A+B, incluidos los
criterios 3, 5 y 13, y la aceptación de producto de M5 B. El nivel 3
de M5 C sigue pendiente para instalación limpia, primer inicio instalado y
actualización real de 0.2.0 al candidato 1.0.0. La prueba de dos horas sigue
**omitida por ruling 5**.


### M5 B · Integración local de portabilidad · 2026-12-01

**Nivel 2 focalizado.** El candidato
`064f528312d4f605843dc81e476a4501b511fa31` pasó 27 casos y omitió uno
en 77,45 s de pytest en Windows. La integración partió del merge
`9c351fc` y de la base sintética `ad820c7`, con GO estático independiente.
En esa base pasaron los 14 controles de compatibilidad en 43,22 s.
La corrida previa de canarios dio un pase y un fallo en 7,01 s. El canario
de borrado quedó bloqueado al mover una reunión cuyo audio se había omitido.

| Alcance del foco A+B | Resultado |
| --- | --- |
| Criterio 5, privacidad | Pasó el canario de grabación sintética, búsqueda, pregunta explícita, exportación y borrado. Verificó la ausencia de frases canario en logs retenidos y los límites de rotación. |
| Criterio 13, borrado de la selección | Pasó el canario tras dos traslados, con purga de la reunión seleccionada, protección del material de control y reimportación sujeta a supresión. |
| Admisión Qt y CLI, traslado y exportes | Pasaron los bloqueos mientras el trabajo conserva recursos, el rechazo de escritorios obsoletos, la raíz fijada de CLI y la recuperación o bloqueo por registros de exportación. Pasó la publicación ZIP en el mismo volumen. |
| Traslado, citas y custodia | Pasaron los cuatro casos de audio omitido, WAV portable en la raíz activa, revisión nativa que reutiliza audio portable e historial mixto con reconstrucción R92 y custodia diferenciada. |
| Publicación ZIP en otro volumen | Omitida en este equipo. TEMP y TMP estaban en el único volumen temporal autorizado y RUNNER_TEMP no estaba definido. Pendiente el foco hospedado con un segundo volumen elegible. |

El JUnit integrado es `m5-b-ab-green-064f528/pytest.xml`, con SHA-256
`6de424ade2d845ee3e8d26347c6ec3a3fb3c118dd06ee25454dad4817563ec48`,
bajo `C:/Users/savar/.codex/evidence/here/m5-b-windows-foci-20261130/`.
El [ledger](DELIVERY.md#2026-12-01--m5-b-integrated-local-windows-evidence)
conserva los recibos y fallos anteriores, incluido el RED de rutas largas
y su repetición con temporales más cortos.

Quedan pendientes las mediciones de rendimiento, la suite completa,
CI y paquete Windows sobre el head final, la revisión y aceptación del
grupo y la certificación de nivel 3 de M5 C. La prueba de dos horas sigue
**omitida por ruling 5**.


### M5 B · Rendimiento nativo y controles adicionales · 2026-12-01

**Nivel 2 focalizado.** En `ba9959ff4e8fb51ef8e36076e15e8abf568fad88`,
Windows pasó los dos benchmarks en 41,06 s. La búsqueda pública con
supresión dio 389,52534500017464 ms p95 sobre 1.000 reuniones y 100.000
segmentos, con cinco consultas de calentamiento y 40 medidas. El mayor
intervalo del heartbeat Qt fue 15,6115 ms con ocho consultas renderizadas
y sus workers drenados. Se usó la DLL del paquete auditado del PR #30
con el código fuente C verificado contra el candidato.

Sobre la misma fuente de producto, el control de traslado retiró el
temporal legítimo de exportación antes de copiar (4/4 en 6,28 s, sin
omisiones). El control de reconstrucción R92 reimportó explícitamente la
respuesta tras recuperar el historial mixto, con su dependencia no
citada exacta y fuera de la caché (4/4 en 20,84 s, sin omisiones).
Los hashes JUnit, revisiones y comparación de mypy figuran en el
[ledger](DELIVERY.md#2026-12-01--m5-b-types-native-timings-and-supplemental-controls).

Siguen pendientes la suite completa, la prueba hospedada en un segundo
volumen, CI y paquete Windows sobre el head final, la revisión y
aceptación de grupo y la certificación de nivel 3 de M5 C. La prueba de
dos horas sigue **omitida por ruling 5**.


### M5 B · Custodia de citas y regresión previa al PR · 2026-12-01

**Nivel 2 focalizado.** La regresión amplia en `c4f40d5` pasó 75 casos
en 109,02 s. La revisión independiente pidió verificar el recibo propio
de la revisión nativa citada cuando reutiliza un WAV portable.
El RED `31718e5` dio un fallo causal y tres pases en 20,85 s. El arreglo
en `13db9a8` recibió GO independiente y verifica el enlace exacto en
el recibo de la revisión citada y la prueba del dueño del WAV.

En `13db9a8` pasaron 27 casos del foco con prefijo temporal largo,
incluidos todos los de admisión y citas. Hubo un fallo durante la
preparación del recibo portable en el canario de borrado, antes de
borrar, y una omisión por el segundo volumen, en 72,40 s.
`e93e173` acortó el directorio del caso sin cambiar sus aserciones.
El canario pasó solo, bajo el mismo prefijo externo, en 9,71 s.

En `13db9a8`, los dos benchmarks nativos pasaron en 40,57 s.
La búsqueda dio 401,304610000011 ms p95 en el corpus de 1.000 reuniones y
100.000 segmentos con cinco calentamientos y 40 mediciones. El máximo
intervalo de heartbeat fue 8,4857 ms. Mypy añadió cero diagnósticos.
Los JUnit y sus hashes figuran en el
[ledger](DELIVERY.md#2026-12-01--m5-b-independent-review-and-pre-pr-regression-checkpoint).

Quedan pendientes la suite completa, el foco hospedado en otro volumen,
CI y paquete del head final, la aceptación de grupo y el nivel 3 de M5 C.
La prueba de dos horas sigue **omitida por ruling 5**.

### M5 B · Candidato de portabilidad · 2026-12-01

La revisión independiente de `m5_b_group_independent_sol` dio GO al head
exacto `45056a4278eeeba180ea72ef332b6e334d70dbfb` del PR de producto.
Copilot se omitió por ruling 64.
[PR #38](https://github.com/srodriguez-lefebre/here/pull/38)

Los focos sintéticos de nivel 2 para admisión, traslado, exportación, citas
y los canarios de los criterios 3, 5 y 13 conservan los resultados y límites
de sus propios heads. El paquete Windows 0.5.0 del head revisado pasó
como evidencia de nivel 2. El recibo verifica seis hashes de componentes,
776 entradas de inventario, 110 pruebas nativas y seis smokes frozen.
Qt Multimedia pasó 1/1. El ledger conserva el digest del artefacto
descargado y la ubicación del recibo.
[Paquete 46688432248, job 142788793803](https://github.com/srodriguez-lefebre/here/actions/runs/46688432248/job/142788793803) · [Artefacto 15511227310](https://github.com/srodriguez-lefebre/here/actions/runs/46688432248/artifacts/15511227310)

En el primer intento de CI de #38, el job Windows se canceló cerca de los
20 minutos. El log alcanzó 2320 pases, 104 omisiones y cuatro fallos de
accesibilidad antes de la cancelación. La suite quedó incompleta. El foco
local `m5-b-ci-qt-red-45056a4` reprodujo los cuatro fallos de nombre
accesible en Biblioteca y en el detalle, en ambos temas, con 11/11 pases
en el control de bandeja.
[CI 46688432348, job 142788792416](https://github.com/srodriguez-lefebre/here/actions/runs/46688432348/job/142788792416)

En ese mismo job pasaron los dos casos de publicación ZIP en el volumen de
destino, `same-volume` y `different-volume`, como evidencia de nivel 2
para `45056a4`. Quedan pendientes el próximo head de producto, el CI verde
de ese head y el merge de #38.

El relevo documental de C debe anclarse al merge real de B bajo R14.
El nivel 3 de instalación limpia, primer inicio instalado y actualización
real desde 0.2.0 queda para el candidato exacto 1.0.0. La prueba de dos
horas sigue **omitida por ruling 5**.

### M5 B · Segunda ronda del PR de portabilidad · 2026-12-01

La sonda en orden `m5-b-ci-ui-order-45056a4` reprodujo el bloqueo
durante el arranque minimizado y se detuvo de forma controlada. La traza
terminó en el bucle nativo de Qt. El cambio `27668e7` añadió nombres
accesibles a los cuatro botones de portabilidad y su foco pasó 28/28 en
10,39 s. El cambio `f09d16a` acotó el stub del bucle a la factory de
aplicación del fixture de arranque.

La segunda ronda de #38 recibió GO independiente de
`m5_b_group_independent_sol` sobre
`ce9f3c297198f7eb134418fc23e3466ba0c243ed`. El foco ordenado de ese head
pasó 201 casos, incluidas las comprobaciones de accesibilidad y las cuatro
variantes de arranque, con una omisión del benchmark opt-in, en 82,67 s.
CI y paquete Windows se reiniciaron sobre el nuevo head. Sus resultados y
el merge de #38 siguen pendientes. El relevo R14 de C queda ligado al
merge real. La prueba de dos horas sigue **omitida por ruling 5**.

En `ce9f3c2`, el foco `m5-b-wheel-ce9f3c2-01` pasó los dos smokes de
entrada de la wheel no editable en 7,05 s como evidencia de nivel 2.
R101 registra la decisión del fixture de inicio minimizado y conserva
el smoke de salida de la aplicación instalada de R99. Las dos corridas
hospedadas siguen en progreso.
[CI 46693767630](https://github.com/srodriguez-lefebre/here/actions/runs/46693767630) · [Paquete 46693767577](https://github.com/srodriguez-lefebre/here/actions/runs/46693767577)

#### Resultado de la segunda corrida hospedada

Windows CI completó la suite de `ce9f3c2` con 2339 pases, 106 omisiones
y un fallo en 733,29 s. Pasaron ambos casos de volumen y las cuatro
variantes de inicio minimizado de R101. Falló la activación de una cita
en el historial portable. La sonda local
`m5-b-ci-history-scale-probe-ce9f3c2` reprodujo el fallo con
`QT_SCALE_FACTOR=1.25` después de cuatro pases de reproducción, en 5,75 s.
[CI 46693767630, job 142807996601](https://github.com/srodriguez-lefebre/here/actions/runs/46693767630/job/142807996601)

El paquete Windows 0.5.0 del mismo head pasó como evidencia de nivel 2.
Los recibos verifican seis hashes, 776 entradas, 110 pruebas nativas,
un control de Qt Multimedia y el smoke AppId.
[Paquete 46693767577, job 142807996752](https://github.com/srodriguez-lefebre/here/actions/runs/46693767577/job/142807996752) · [Artefacto 15512242541](https://github.com/srodriguez-lefebre/here/actions/runs/46693767577/artifacts/15512242541)

La corrección de la prueba sigue en preparación. Quedan pendientes el
próximo head exacto, sus gates y el merge de #38.

### M5 B · Tercera ronda del PR de portabilidad · 2026-12-01

En `ce9f3c2`, la sonda ordenada a escala 1,25 dio cuatro pases y un
fallo de activación de la cita. El caso aislado a 1,25 pasó, al igual
que los cinco casos ordenados a la escala predeterminada. El head
`05ed02bb9679c48f8c20bbb94fbaa2c21aebfc2f` recibió GO independiente de
`m5_b_group_independent_sol`. El cambio de R102 se limita a la prueba
Qt de historial portable. Comprueba la geometría y el foco del botón
visible, lo activa con Espacio y verifica el mismo callback de cita.
El foco ordenado del head exacto dio 5/5 en 5,91 s a escala 1,25 y 5/5
en 5,54 s a escala predeterminada.

CI y paquete Windows de este head están en curso. El merge de #38 y el
relevo R14 de C siguen pendientes. La prueba de dos horas permanece
**omitida por ruling 5**.
[CI 46697090181](https://github.com/srodriguez-lefebre/here/actions/runs/46697090181) · [Paquete 46697090102](https://github.com/srodriguez-lefebre/here/actions/runs/46697090102)

### M5 B · Portabilidad integrada · 2026-12-01

El PR de producto #38 se mergeó a las 14:14:44 de Montevideo
(17:14:44 UTC) como `b4f07a531ba01068c4e7bececd5f87b4d18060a4`.
El segundo padre es el head con GO independiente
`05ed02bb9679c48f8c20bbb94fbaa2c21aebfc2f` y ambos conservan el árbol
`da6d3fbda9e3e49776654bf01f3e1146de73ae42`. Copilot se omitió por R64.
[PR #38](https://github.com/srodriguez-lefebre/here/pull/38)

- **Windows CI, nivel 1 y 2.** El head exacto registró 2340 pases,
  106 omisiones y dos avisos en 1052,83 s. Pasaron ambos volúmenes,
  los canarios de los criterios 3, 5 y 13, los cuatro arranques de R101
  y la activación de cita de R102. [CI 46697090181, job 142819974905](https://github.com/srodriguez-lefebre/here/actions/runs/46697090181/job/142819974905)
- **Paquete Windows 0.5.0, nivel 2.** El artefacto del mismo head
  verificó seis hashes de componentes, 776 entradas de inventario,
  110 pruebas nativas, seis smokes frozen y un control de Qt Multimedia.
  Pasó el smoke AppId, incluida la salida en reposo de R99.
  [Paquete 46697090102, job 142819974447](https://github.com/srodriguez-lefebre/here/actions/runs/46697090102/job/142819974447) · [Artefacto 15514663107](https://github.com/srodriguez-lefebre/here/actions/runs/46697090102/artifacts/15514663107)
- **Rendimiento local, nivel 2.** `m5-b-native-timing-05ed02b` pasó 2/2
  en 38,57 s con la DLL del paquete exacto. La búsqueda dio 365,21443 ms
  p95 y el intervalo máximo del heartbeat Qt fue 8,8512 ms.
- **Regresión Qt local, nivel 2.** `m5-b-ci-ui-ordinal-green-05ed02b`
  pasó 201 casos y omitió el benchmark opt-in en 83,00 s.

El merge de B fija la base del relevo documental R14 para C. El 1.0.0
exacto, su instalación limpia, el primer inicio y la actualización real
desde 0.2.0 siguen pendientes en C. La prueba de dos horas permanece
**omitida por ruling 5**.

## M5 C · Matriz de evidencia para 1.0.0

Esta matriz conserva el punto de partida del PR #40. Las verificaciones
posteriores del [candidato anterior](#previous-pr-40-candidate) y de la
[integración en 0.5.0](#windows-integration) se registran por separado.

El PR documental #39 se mergeó en
`ca318d48d06ba57a1b208e3e67ac01fc571892cf` a las 14:41:37 de Montevideo
(17:41:37 UTC). El head revisado `c03d8c46daace145a153206400dbb36c61859804`
recibió GO de `m5_c_r14_independent_sol`. El merge y el head tienen el
mismo árbol `d1409df8696e89466fb0ef41f05351833e8bdc63`. Se aplicó R64.
CI pasó 2340 casos, omitió 106 y verificó ambos volúmenes en 1126,62 s.
El paquete de relevo es 0.5.0. [PR #39](https://github.com/srodriguez-lefebre/here/pull/39) · [CI 46702130550, job 142838246136](https://github.com/srodriguez-lefebre/here/actions/runs/46702130550/job/142838246136) · [Paquete 46702130428, job 142838245878](https://github.com/srodriguez-lefebre/here/actions/runs/46702130428/job/142838245878)

La numeración sigue los [criterios del plan de M5](../MILESTONE_5_PLAN.md#criterios-verificables-de-terminado).
Nivel 1 exige código y suite completa. Nivel 2 registra comprobaciones
automatizadas o smokes sintéticos con su fuente exacta. Nivel 3 registra
la observación en hardware, instalación limpia o proveedor real. Los
gates de #39 verifican el relevo documental de A+B. Las corridas de
producto de C están pendientes en
[`M5_RELEASE_EVIDENCE.json`](M5_RELEASE_EVIDENCE.json).

Las referencias **CI A** y **CI B** identifican los jobs exactos en
`4565d62` y `05ed02b`, respectivamente. Los paquetes A y B son 0.5.0.
Los focos locales conservan su propio head y nivel.
[CI A](https://github.com/srodriguez-lefebre/here/actions/runs/46666741965/job/142710649070) · [Paquete A](https://github.com/srodriguez-lefebre/here/actions/runs/46666742024/job/142710649201) · [CI B](https://github.com/srodriguez-lefebre/here/actions/runs/46697090181/job/142819974905) · [Paquete B](https://github.com/srodriguez-lefebre/here/actions/runs/46697090102/job/142819974447)

| Criterio del plan | Evidencia medida a la fecha | Verificación pendiente de C |
| --- | --- | --- |
| 1 · Primer inicio sin clave | A, nivel 2. `t1-qt-first-run-wiring-green-faaaeae` 15/15 y paquete A con arranque desde Inicio y perfil aislado R99. | Nivel 3. Inicio instalado con perfil sin preferencias ni credencial, bienvenida con ruta de datos, uso de red y configuración de credencial sin revelar valores. Comprobar biblioteca, recuperación local con datos sintéticos y salida mediante **Salir**. |
| 2 · Ajustes fijos y atómicos | A, nivel 2. `t1-atomic-cutover-and-qt-green-4b43349` 94 pases y un skip de symlink, más CI A. | Regresión en la suite exacta C. Referenciar conservación de la copia ante escritura fallida y manejo de versión inválida. |
| 3 · Fuente dotenv y canario de credencial | A/B, nivel 2. Foco `558dae0` 58/58 con frozen simulado, `m5-b-ab-green-064f528` y canario de CI B. | Nivel 2, control instalado exacto R94/R96. Fuente fija presente y ausente, precedencia explícita y control R87. Comprobar que el caso histórico conserva los bytes de ajustes y evita inspeccionar la biblioteca anterior. |
| 4 · Traslado con verificación y rollback | A/B, nivel 2. `t1-atomic-cutover-and-qt-green-4b43349`, `m5-b-ab-green-064f528` y `m5-b-live-export-sibling-f067396` 4/4. | Regresión exacta C de quiescencia, hashes y conservación de la selección anterior ante fallo. |
| 5 · Rotación y canario en logs | B, nivel 2. `m5-b-ab-green-064f528` y `test_m5_privacy_canary_record_search_ask_export_delete` en CI B. | Vincular el recibo exacto B y la regresión C a la fila. |
| 6 · Diagnóstico explícito y acotado | A/B, nivel 2. `t1-cli-diagnostic-green-2328acc` 23/23 y control de miembros aprobados en CI B. | Regresión CLI y Qt del diagnóstico en la suite exacta C. |
| 7 · Bandeja y salida segura | A/B, nivel 2. `t2-integrated-focus-c3417bc` 121 pases y tres opt-in omitidos, paquete A con cierre R99 y cuatro arranques R101 en CI B. | Regresión de bandeja y guardado con trabajo activo, más smoke instalado 1.0.0 de salida en reposo y rechazo de reemplazo activo. |
| 8 · Instancia única e interbloqueo CLI/GUI | A, nivel 2. `t2-instance-exit-ipc-green-61571b9` y `t2-capture-startup-integrated-e8c7c86` 85 pases y tres opt-in omitidos. | Regresión exacta C de IPC, exclusión de captura y coexistencia de consultas. |
| 9 · Inicio de sesión opt-in | A/B, nivel 2. `t2-windows-startup-green-a4614fc` 2/2 con registro simulado, paquete A sin autorun y escenarios R101 en CI B. | Regresión de registro aislado y comprobación de ausencia de autorun del instalador exacto C. |
| 10 · Exportación ZIP con y sin audio | B, nivel 2. `m5-b-claims-export-t1-green-9665a79.xml` 2/2. CI B verificó manifiesto, exclusiones y publicación en ambos volúmenes. | Nivel 3. Exportar con audio en el 1.0.0 instalado en Windows limpio y registrar manifiesto, hash y selección. Remitir al CI para variantes y atomicidad. |
| 11 · Importación, idempotencia y conflicto | B, nivel 2. `m5-b-claims-import-t2-green-6d9e238.xml` 2/2, `m5-b-mixed-reimport-1e423de` 4/4 y CI B con ambos modos de audio y conflicto. | Nivel 3. Importar en raíz limpia y verificar identidades, tiempos, WAV, seek y citas. Comprobar pregunta original y todas sus dependencias de R89, fuera de la caché de consultas. Nivel 2 separado para R100/R92 tras traslado y reconstrucción, incluidas reutilización nativa de WAV portable y falta de prueba. |
| 12 · Corpus de ZIP hostiles | B, nivel 2. `test_portability_hostile.py` y rechazo de contenido ajeno en `test_portability_import.py` en CI B. | Vincular el corpus B y su regresión C, incluidos los límites de escritura y ejecución. |
| 13 · Borrado de reunión seleccionada | A/B, nivel 2. R95 en `e4f4e83`: 54 pases y un skip de symlink. `m5-b-delete-canary-e93e173` y el canario de CI B pasaron. | Nivel 3 separado. Confirmar **Eliminar reunión** tras A → B → C, reiniciar y evidenciar originales propios, canarios y preservaciones por copia bajo R88/R91/R95. Una copia no verificada queda pendiente y mantiene la supresión. |
| 14 · Qt Multimedia y FTS5 empaquetados | A/B, nivel 2. Los paquetes 0.5.0 verificaron Qt Multimedia y SQLite nativo; el paquete B registró 110 pruebas nativas y 776 entradas. | `--smoke-check` empaquetado exacto con `checks.fts5_available` y `checks.multimedia_loadable`, auditoría de inventario, SQLite v2 nativo y fallback, y ausencia de dispositivos, grabación, proveedor o lectura de sesiones en la sonda. |
| 15 · Build reproducible y sumas | B, nivel 2. `m5-b-wheel-ce9f3c2-01` pasó ambos entrypoints. Paquete B verificó hashes e inventario de 0.5.0. | Build 1.0.0 bloqueado, smokes del wheel no editable, inventario, procedencias, avisos externos/embarcados idénticos y verificación de `SHA256SUMS.txt`. Registrar digest de descarga aparte de los hashes de componentes. |
| 16 · Uso instalado en máquina limpia | A/B, nivel 2 parcial. Paquete A abrió desde Inicio. `m5-b-ab-green-064f528` pasó el canario con captura y proveedor simulados y los controles de reproducción de citas portables. | Nivel 3. Desde Inicio en Windows 11 limpio, sin repo ni herramientas de desarrollo en PATH, comprobar biblioteca, seek y pregunta local sin clave. En una corrida separada, capturar ambas fuentes con estímulos sintéticos distintos y registrar captura y transcripción por separado. Si el candidato requiere clave, aplicar R19 al audio y mantener la fila abierta si se omite. El smoke R19 de texto tiene otro recibo. |
| 17 · Actualización real, backup y preservación | A/B, nivel 2. Smokes 0.5.0 preservaron datos sintéticos en reinstalación y desinstalación. El original 0.2.0 está identificado por run `37153737648`, artefacto `11284653479`. C, focos sintéticos de nivel 2: el guard de upgrade `m5-c-upgrade-profile-green-23e1746` dio 23 pases y dos omisiones. El foco `m5-c-r93-green-d7161e8` pasó cuatro casos de aplicación y cuatro de Ajustes de borrado integral. | Nivel 3. Actualizar el original verificado a 1.0.0 y comprobar el acceso a datos legados, búsqueda, seek e integridad. Registrar migración y backup cuando exista catálogo previo. Si la base solo tiene archivos, verificar preservación y medir el backup por separado sobre un esquema previo soportado. Mantener pendiente cualquier evidencia de backup faltante. Sin original válido, mantener el upgrade exacto bloqueado. Separar desinstalación y **Borrar mis datos** R93. |
| 18 · Acerca de y canal oficial | Los paquetes A/B aportan procedencia de build de nivel 2. Acerca de de 1.0.0 carece de medición. | Verificar versión y procedencia del build, canal publicado comprobado o instrucciones manuales e inspección instalada. Registrar el estado de firma observado. |
| 19 · Accesibilidad e inspección visual | B, nivel 2 parcial. `m5-b-ci-a11y-green-27668e7` 28/28, `m5-b-ci-ui-ordinal-green-05ed02b` 201 pases y un skip, R102 5/5 a ambas escalas. C, focos de nivel 2: `m5-c-r93-green-d7161e8` pasó los 12 casos de accesibilidad y `m5-c-about-accessibility-green-a5d97d2` pasó 5/5 en Acerca de. | Pruebas Qt offscreen de teclado, nombres, foco y contraste para seis pantallas y capturas claras/oscuras sanitizadas en Windows limpio. |
| 20 · Matriz y documentación de entrega | Plan, ledger y matriz de preparación con recibos A/B y relevo #39. | Incorporar las corridas reales a la matriz y cotejar README, ARCHITECTURE, plan de M5 y WHATS_NEW con la entrega observada. |

**Prueba de grabación de dos horas con medición de recursos:** **omitida por ruling 5**.

## GUI-1 · Desktop redesign

Windows checks with synthetic data, level 2, 2026-12-19. Local receipts
are in `build/visual/`.

| Run | Coverage | Result |
|---|---|---|
| `gui-all` | UI before compact mode | 252 passed, 1 opt-in benchmark skipped in 83.74 s |
| `gui-compact` | Compact mode and lifecycle code included in `ca04e8f` | 59 passed in 12.49 s |
| `gui-final.xml` | Final Qt selection | 256 passed, 1 opt-in benchmark skipped |
| `windows-final.xml` | Full local suite at `8bdf04e` | 2,333 passed, 124 skipped |
| `gui-distribution.xml` | CI wheel and bundle | 5 passed |

**Hosted CI at `8bdf04e`.** [Attempt 1](https://github.com/srodriguez-lefebre/here/actions/runs/50496026819/job/155808891118)
had seven isolated capture timeouts. [Attempt 2](https://github.com/srodriguez-lefebre/here/actions/runs/50496026819/job/155814992681)
passed those cases and hit the 20-minute limit during an extraction test.
The cause remains unconfirmed. [Attempt 3](https://github.com/srodriguez-lefebre/here/actions/runs/50496026819/job/155821575221)
passed 2,351 tests with 106 skips in 1,012.76 s with unchanged tests and timeouts.

**[Windows package](https://github.com/srodriguez-lefebre/here/actions/runs/50496026895/job/155808891582).**
The [unsigned 0.5.0 artifact](https://github.com/srodriguez-lefebre/here/actions/runs/50496026895/artifacts/17313715143)
matched SHA-256 `26ab03c373533addce65d810fbdd0a517da49109be075a5edb57442025eba09e`.
`ci-8bdf04e/verified.json` records six digests, 776 inventory entries,
110 native tests, Qt Multimedia, six startup checks and installer lifecycle
results. The packaged GUI opened offscreen at 150% scale. The wheel passed
synthetic capture through save, including compact mode, pause, resume and
keyboard restore, at 125%, 150% and 200%. GUI-1 excludes physical devices,
real provider calls and clean-machine certification.

## GUI-2 · Halo

Focused Windows checks with synthetic data, level 2, 2026-12-19. Local receipts
in `build/halo/` cover the following stages.

| Run | Scope | Result |
|---|---|---|
| `red.log` | Original indicator | 11 failed, 19 passed |
| `focus-final.log` | Initial Halo implementation | 81 passed |
| `review-red.log` | Contrast and compact window close before fixes | 6 failed, 1 passed |
| `all-focus.log` | Final selection at `061c2e7` | 88 passed in 12.04 s |

Light and dark renders were inspected. The synthetic Qt check at 150%
covered the color picker, transparency, saving with **Aplicar** and closing
Halo in compact mode. Ruff passed on all ten changed Python files. Mypy reported
18 existing findings, down from 22.

**Windows verification at `8fbf4e1`.** The full local suite with the
noneditable CI wheel, frozen bundle and shipped native extension passed
2,452 tests and skipped 22 in 786.21 s (`windows-final.xml`). Synthetic
PCM passed through the application controller, adapter and Qt bridge to
Halo. Tests at 125%, 150% and 200% covered saving, retrying a failed
write, restoring the 12% default and keyboard restore. The installed
preview entry point also exercised compact drag, pause, resume, click
restore and processing at 150% with temporary preferences.

[Hosted attempt 1](https://github.com/srodriguez-lefebre/here/actions/runs/50519739864/job/155882191407)
failed two isolated capture timing checks involving pause and a blocked
catch-up write. Both passed locally in the full suite and three focused
repeats. [Hosted attempt 2](https://github.com/srodriguez-lefebre/here/actions/runs/50519739864/job/155887689547)
passed 2,368 and skipped 106 in 738.24 s with unchanged source and limits.

The [Windows package job](https://github.com/srodriguez-lefebre/here/actions/runs/50519739860/job/155882190878)
verified 110 native search cases, Qt Multimedia, six frozen launches and
the installer lifecycle with synthetic data. The [unsigned 0.5.0 artifact](https://github.com/srodriguez-lefebre/here/actions/runs/50519739860/artifacts/17322159427)
matched its archive digest, source revision, six checksums and 776 inventory
entries. A local frozen GUI smoke at 150% also passed. Receipts are under
`build/halo/ci-8fbf4e1/`. Level 2 excludes physical audio devices, live
provider calls, clean-machine certification and the 1.0.0 release.

## Halo Windows update

On 2026-12-19, the focused Windows run on the source committed as `f42ac36`
passed 160 tests in 7.90 s. The host lacked permission to create symlinks,
so one test was skipped. This level 2 check (`build/halo-update/focus-final.log`)
covers journal contention and session writes. See the [integration record](DELIVERY.md#halo-windows-update)
for final build evidence.

## GUI-3 · Library

Focused Windows checks with synthetic data, level 2, 2026-12-19.
Local receipts in `build/library-ui/` cover the source changes.

| Revision | Receipt | Result |
|---|---|---|
| `4fc9480` | `red.log` | 11 expected failures, 37 passed |
| `aa56d44` | `review-red.log` | 2 failures reproduced during review |
| `bfa8c76` | `reviewed.log`, `reviewed.xml` | 152 passed in 48.01 s |
| `555f727` | `complete-focus.log`, `complete-focus.xml` | 225 passed in 90.16 s |

Qt previews covered 900 × 650 and 650 × 480 windows in light and dark
themes, plus light mode at 150% scale. Ruff and formatting passed on all
11 changed Python files. Mypy reported nine existing findings, down from ten.

The first local suite started at `aa56d44` and reported 2,363 passes,
124 skips and three failures (`windows.log`). In `final_before`, the test
parent killed the child before it finished writing the capture UUID.
All six publication boundary cases passed separately in 10.85 s
(`publication.log`, `publication.xml`). Two navigation tests assumed the
save button was always visible and both revisions appeared together.

The rerun at `f5f3597` also exposed an outdated expectation for the expanded
historical revision label (`navigation-before.log`). `3f498ea` exercises a
title edit, switches between revisions and checks the label with its new
explanation. `555f727` publishes the test marker atomically. The full rerun
and Windows CI were in progress at this checkpoint. See [PR #44](https://github.com/srodriguez-lefebre/here/pull/44)
for the final results.

## Here Preview

2026-12-19 · `codex/here-preview`. The [three product branches](DELIVERY.md#here-preview)
report synthetic checks for [Halo assistance](HERE_ASSISTANT.md),
[projects and library tools](HERE_PROJECTS.md) and [recording modes](HERE_RECORDING.md).
Their results cover the individual branches. Integrated Windows checks and
installation need separate evidence for the combined revision.

Check migration from a synthetic v3 catalog with its automatic backup,
project isolation including private marks, audio-only recovery, confirmed
text delivery to Halo and independent network switches. Keep real devices,
OpenAI, whisper.cpp and clean-machine acceptance distinct from simulated runs.

The combined desktop passed 62 Windows checks covering startup failure,
quick exit, project assignment, consent changes, playback teardown, tray
and settings. This includes the synthetic record, search, ask, export and
delete canary. A separate 92-test run on the recording branch exercised
the in-process Windows backend, client construction and streaming modes.
The independent review cleared the preview for trial after checking
untimed citations, completed revisions and capture teardown. The preview
PR tracks the full Windows run and the installer receipt for its exact head.

### Verified Preview revision

The [Windows CI run](https://github.com/srodriguez-lefebre/here/actions/runs/50546001573/job/155964198389)
on `ba8b466` passed 2,597 tests and skipped 106. The local suite passed
2,579 and skipped 124. The [package job](https://github.com/srodriguez-lefebre/here/actions/runs/50546001528/job/155964197743)
passed. The [trial record](https://github.com/srodriguez-lefebre/here/pull/48)
reports six checksums, 788 inventory entries, six frozen smokes and 121
checks against the shipped wheel, Qt Multimedia and native search DLL.
The synthetic v3-to-v4 migration verified the backup and eight unchanged
session artifacts. Assistant checks used synthetic text and a fake provider.

Updating the existing per-user installation from `7631888` returned 0.
The inventory, Start shortcut and isolated 150% scale smoke passed for the
unsigned 0.5.0 installer with SHA-256
`b642ac8d2c312f60605013a16389a272350754ab08635ebd82f7a9ba852cd070`.
These level 2 checks exclude physical capture, live web answers, a real
whisper.cpp model and clean-machine certification.

## Previous PR 40 candidate

[PR #40](https://github.com/srodriguez-lefebre/here/pull/40) previously
tested `94b33a315e169e80d18f7ab99277fd0352ef2e09` as a 1.0.0 candidate.
[Windows CI](https://github.com/srodriguez-lefebre/here/actions/runs/46718382694/job/142896706178)
passed 2,408 tests and skipped 106 in 920.59 s. The [Windows package](https://github.com/srodriguez-lefebre/here/actions/runs/46718382773/artifacts/15524952732)
passed the seven manifest checks, 776 inventory entries, two wheel smokes,
110 native search checks, six frozen probes and the stable-AppId lifecycle.
The separate installer variant `variant-94b33a3-bc75be92aea4` also passed.
The [historical package receipt](https://github.com/srodriguez-lefebre/here/blob/72cf6db/docs/development/M5_RELEASE_EVIDENCE.json)
identifies that build. Its level 3 R19 result on 2026-12-01 covers only
synthetic text sent to the provider, with 542 input and 60 output tokens.

## Windows integration

The combined PR #40 test build stays at 0.5.0. The two preceding sets of
receipts apply only to their respective revisions. Check **Biblioteca** →
**Eliminar** separately for a single open meeting, default **Cancelar**,
verified managed originals, external preservation and pending cleanup in
**Ajustes**. R93 whole-library erasure remains a separate operation.

A future 1.0.0 publication still requires a newly pinned artifact and the
[clean Windows 11 protocol](M5_RELEASE_PLAN.md#written-protocol-for-the-future-clean-machine-request),
including upgrade from the original 0.2.0, installed use, uninstall and
separate deletion checks. The two-hour recording remains omitted under R5.

### Desktop deletion checks · 2026-12-19

Level 2 Windows checks during the UI integration committed as `6f9d749`.
The JUnit reports in `build/integration/` cover overlapping cases with
synthetic data, temporary libraries and Qt offscreen.

| Report | Passed | Skipped | Failed | JUnit time |
| --- | ---: | ---: | ---: | ---: |
| `integration.xml` | 79 | 0 | 0 | 73.273 s |
| `recovery-plus-red.xml` | 0 | 0 | 1 | 2.492 s |
| `recovery-green.xml` | 75 | 3 | 0 | 51.642 s |

Both initial project tests reproduced stale selectors and Halo consent
after successful whole-library erasure. Both passed in the two green runs.
Starting from a custom project or General, both selectors return to General
alone, the glossary clears and assistant, web and AI consent reset.

The recovery regression first reproduced a deleted entry in **Sesiones
recuperables**. All 12 cases then passed for completed or pending deletion
from the reader and both Settings actions. **Captura** hides the deleted
session's retry and retains it for an unaffected session. The three skips
required a noneditable wheel environment (two) or a Windows bundle (one).

At `6f9d749` the combined Windows focus run (`windows-final.xml`) passed
175 tests. Five were skipped, including the three artifact-dependent
checks above and two Windows symlink cases lacking the required privilege.
At `d736e5d` thirteen focused deletion checks passed across two runs.
A matching filename alone did not authorize removal of a foreign file.
Legacy snapshots required the Here migration history and matching origin.
An altered attested backup remained pending across catalog loss and retry.

A separate offscreen desktop trial at `d736e5d` used a disposable project,
an 18-second generated recording, synthetic transcript and a fake controller.
It opened a price-change card and its evidence. Enter cancelled the
deletion and preserved the item. Explicit confirmation removed the
catalog entry and the verified native audio and transcript. Processing
the same input without reserving a native capture left the external
originals intact. No real recording or provider was used.

At `22a11c8`, the follow-up cases reproduced and fixed over-removal
of verified snapshots. Removing B preserved both the pre-B migration
backup and its receipt byte for byte, removed a later A+B snapshot, and
left the earlier snapshot eligible for removal when deleting A. Damaged
SQLite copies remained pending. Twelve focused checks passed in two runs.
The helper lifetime test at `47adf72` published its PID atomically.
The prior test read an empty file twice in seven trials. Twelve consecutive
repeats passed with the same process lifetime assertions.

## Here Dev local preview

2026-12-19 · Windows, level 2. Local branch `codex/here-dev` at
`be618b6` with the status indicator follow-up `b2636e1`. The desktop
shortcut resolves to the editable project's own Python 3.13.15 runtime.
A live launch showed Here Dev and the installed Here 0.5.0 together.
The welcome dialog displayed the separate sessions root and reported
an available credential. The installed build still identifies `07633c6`.

Synthetic checks covered normal and redirected storage, a separate
desktop lock and preferences, environment precedence, lookup timing and
response codes, malformed records, redaction, rotation, Realtime failures,
and enabling assistance in the Qt dialog. The editable runtime exercised
a provisional and a confirmed transcript, a quiet detector, a visible
3 × 5 = 15 card and a simulated HTTP 200 with two distinct citations.
The last case produced the fallback and a specific diagnostic. Neither
the input nor the reply, URLs, key, or city appeared in the product log.
The original installed-app failure cannot be attributed to that case.

The full run began before the final changes. It reported 2,717 passed,
126 skipped, two failures and one teardown error. A busy Windows working
directory masked a local model timeout and broke its cleanup assertion.
After `706fdb6`, all 20 local engine tests passed and the three cancellation,
timeout and sharing-violation checks passed in eight consecutive runs.
The other failure was a library deletion UI test during SQLite sidecar
path validation (`test_ui_delete_ack.py`, page case). It passed on three
subsequent runs. Its cause remains open. Path safeguards were retained.

The final focused run passed 213 tests. A further run of the assistant
UI logging and deletion checks passed all 19 tests. Ruff checks and format
passed for 21 changed Python files. The isolated mypy comparison found
the same 15 errors in two files as the baseline. There was no second full
run. This evidence covers the local preview only. Testing used a fake
transport and synthetic text. No microphone, provider calls, installer
build or publication were part of this verification.

## Here Dev capture controls

2026-12-19 · Local Windows checks for `30ae801`. Five focused checks
first failed on the old controls. The new implementation passed 39
capture and assistant checks and an overlapping 240-test selection
including accessibility, project switching, Halo and logging. The 39
passed again after tightening assertions. Offscreen previews covered
light and dark palettes, 900 × 650 and 780 × 600 windows, both toggle
states, interval selection and the guidance shown for audio-only capture.
The real desktop shortcut opened Here Dev after the edits.

Ruff passed for the nine changed Python files. The isolated mypy
comparison retained one pre-existing error and found no new ones.
Tests used temporary projects, synthetic events and no provider or
microphone. This local iteration did not rerun the entire suite or CI.

## Here Dev cancellation

2026-12-19 · Windows, local preview at `b025d30`. In the editable runtime
PySide6 6.11.2 returned integer 16384 for **Yes**. Comparing identity
with the enum ignored the click. Real Qt dialogs and fake controllers
reproduced eight missed confirmations across Capture and Halo. Comparing
by value fixed all eight and exposed three stale-dialog cases. The
shared handler checks the operation phase and start time after the dialog.

217 focused tests passed. After tightening the live pipeline double, all
12 dialog tests passed again. They exercise explicit Yes, Cancel, Enter,
Escape, phase changes and an end-to-end cancellation with the real
application controller, fake capture and a synthetic audio block. The
last case verified worker abort and cleanup, no recoverable session,
Halo hidden and Start available. Ruff and isolated mypy passed for four
Python files. No live microphone, provider, full suite, CI or installer.

## Here Dev Realtime startup

2026-12-19 · Local Windows preview `ba6df8b`. At 44.1 and 48 kHz,
two 1024-frame Windows streams deliver about 90 blocks per second.
The former 256-block queue held about 2.85 seconds. Delaying either
the socket or the session acknowledgement for five seconds of synthetic
input reproduced silent loss of live transcription. These tests identify
a possible failure mechanism. Earlier captures lack a specific reason.

With a simulated socket, both delayed starts preserved the mixed audio
and produced confirmed text. Cancelling and then saving two successive
captures worked. Block and byte overflows each emitted one controlled
failure. The steady-state stall still aborted incomplete audio. Tests
also covered the fallback event, private data filtering and cancellation
during logging before opening a socket.

233 related tests passed. After adding the last pre-connect cancellation
check, an overlapping selection of 75 passed. Ruff and format passed on
six Python files. The isolated type comparison retained four existing
errors in one file. No provider requests, microphone capture, full suite,
CI or installer validation were part of this local test.

## Here Dev Halo capsule

2026-12-19 · Windows, Qt offscreen at `db25b04`. Seven tests failed
against the old card. Three further tests showed that a click started
on one reply could open the next reply's source, rate it or dismiss it.
Moving the pointer while holding the button reproduced two failures
after the first fix. All six replacement cases passed after the final fix.

206 focused tests passed in 30.49 s, including all 16 capsule tests.
The selection covered assistance, Halo, desktop integration, diagnostics
and the Dev shortcut. Synthetic audio levels exercised the ring while
the reply opened. Tests also covered grouped lists, the context menu,
votes and citations with browser opening simulated. Ruff and format
checks passed on five Python files and isolated mypy passed on three
source files. This local check excluded real audio, provider calls, the
full suite, CI and installer validation.

2026-12-19 · On-demand ratings. At `680613f`, ten capsule tests failed
and seven passed. At `0419fe5`, all 207 tests in the same Windows
offscreen selection passed in 34.16 s, including all 17 capsule tests.
Showing the thumbs and voting preserved the source, pin and scroll
position. Ruff and format checks passed on three Python files and
isolated mypy passed on two source files. The same exclusions apply.

2026-12-19 · Inline citations and lists. At `28255ad`, 11 tests failed
and 28 passed. After the link changes, 214 focused tests passed at
`c345860`. Two new tests then reproduced merged list items in web and
contextual replies. At `5d0efda`, all 24 remote assistant tests passed.
The Windows offscreen selection passed all 216 tests in 31.57 s,
including checks for citation targets after line breaks, domain labels
and trailing punctuation. Ruff and format passed on six Python files
and isolated mypy passed on four source files. The same exclusions apply.

2026-12-20 · Capsule placement and timing. The initial focused run
against the previous implementation had ten failures and two passes
in 2.58 s. Separate regressions reproduced acceptance of
61 cards per hour in a current settings file and stale reading time
after a change in line wrapping. Both passed at `3771589`.

239 Windows Qt offscreen tests passed in 46.42 s with synthetic data.
Coverage included the assistant, Halo, capture controls and modes, desktop
integration, project deletion and the Dev shortcut. Screenshots covered
both palettes. Ruff and format passed on seven Python files. Isolated
mypy passed on five source files with `--follow-imports=silent` and
`--ignore-missing-imports`. This local check excluded the full suite,
CI, provider calls, real audio and installer validation.

## Here Dev Halo and project recall

2026-12-20 · Synthetic regressions first failed in three ring tests,
seven local recall and title tests, and six multipart response tests.
The Windows Qt offscreen selection passed 292 tests in 50.56 s at
`00576ab`. Three additional title tests exposed subjects lost after
a date, year range or promotional offer. Independent static review
approved the follow-up at `f175e26` for local testing. The expanded
selection passed all 302 tests in 55.21 s at that revision. Ruff and
format checks passed on 12 files and isolated mypy on seven source files.

The checks used synthetic audio levels, temporary project data and
simulated responses. They covered citation offsets within each text
part and rejection reasons without logging response content. This
iteration excluded the full suite, CI, real audio, provider calls and
installer validation.

## Here Dev weather citations

2026-12-20 · Windows, Qt offscreen. The initial run had 11 failures,
14 passes and 44 deselections. At `52e23fc`, all 69 focused tests passed
in 2.82 s. An expanded synthetic selection passed 313 tests in 47.77 s.
Ruff and format passed on six files and isolated mypy on three source
files. No full suite, CI or installer checks ran.

**R19 · Real provider, 2026-12-20.** The user authorized exactly three
requests with a synthetic city and no session data. All requested
`gpt-4.1-mini`. Calls 1 and 3 reported `gpt-4.1-mini-2025-04-14`.
The provider reported no monetary cost figure for any call.

| Call | HTTP | Input tokens | Output tokens | Total tokens | Result |
| --- | --- | --- | --- | --- | --- |
| 1 · Previous code | 200 | 8,583 | 961 | 9,544 | The 3,296-character answer exceeded the 1,400-character limit. |
| 2 · `filters` variant | 400 | Unreported | Unreported | Unreported | Variant discarded. |
| 3 · Current prompt | 200 | 8,656 | 76 | 8,732 | 12 HTTPS sources, one verified annotation, no weather feed. Here accepted the reply. |

This exhausts the authorization. The checks did not verify forecast
accuracy, user audio or results at the user's location. They cannot
establish the cause of the historical `citation_rejected` event.

## Here Dev indirect questions and controls

2026-12-20 · Windows, Qt offscreen, synthetic data. The two initial
selections for indirect questions and concise answers had 7 failures
and 56 passes, then 4 failures and 40 passes. At `f92e9ee`, 116 passed
in 5.91 s, including negations and numbered items. The close button
and ring menu initially had 8 failures and 31 passes. At `3f2feec`,
40 passed in 10.38 s, including pause and resuming after **Silenciar**.

The expanded selection passed 436 tests in 61.99 s across assistant,
desktop integration, menus, cancellation, capture, lifecycle and tray.
Local report `build/halo-dev-controls/halo-hints-broad.xml`. Ruff and
format checks passed. With `here` mapped, mypy on the same nine files
reported only the existing `_requests` error at `src/ui/app.py:51` on
both `3a2dfe3` and `3f2feec`. This check excluded the full suite, CI,
live provider calls, real audio and installer validation.

## Here Dev reading, recall and judge

2026-12-20 · Windows, Qt offscreen, synthetic inputs on `codex/here-dev`
since `4043113`. Independent review approved these changes for local use.

| Change | Initial results | Follow-up |
| --- | --- | --- |
| Reading time · `d1ff0ba` | 13 failures | 68 passed in 9.63 s |
| Weather and echoes · `28b7ec1`, `a49441d` | 7 and 8 failures | 130 passed in 6.92 s and 83 in 2.84 s. The expanded selection also covered the later weekday fix |
| Meeting recall · `a7f62e3` | 1 failure, 8 errors, 3 passes. Review added 4 and 2 failing cases | Covered stale replies, context digests, fallback and vetoes in the selections below |
| Judge harness · `2963e11` | 11 failures | 11 passed |

After adjustments, 128 passed and one skipped in 6.49 s. The final
expanded selection at `2963e11` had 515 passes and one skip in 61.90 s
(`build/halo-dev-controls/halo-context-final.xml`, exit 0). Both skipped
the opt-in live judge test. Ruff passed on 18 files and mypy on eight
modules. A manual Qt offscreen check of **Medio** gave 8 s for two words
and 14 s for a four-sentence example with 17 words.

R19 · The separate live run used all four calls authorized for this
exercise on 2026-12-20. Only synthetic text was sent. No web, library
or audio was used. The provider reported 1,946 tokens and no cost figure.

| Call | Model | HTTP | Input | Output | Total |
| --- | --- | --- | --- | --- | --- |
| Answer 1 | `gpt-4.1-mini-2025-04-14` | 200 | 207 | 11 | 218 |
| Answer 2 | `gpt-4.1-mini-2025-04-14` | 200 | 207 | 11 | 218 |
| Calibration | `gpt-4.1-2025-04-14` | 200 | 737 | 181 | 918 |
| Evaluation | `gpt-4.1-2025-04-14` | 200 | 486 | 106 | 592 |

The live test **failed** (`build/halo-dev-controls/halo-judge.xml`).
The judge accepted all four correct answers (two mini, two local)
but matched only six of seven calibration controls. It missed an
invented owner and weekday in “Nico confirma el horario el martes.”
An added heuristic checks names, weekdays and numbers. Offline replay
matched 7/7 controls and 4/4 answers. No further live calls were made.
This work excluded CI, real audio and installation. Stable 0.5.0 was
unchanged.

## Here Dev web sources

2026-12-20 · R19. One additional authorized live request used synthetic
text for Montevideo, Uruguay, without audio or library data. HTTP 200,
`gpt-4.1-mini-2025-04-14`, 8,713 input and 291 output tokens (9,004
total). The provider reported no cost figure. The lookup took 2.77 s.
Halo returned one line (25 characters, three words) with eight HTTPS
pages and no direct citation (`sources_only`). Forecast accuracy
remains unverified. One test passed in 4.44 s
(`build/halo-dev-controls/halo-weather-evidence.xml`).

Initial synthetic selections had 6, 3 and 1 failures. Review exposed
nine more. Only synthetic tests ran after the final filter and menu
lifecycle fixes. At `4503d32`, 133 passed and one skipped in 4.44 s.
The expanded selection had 557 passes and two skips in 65.54 s
(`build/halo-dev-controls/halo-web-final.xml`). Both live tests
(weather and judge) require opt-in. Ruff passed on 11 files and mypy
on seven modules. Here Dev restarted on **Testeo** without recording.
No CI run, stable installation change or merge to `main`.

## Here Dev settings and library selection

2026-12-20 · Local `codex/here-dev` since `45efc4a`. Settings started
with 12 failures and four passes. All 16 passed in 3.62 s at `f476c5a`.
Selection started with eight failures, then five failures and one pass.
The focused checks passed 26 tests in 11.41 s. After removing the
preliminary `lexists` check, 19 passed in 9.96 s at `44b6073`, including
Qt with a temporary library, preservation of external files and
cancellation after partial publication. Both changes passed review.

A blocked preview interrupted the first expanded run. One failing
message check was fixed by putting the detail on a separate line.
The final runs overlap by one test. Reports are in `build/halo-dev-controls/`.

| Report | Passed | Skipped | Time |
| --- | --- | --- | --- |
| `library-selection-final2.xml` | 199 | 1 (exclusive host heartbeat) | 106.24 s |
| `library-selection-capture.xml` | 12 | 0 | 7.41 s |

Ruff passed on 16 files and mypy on eight modules. After restarting
Here Dev, the settings buttons and **Testeo** were checked. No real
recordings were exported or deleted. No OpenAI calls, CI run, change
to the stable installation or merge to `main`.

## Here Dev task recall and rain

2026-12-20 · Local `codex/here-dev` since `d5bed8c`. The initial task
recall tests had 24 failures and six passes. Short answers had five
failures and one pass. `7036027` expanded conversational task recall.
`66b6fe4` preserved rain queries and shortened factual answers.
All 49 focused tests passed after distinguishing morning from tomorrow
and the day after tomorrow, and preserving multiline lists without
bullets. Independent review approved local testing. Ruff passed on
seven files and mypy on four modules.

Reports in `build/halo-dev-controls/` cover two separate runs.

| Report | Result | Scope |
| --- | --- | --- |
| `halo-rain.xml` | 457 passed, two skipped in 36.11 s | Offline checks. Live judge and weather checks skipped. |
| `rain-live.xml` | Three passed in 4.65 s | Two synthetic checks and one authorized, billable R19 call before the final period changes. |

The live `rain` check used synthetic text for Montevideo, Uruguay, with
no audio or library data. The lookup took 2.89 s (HTTP 200, 8,832 tokens).
The reply mentioned rain in seven words and 37 characters with one
direct HTTPS citation. Forecast accuracy and microphone behavior remain
unverified. Here Dev restarted on **Testeo** with **Tiempo real** and
**Asistencia** enabled, without recording. Hourly limits, stable 0.5.0
and `main` were unchanged. No CI run.

## Here Dev project recall and live memory

2026-12-20 · Local `codex/here-dev`. Initial checks for project tasks
and the linked file failed nine and four cases respectively. `5d09f95`
combined both sources with current tasks and recognized singular
questions. Independent review approved local testing. Guides followed
in `071bb40`.

Dynamic recall started with 20 failures and five passes. The saved
review module was missing and live memory consent and dispatch checks
failed. At `5f9069d`, independent review by `echo_red` approved the
fixes for distinct actions on the same object, casual speech, restored
interpretations and automatic cards showing historical tasks.

| Report in `build/halo-dev-controls/` | Passed | Skipped | Time | Static checks |
| --- | --- | --- | --- | --- |
| `halo-three-sources-final.xml` | 513 | 2 | 50.18 s | Ruff 8 files, mypy 5 modules |
| `hybrid-confirmed.xml` | 615 | 2 | 60.83 s | Ruff check and format 19 files, mypy 13 modules |

Both runs used synthetic inputs. The live weather and judge checks
were disabled. No network calls, microphone capture or installed build
verification were part of these checks.

## Here Dev question classification

2026-12-20 · Local `codex/here-dev`, `fdaadd9`. Initial checks had 15
failures and three passes. After fixes and independent review, 645 passed
and three skipped in 70.94 s (`build/halo-dev-controls/intent-confirmed.xml`).
Ruff passed on eight files and mypy on six modules. Here Dev restarted
on **Testeo** with **Tiempo real** and **Asistencia** enabled, without recording.

The live provider smoke failed (`build/halo-dev-controls/intent-provider.xml`).
Of three synthetic questions, only the museum question routed to search.
Temperature and task recall returned insufficient answers. After a prompt
change, an isolated fourth call classified temperature in 1.39 s. This
exhausted the four authorized calls, all using synthetic text. No follow-up
web request ran. The web answer and microphone capture remain unverified.

## Here Dev Track 3B

2026-12-20 · Independent adversarial review gave **GO** on
`b558b0122d4f7ed9f08f165adbb301bbcfaff34c`. The focused Windows run on
that revision covered 35 files across Realtime, VAD, assistant, Halo,
dynamic recall, Dev, desktop integration, capture options, logging,
diagnostics and the application controller. With Qt offscreen, synthetic
audio and mocked HTTP transport, pytest reported **825 passed, 3 skipped,
10 warnings in 61.61s (0:01:01)**.

The intent, judge and weather provider smokes were disabled. All warnings
came from deprecated `Path.is_reserved()` calls during context-file tests.
This is Level 2 evidence only. Real microphone capture and live OpenAI
behavior remain uncertified.

## Here Dev microphone calibration and Halo

2026-12-20 · Independent adversarial review gave **GO** on
`cb9cccfcabf6d13167eb761f2b1a9306df60bc77`. The focused Windows regression
on that clean code revision (35 files, Qt offscreen, synthetic audio,
mocked HTTP) returned **901 passed, 3 skipped, 10 warnings in 60.41s (0:01:00)**.
This is **Level 2**. The intent, judge and weather smokes were disabled.
All ten warnings concerned `Path.is_reserved()` in context-file tests.

**Offline calibration.** The reported read-only replay of microphone input
detected 10/10 speech stretches and 284/284 speech packets with zero silent
false triggers. Only aggregate counts are recorded here.

**Separate user-authorized OpenAI checks** reported for `5f303cf` and
`cb9cccf` used synthetic inputs. With `language="es"`, `gpt-live-transcribe`
accurately transcribed Spanish TTS at half level to simulate dual-source
mixing. Three seconds of silence before and after produced no hallucinations.
All **6/6** Halo cases passed. They covered current Montevideo temperature,
hat and UV advice using 90-second context, tomorrow's Meteoblue forecast,
local task routing, silence for `chatter` and a direct answer in Italian.

These checks leave live recording with the user's microphone uncertified.
The user still needs to verify it in Here Dev under **Testeo**.

## Here Dev V2, N1 y N2

2026-12-21 · **Nivel 2** en Windows. V2 recibió **GO** independiente en
`2cfa2b1` y la integración recibió **GO** adversarial independiente en
`2f5c4b80cb48d1b50f17537ee713974676e9c1aa`. Con Qt sin pantalla y clave
sintética, pytest reunió 844 casos en 26 archivos y devolvió
`843 passed, 1 skipped in 170.14s (0:02:50)`. Solo se omitió la prueba
en vivo de clima de `test_halo_weather_smoke.py`.

La selección cubrió captura, recuperación, cambio de dispositivo, niveles,
alertas, interfaz, doble transcripción y memoria. Los casos semánticos y
de conversación V2 están en `test_halo_semantic.py` y
`test_halo_conversation_sim.py`. Se incluyeron también
`test_assistant_local.py` y `test_halo_project_tasks.py`.

En la prueba autorizada de V2 con OpenAI y datos sintéticos, la doble
pasada distinguió hablantes A y B sin alucinaciones en los silencios.
Halo eligió `local_recall` por sinónimo y el consolidador cerró 2/2 tareas
expresadas con sinónimos. La enumeración WASAPI de solo lectura en la PC
detectó 4 micrófonos y 7 salidas loopback. Ambas comprobaciones se
realizaron por separado de pytest.

**Nivel 3 pendiente.** Falta que el usuario grabe con su micrófono en Here
Dev y compruebe el cambio físico de auriculares y salidas reales, los
avisos por canal y la continuidad del audio guardado.

## Here Dev Live Channel V3

2026-12-21 · **GO** adversarial independiente en
`c160934a11dd937bbb26e4e34b2eceb3820481f1`. **Nivel 2** en Windows con
Qt sin pantalla y clave sintética. La regresión de 11 archivos cubrió
dictado, doble pasada, Realtime, VAD, diagnóstico, controlador, Halo,
cambio de dispositivo y alertas. Pytest informó `287 passed in 37.62s`.

En la prueba autorizada con OpenAI, realizada por separado, se usaron
dos señales sintéticas con `gpt-live-transcribe`, micrófono a bajo nivel
a 44,1 kHz y sistema a 48 kHz. Se observaron 23 actualizaciones parciales
palabra por palabra antes de confirmar los turnos, dos frases confirmadas
exactas y cero alucinaciones. Queda pendiente el Nivel 3 con dispositivos
reales del usuario.

## Here Dev M-A y M-B

2026-12-21 · **Nivel 2** en Windows, Qt sin pantalla y clave sintética.
Revisión adversarial independiente con **GO** en
`d3aa7641d5032deb7ad64b7b1ab668e5fdb1dc9a`. La selección de diez archivos
cubrió cupos, diálogo, títulos, hablantes, aportaciones y reproducción,
además de los ajustes de `0fa7836` al aviso de silencio y al selector de
intervalo. Pytest informó `465 passed, 1 skipped in 50.99s`. Se omitió
la prueba de clima con proveedor real.

Otra corrida sobre evidencia web, menú de fuentes, respuestas remotas y
registro de eventos dio `282 passed in 5.64s`. Ambas usaron datos
sintéticos. No se certificaron búsquedas en vivo ni hardware.

## Here 0.6.0

2026-12-21 · El código `0938878c9def28dedbbc764fb8b137d3c7d7cfbf` recibió
**GO** adversarial independiente. Se informaron dos corridas de Nivel 2
por separado, con 650 y 1001 pruebas aprobadas.

Las tres consultas autorizadas con OpenAI pasaron. Se preguntó por el
presidente de EE. UU., por «presidente» con Uruguay configurado en el
campo de ciudad y por el último modelo de OpenAI. En el tercer caso,
el proveedor devolvió «GPT-6.3 Astra» con cinco fuentes verificadas por
Halo. Se registra la respuesta observada en esa fecha. La validación de
enlaces no certifica por sí sola la exactitud del contenido.

En la preparación local de 0.6.0, `uv sync --frozen --dev` y `uv build`
pasaron. El wheel y el paquete fuente llevan la versión 0.6.0. Con Qt
sin pantalla y clave sintética, la selección de siete archivos dio
`246 passed, 1 skipped in 26.40s`. Faltó PowerShell 7 para verificar
la instalación del wheel y el paso de la versión a Inno Setup.
Antes del merge a `main` deben pasar CI en Windows y **Windows package**
en el HEAD del PR. Quedan pendientes el instalador y su prueba local.

## Here 0.7.0

2026-12-25 · **Nivel 2 local** en Windows con Python 3.13.15, Qt sin
pantalla y clave sintética. Los tres bloqueos recibieron **GO**
adversarial independiente tras las correcciones de compactación y citas
sensibles (`20ee364`), credenciales en varios turnos (`6661cf8`) y
privacidad de los diagnósticos (`5e30dd8d4d23b94c961248dbbe15b7828352aca6`).

- `uv version --short --frozen` devolvió `0.7.0`. Pasaron la sincronización
  congelada y `uv build`. Se verificaron los metadatos del wheel y del
  paquete fuente. El wheel se instaló sin modo editable en un entorno
  aislado y pasó `uv pip check` y las pruebas de CLI y escritorio.
- Distribución, Acerca de, registros y tiempos de Halo con PowerShell
  7.4.13 dieron `142 passed, 1 skipped, 4 warnings in 138.76s (0:02:18)`.
  Solo se omitió la comprobación de Qt Multimedia en el bundle nativo
  (`HERE_WINDOWS_BUNDLE`). Los cuatro avisos son de obsolescencia de
  `QApplication.setActiveWindow` en `test_ui_about.py`.
- Los otros 16 archivos de pruebas modificados desde 0.6.0 dieron
  `1220 passed in 86.80s (0:01:26)` en una corrida separada.

Quedan pendientes CI en Windows y **Windows package** en el HEAD del PR
contra `main`. El Nivel 3 requiere que el usuario pruebe la versión con
su micrófono y auriculares reales.

## Here 0.8.0

2026-12-28 · **Nivel 2 local** en Windows. Los dos bloques recibieron
**GO** adversarial independiente. Las corridas previas al cambio de versión
se registran por separado de las pruebas de empaquetado.

- `8f443d1` · 1.492 pruebas aprobadas en la regresión del asistente. El
  interruptor conserva las selecciones. Guardar desactiva los permisos
  retirados `meeting_context` y `live_memory`. El ajuste posterior
  `01eb2c5` compactó las 12 ayudas del formulario a unas cinco líneas
  como máximo. El formulario se probó con temas claro y oscuro.
- `eb32210` · 760 pruebas aprobadas en 30 archivos. El detector cerró el
  turno en 96/96 casos de batidos y ruido de banda estrecha. Las pruebas
  de voz dieron error PCM cero. El dictado del micrófono usa ganancia de hasta 12×,
  limitación suave con `tanh`, reducción `far_field` y una ventana de Hann.
  El piso de ruido por frecuencia y la histéresis preservan el inicio de la
  voz desde la primera muestra y los valles entre sílabas. El movimiento
  espectral y la simetría de las bandas laterales ayudan a distinguir
  voz grave, ruido rosa y ventiladores.
  El sistema mantiene ganancia 1× y umbral 0,003. Un pico de 0,02 ocupa
  aproximadamente el 17 % del medidor. La escala visual no modifica
  `SilenceMonitor`, el WAV ni la diarización final por intervalos.

`uv lock` solo cambió la versión de `here`. Pasaron `uv sync --frozen --dev`
y `uv build`. `uv version --short --frozen` devolvió `0.8.0`. Se verificaron
los metadatos del wheel y del paquete fuente. En un entorno temporal con
las dependencias de `uv.lock`, `uv pip install --no-deps` instaló el wheel
sin modo editable. `uv pip check` validó los 38 paquetes.

Con Python 3.13.15, PowerShell 7.4.13 en el PATH, `QT_QPA_PLATFORM=offscreen`,
`OPENAI_API_KEY=synthetic-test-key` y `HERE_WHEEL_PYTHON` apuntando al
intérprete aislado, esta corrida no hizo llamadas reales a OpenAI.

```powershell
uv run --no-sync pytest tests/test_distribution_smoke.py tests/test_ui_about.py `
  tests/test_assistant_dialog.py tests/test_ui_capture_design.py tests/test_live_feed.py
```

Pytest informó `331 passed, 1 skipped, 4 warnings in 237.60s (0:03:57)`.
Pasaron las pruebas de CLI y escritorio del wheel. Solo se omitió la
comprobación de Qt Multimedia en el paquete nativo (`HERE_WINDOWS_BUNDLE`).
Las cuatro advertencias corresponden a `QApplication.setActiveWindow`
en `test_ui_about.py`. Se eliminó el entorno temporal al terminar.
Con `QT_SCALE_FACTOR=2`, una corrida adicional de `test_assistant_dialog.py`
y `test_ui_capture_design.py` dio `29 passed in 14.42s`.

Quedan pendientes CI en Windows y **Windows package** en el PR contra
`main`. El Nivel 3 requiere la prueba del usuario con hardware real.

## Here 0.8.1

2026-12-28 · **Nivel 2 local** en Windows. La revisión adversarial
independiente dio **GO** en `837638ce8723c98fe1d5981cf443241184ba461e`.
La corrida focalizada previa al cambio de versión tuvo 294 pruebas
aprobadas y 5 omitidas por enlaces simbólicos en Windows. La ampliada
tuvo 527 aprobadas y 6 omitidas. No hubo llamadas reales a OpenAI.

- **Captura dual.** Un hilo dedicado publica `journal.json` con una sola
  actualización pendiente. Los lectores de audio no esperan esa escritura
  en su ciclo de 21,3 ms. La simulación independiente de 4 min 47 s introdujo
  una demora a los 112 s y 100 ms de latencia por publicación. Tras la
  demora hubo cero huecos adicionales y el PCM de cada canal coincidió
  con el esperado.
- **Historial.** Con 2.000 eventos previos, agregar uno requirió una
  validación de Pydantic en vez de 12.006. La comparación distingue tipos
  y rechaza valores no finitos. Con hasta 32 registros de `scheduling_gap`
  por canal, 5.000 huecos quedaron resumidos en 65 eventos (23 KB)
  sin perder los totales por fuente.
- **Recuperación y cancelación.** Las pruebas cubrieron la recuperación
  del PCM tras un cierre abrupto. El auxiliar comunica al proceso padre
  qué temporales proteger. Antes de borrar un temporal huérfano, Here
  verifica la identidad del archivo, el esquema estricto de cada evento
  y la serialización canónica. Conserva archivos ajenos o sustituidos.

`uv lock` solo cambió la versión de `here`. Pasaron `uv sync --frozen --dev`
y `uv build`. `uv version --short --frozen` devolvió `0.8.1`. Se verificaron
los metadatos y los cuatro módulos de captura modificados en el wheel
y el paquete fuente. En un entorno temporal con las dependencias de
`uv.lock`, se instaló el wheel sin modo editable y `uv pip check` validó
los 38 paquetes.

La corrida de release usó Python 3.13.15, PowerShell 7.4.13 en el PATH,
`QT_QPA_PLATFORM=offscreen`, `OPENAI_API_KEY=synthetic-test-key` y
`HERE_WHEEL_PYTHON` apuntando al intérprete aislado.

```powershell
uv run --no-sync pytest tests/test_distribution_smoke.py tests/test_ui_about.py `
  tests/test_capture_journal_latency.py tests/test_capture_checkpoint_contention.py `
  tests/test_capture_durability.py tests/test_isolated_capture.py
```

Pytest informó `173 passed, 1 skipped, 4 warnings in 130.07s (0:02:10)`.
Pasaron las pruebas de CLI y escritorio del wheel. Se eliminó el entorno
temporal. Solo se omitió la comprobación de Qt Multimedia en el paquete
nativo (`HERE_WINDOWS_BUNDLE`). Los cuatro avisos corresponden al uso
de `QApplication.setActiveWindow` en `test_ui_about.py`.

Quedan pendientes la CI de Windows y **Windows package** en el PR contra
`main`. La simulación no certifica la captura en hardware real. Esa prueba
de Nivel 3 sigue pendiente.

## Here 0.8.2

2026-12-29 · **Nivel 2 local** en Windows. La revisión adversarial
independiente dio **GO** en `a81adac35b00475534d607c5ff61124b587d9f3c`.
Pasaron 249 pruebas focalizadas en 15 archivos durante la revisión y
885 de 885 en la corrida amplia de implementación. No hubo llamadas
reales a OpenAI.

- **Dispositivos.** Con el selector cerrado, `ChoiceBox` deja que la rueda
  desplace el contenedor. Los selectores en vivo requieren `activated`
  para cambiar el micrófono o la salida del sistema.
- **Silencio.** Cerrar una tarjeta de Halo conserva las alertas. Descartar
  el aviso flotante de un canal mantiene el aviso de Captura, que escala
  a los 1, 2 y 3 minutos. Descartarlo en Captura silencia ambos avisos
  del canal. Volver a recibir audio, cambiar de dispositivo o iniciar
  una grabación restablece ambos estados.
- **Niveles.** Las colas IPC pasaron de 64 a 512 bloques (unos 5,46 s
  por canal con dos fuentes a 48 kHz). Cada `tick` comunica pico y RMS
  por canal. Here rechaza mediciones inválidas o de dispositivos anteriores
  según la generación del canal. Si la cola se satura y la transcripción
  se difiere, los medidores y las alertas siguen activos.

`uv lock` solo cambió la versión de `here`. Pasaron `uv sync --frozen --dev`
y `uv build`. `uv version --short --frozen` devolvió `0.8.2`. Se verificaron
los metadatos y los diez módulos modificados en el wheel y el paquete
fuente. Se instaló el wheel sin modo editable en un entorno temporal con
las dependencias de `uv.lock`. `uv pip check` validó los 38 paquetes.

La corrida de release usó Python 3.13.15, PowerShell 7.4.13 en el PATH,
`QT_QPA_PLATFORM=offscreen`, `OPENAI_API_KEY=synthetic-test-key` y
`HERE_WHEEL_PYTHON` apuntando al intérprete aislado.

```powershell
uv run --no-sync pytest tests/test_distribution_smoke.py tests/test_ui_about.py `
  tests/test_device_switching_ui.py tests/test_silence_alert.py `
  tests/test_ipc_level_fallback.py tests/test_live_ipc_levels.py tests/test_isolated_capture.py
```

Pytest informó `133 passed, 1 skipped, 4 warnings in 141.80s (0:02:21)`.
Pasaron las pruebas de CLI y escritorio del wheel. Se eliminó el entorno
temporal. Solo se omitió la comprobación de Qt Multimedia en el paquete
nativo (`HERE_WINDOWS_BUNDLE`). Los cuatro avisos corresponden al uso
de `QApplication.setActiveWindow` en `test_ui_about.py`.

Quedan pendientes la CI de Windows y **Windows package** en el PR contra
`main`. Para el Nivel 3 falta certificar la captura, los cambios de
dispositivo y las alertas con hardware real en una máquina limpia.
