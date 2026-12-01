# Estado de here

Actualizado el 2026-12-01. Leé `CLAUDE.md`, este archivo,
`docs/MASTER_PLAN.md` y el SPEC y PLAN del grupo activo. Los rulings y
la evidencia histórica están en [DELIVERY.md](docs/development/DELIVERY.md).

## M5 C en curso · Distribución 1.0.0 y aceptación Windows

El [PR R14 #39](https://github.com/srodriguez-lefebre/here/pull/39) se mergeó
a las 14:41:37 de Montevideo en `ca318d48d06ba57a1b208e3e67ac01fc571892cf`.
Su árbol `d1409df8696e89466fb0ef41f05351833e8bdc63` coincide con el del
head `c03d8c46daace145a153206400dbb36c61859804`, aprobado por
`m5_c_r14_independent_sol`. Se omitió Copilot por ruling 64. La suite completa
conserva el **nivel 1** del producto y pasó 2.340 casos con 106 omisiones en
1.126,62 s. El relevo y su paquete 0.5.0 tienen **nivel 2**.
[CI 46702130550](https://github.com/srodriguez-lefebre/here/actions/runs/46702130550/job/142838246136)
· [Paquete 46702130428](https://github.com/srodriguez-lefebre/here/actions/runs/46702130428/artifacts/15517179647).

El SPEC y PLAN activos son `docs/development/M5_RELEASE_SPEC.md` y
`docs/development/M5_RELEASE_PLAN.md` desde `ca318d4`. Los frentes usan Sol y
worktrees bajo `C:/Users/savar/.codex/worktrees/`.

| Frente y archivo principal | Responsable | Rama y worktree |
| --- | --- | --- |
| Integración, workflow, bump y lockfile | Orquestador | `codex/m5-release`, `m5-release-group/here` |
| T4, RED distribución, probes y Acerca de | Chat `01a22d1d-191a-7481-b7c4-f6ecc89a4ccc` | `codex/m5-release-t4`, `m5-release-t4/here`; fixture `d8eaace` |
| T5, RED R93 en aplicación/Qt y accesibilidad | Chat `01a1af04-e779-7363-be61-c840651b0b18` | `codex/m5-release-t5-settings`, `m5-release-t5-settings/here`; fixture `1903d12` |
| T5, RED de scripts/upgrade_windows.ps1 y backup | Chat `01a1af04-b158-75a2-8933-98783880f3e8` | `codex/m5-release-t5-upgrade`, `m5-release-t5-upgrade/here` |
| Ledger #39, ACCEPTANCE y M5_RELEASE_EVIDENCE | Chat `01a22ec0-e793-7043-ac0e-df2c72e3cfba` | `codex/m5-release-evidence`, `m5-release-evidence/here` |

Los RED se escriben en paralelo. El orquestador concede una sola ventana local
para tests y builds de Windows y serializa migraciones de esquema, `pyproject.toml`,
`uv.lock` y versión. El programa sigue en 0.5.0 en la base del grupo. El
**nivel 3** espera el candidato Windows 1.0.0 y el protocolo en máquina limpia
con el instalador 0.2.0 original. Prueba de dos horas **omitida por ruling 5**.

### RED medidos y GREEN en curso

**Checkpoint de reanudación.** La rama de producto `codex/m5-release`
está subida en `94b33a315e169e80d18f7ab99277fd0352ef2e09` con T4,
el arnés de upgrade, R93, la versión 1.0.0 y los recibos integrados. Su
`STATUS.md` sigue siendo la referencia del frente. El foco R93
`m5-c-r93-green-d7161e8` pasó 20/20 en 41,43 s tras corregir una
carrera en Ajustes. La regresión integrada
`m5-c-integration-regressions-e1e92f5` pasó 192 casos y omitió nueve
por privilegios de symlink en 293,44 s.

Chat A cerró los hallazgos de recuperación y traslados de R93 con
128 pases y seis omisiones por symlinks, **nivel 2**. Chat B corrigió
la herencia de la credencial en el helper de audio. El foco pasó 60
casos y omitió tres por prerrequisitos de wheel o bundle, **nivel 2**.
Chat C dejó el arnés para el control de dotenv instalado R94/R96.
El head exacto recibió GO de `m5_c_r14_independent_sol`.

La variante `variant-94b33a3-bc75be92aea4` pasó en
`m5-release-test-variant/here`, **nivel 2**, con AppId y grupo Inicio
exclusivos. El [PR #40](https://github.com/srodriguez-lefebre/here/pull/40)
está abierto con el GO independiente para ese head. Copilot se omitió
por R64. El
[CI 46718382694](https://github.com/srodriguez-lefebre/here/actions/runs/46718382694/job/142896706178)
pasó 2.408 casos y omitió 106 en 920,59 s de pytest, **niveles 1 y 2**.
Windows verificó ambos volúmenes de exportación, R93, el aislamiento
R19 del helper, el wheel y el sdist 1.0.0.

El workflow Windows publicó el
[artefacto exacto 15524952732](https://github.com/srodriguez-lefebre/here/actions/runs/46718382773/artifacts/15524952732).
Se verificaron los hashes, la procedencia, el inventario de 776 archivos,
el wheel no editable, 110 casos SQLite v2 y el ciclo con AppId estable,
**nivel 2**. El benchmark serial de esa DLL fijada midió 391,23 ms p95.
Los hashes de entrega están en `codex/m5-release-evidence` (`72cf6db`),
para el PR documental de cierre.

El smoke separado `m5-c-provider-text-94b33a3` aprobó con texto
sintético el 2026-12-01, **nivel 3** para el camino de proveedor de
texto. El bloqueo actual del PR #40 es el acceso a una sesión Windows
11 x64 limpia con micrófono y salida de audio activos y cuenta
descartable o checkpoints. Ya se solicitó con el protocolo fijado
`m5-release-p0-prep/clean-windows-94b33a3.md` y los hashes exactos.
Esperan la instalación limpia, la captura, la actualización real
0.2.0 → 1.0.0 y los demás recorridos instalados. La prueba de dos horas
queda **omitida por ruling 5**.

Las corridas de desarrollo dejan JUnit y logs en
`m5-b-windows-foci-20261130`. T5 R93 en `348325a` y `c1e2390` registró tres
fallos causales por frente, aplicación y Qt. Accesibilidad `c7b771d`
registró cuatro fallos de foco visible y ocho pases. El arnés de upgrade
`5255bc3` registró ocho fallos por entrypoint ausente. El control sintético
separado de backup v1 pasó, **nivel 2**. T4 `16fc83b` registró 13 fallos
causales, nueve pases y tres omisiones por prerrequisitos de paquete.

Los tres chats implementan GREEN en sus worktrees separados. El orquestador
implementó la propagación de versión del workflow en `f30e87a`. Verificó el
step real sobre 0.5.0 y aprobó 1/1 con versión sintética 7.8.9, nivel 2.
`m5_c_r14_independent_sol` dio GO acotado a ese workflow. Los scripts de
T4 y el package hospedado de C siguen abiertos. El ledger y la matriz
inicial quedaron integrados en `0371c19`; el chat de evidencia prepara
los recibos de RED sin cerrar filas de 1.0.0.

### T4 integrado y focos de T5

T4 `c43e426` aprobó 21 casos y omitió tres por prerrequisitos de paquete
en 21,93 s. El control del workflow se corrió por separado. `19f5dbc`
integra T4 con los mismos archivos productivos. Su workflow preliminar
0.5.0 de **nivel 2** aprobó ambos smokes del wheel, 110 casos nativos, un
control Qt Multimedia y las seis sondas frozen. El artefacto `15522955307`
tiene SHA-256 `aa3d45f1d2656568e936226fea053a96b37298e8f980fc1283b6552b5d3594c1`.
El recibo `m5-release-p0-prep/preliminary-package-19f5dbc/release-additions.json`
verifica siete archivos, 776 entradas, aviso igual al embarcado, fecha UTC y
procedencia. [Paquete preliminar 46708881414](https://github.com/srodriguez-lefebre/here/actions/runs/46708881414/artifacts/15522955307)

Accesibilidad de cinco pantallas `f5baecb` pasó 12/12 nivel 2. El RED de
Acerca de `a89774c` registró cuatro fallos de foco y un pase. Chat C
corrige `src/ui/about.py` en `codex/m5-release-about-accessibility`.
Chat A conserva R93 y los recibos de backup en sus worktrees. El foco
de base de datos `5d7e0b0` pasó 17 casos y omitió uno por symlink.
Ya se decidió persistir el alcance restrictivo R93 para la recuperación,
sin migración SQL y con lecturas compatibles con los registros anteriores.

El arnés T5 `e11e870` pasó 9/9 con dobles y control de backup v1, nivel 2.
Chat B elimina el paso de aprovisionamiento HKLM a favor del recibo de
cuenta desechable en su directorio de evidencia. Su RED `f6e6021` registró
14 fallos causales, dos omisiones por symlink y nueve deseleccionados.
Faltan los GREEN integrados, el bump único y el candidato 1.0.0.

## Historial del relevo documental de C

El [PR #38](https://github.com/srodriguez-lefebre/here/pull/38) se mergeó
a las 14:14:44 de Montevideo en `b4f07a531ba01068c4e7bececd5f87b4d18060a4`.
Su segundo padre `05ed02bb9679c48f8c20bbb94fbaa2c21aebfc2f` y su árbol
`da6d3fbda9e3e49776654bf01f3e1146de73ae42` coinciden con la revisión
independiente de `m5_b_group_independent_sol`. Copilot omitido por R64.

- **Niveles 1 y 2.** CI Windows exacto 2.340 pasan, 106 omiten en
  1.052,83 s, ambos volúmenes y los casos de Qt corregidos.
  [CI 46697090181](https://github.com/srodriguez-lefebre/here/actions/runs/46697090181/job/142819974905)
- **Nivel 2.** Paquete exacto 0.5.0 auditado. Digest del artefacto
  `ddc05eb163afc3d78e78ec5fa048798b3c73146c330795e993319294e390d17a`.
  Benchmark `m5-b-native-timing-05ed02b` con su DLL, 365,214430 ms p95 y
  8,8512 ms de heartbeat máximo.
  [Paquete 46697090102](https://github.com/srodriguez-lefebre/here/actions/runs/46697090102/artifacts/15514663107)

El relevo R14 está abierto en el [PR #39](https://github.com/srodriguez-lefebre/here/pull/39),
`codex/m5-release-handoff`, worktree `m5-release-handoff/here` sobre `b4f07a5`.
`m5_c_r14_independent_sol` dio GO sobre `c03d8c46daace145a153206400dbb36c61859804`,
árbol `d1409df8696e89466fb0ef41f05351833e8bdc63`. Incluye SPEC/PLAN de C
`6af68e9`, cierre de B `91ef2fc` y ledger `7587564`, todos publicados en
sus ramas de preparación. Los 20 criterios y los archivos de ejecución
son idénticos a la base. Quedan sus dos gates y el merge guardado.
[CI 46702130550](https://github.com/srodriguez-lefebre/here/actions/runs/46702130550)
· [Paquete 46702130428](https://github.com/srodriguez-lefebre/here/actions/runs/46702130428).

| Preparación antes del merge R14 | Responsable | Rama o evidencia |
| --- | --- | --- |
| Fixture sintético R93 | Chat A, Sol | `codex/m5-c-r93-fixtures`, worktree homónimo sobre `b4f07a5` |
| Referencia de backup v1 separado del upgrade original | Chat B, Sol | `m5-release-p0-prep/upgrade-backup-fixture.md` |
| Fixture de versión de distribución | Chat C, Sol | `codex/m5-c-package-fixtures`, worktree homónimo si necesita escritura |
| Índice de los 20 criterios | Chat de borrado nativo, Sol | `m5-release-p0-prep/acceptance-matrix-source-index.md` |

La implementación de C empieza con el merge de #39. Los briefs están en
`m5-release-p0-prep/dispatch-briefs.md`.
La instalación limpia y el upgrade original requieren nivel 3. La prueba
de dos horas continúa **omitida por ruling 5**.

## Historial del PR de M5 B

El [PR #38](https://github.com/srodriguez-lefebre/here/pull/38) está abierto
contra `main` en `05ed02bb9679c48f8c20bbb94fbaa2c21aebfc2f`, rama
`codex/m5-portability-group`, worktree `m5-portability-group/here`. La
revisión independiente de `m5_b_group_independent_sol` dio GO sobre ese
head y el árbol `da6d3fbda9e3e49776654bf01f3e1146de73ae42`. Copilot se
omite por ruling 64. El orquestador conserva la verificación de los checks
y el merge guardado.

**Nivel 2 local.** El canario de borrado pasó en `e93e173` con el fixture
temporal acotado, conservando sus comprobaciones. El wheel no editable pasó
2/2 en `m5-b-wheel-dbd04df-01`, con los mismos archivos de ejecución y tests
del PR. La medición `m5-b-native-timing-13db9a8` registró 401,304610 ms p95
y 8,4857 ms de intervalo máximo en el heartbeat de Qt. Quedan el nivel 1
en la suite hospedada y el nivel 2 del paquete sobre el head corregido.
La instalación limpia y el upgrade real siguen pendientes para el nivel 3
de C.
[CI 46697090181](https://github.com/srodriguez-lefebre/here/actions/runs/46697090181)
· [Paquete 46697090102](https://github.com/srodriguez-lefebre/here/actions/runs/46697090102).

| Frente y límites | Responsable | Rama y worktree bajo `C:/Users/savar/.codex/worktrees/` |
| --- | --- | --- |
| Gates #38 y estado | Orquestador | `codex/m5-portability-group`, `m5-portability-group/here` |
| Contrato R14 de C, SPEC y PLAN de release | Chat `01a22d1d-191a-7481-b7c4-f6ecc89a4ccc`, Sol | `codex/m5-release-prep`, worktree homónimo, `5dfa403` publicado |
| Cierre del PLAN de B y criterios 10–12 | Chat `01a1af04-b158-75a2-8933-98783880f3e8`, Sol | `codex/m5-b-closeout-prep`, worktree homónimo, `45056a4` |
| Evidencia de B, DELIVERY y ACCEPTANCE | Chat `01a22ec0-e793-7043-ac0e-df2c72e3cfba`, Sol | `codex/m5-b-closeout-ledger`, worktree homónimo, `45056a4` |
| Preparación de archivos y roles T4/T5, solo lectura | Chat `01a1af04-e779-7363-be61-c840651b0b18`, Sol | `m5-c-entrypoint-preflight/here` separado en `45056a4` si lo necesita |

Las tareas de implementación de C esperan el merge de B y el relevo R14.
La prueba de dos horas sigue **omitida por ruling 5**.

### Corrección previa al merge de #38

El paquete Windows en `45056a4` pasó, **nivel 2**. Se descargó el artefacto
`15511227310` y se cotejó su digest
`272c2f18320dfd52e9da5910abcfdd94c722977a9a2a27c48418aac876bebc29`.
El recibo `hosted-package-45056a4/artifact-verification.json` verifica seis
archivos, 776 entradas, 110 pruebas de búsqueda nativa y seis smokes frozen.
El CI `46688432348` pasó la exportación en el mismo volumen y en otro,
ambos **nivel 2**. Registró 2.320 pases, 104 omisiones y cuatro fallos de
nombres accesibles en Biblioteca y Detalle antes de cancelarse al 99 %
durante el primer caso de arranque minimizado. El nivel 1 sigue pendiente.
El foco local `m5-b-ci-qt-red-45056a4` reprodujo los cuatro fallos y aprobó
los 11 casos de bandeja. `m5-b-ci-ui-order-45056a4` amplía el diagnóstico
con las pruebas Qt ordenadas.

Chat B (`01a1af04-b158-75a2-8933-98783880f3e8`) corrige `src/ui/library.py`
en `codex/m5-b-qt-accessible-names`, worktree homónimo sobre `45056a4`.
Chat A (`01a1af04-e779-7363-be61-c840651b0b18`) investiga la prueba de inicio
en modo lectura. El contrato C ya está publicado en `d3f4f0a`. Se integrará
en `codex/m5-release-handoff`, `m5-release-handoff/here`, después del merge
de B. Las dos casillas del PLAN de B que exigen la suite completa quedan
abiertas en `aa758fe`, `codex/m5-b-closeout-prep`.

La secuencia local `m5-b-ci-ui-order-45056a4` reprodujo el bloqueo: la traza
quedó en `gui.py:98`, en el bucle nativo que el fixture debía sustituir.
Chat A corrigió solo `tests/test_ui_tray.py` en `f09d16a`, rama
`codex/m5-b-tray-event-loop-fixture`, worktree homónimo. Los nombres de
controles portables quedaron en `27668e7`, con 28 pases en 10,39 s.
El orquestador integró ambos cambios en `ce9f3c2`. La repetición ordenada
`m5-b-ci-ui-order-green-ce9f3c2` pasó 201 casos, incluido el arranque
residente, y omitió el benchmark opt-in en 82,67 s, **nivel 2**. El revisor
dio GO sobre el head exacto. El ledger previo de Chat D está publicado en
`61e14c0`, `codex/m5-b-closeout-ledger`, worktree homónimo.

En `ce9f3c2`, el paquete `46693767577` y los dos smokes del wheel de
`m5-b-wheel-ce9f3c2-01` pasaron, **nivel 2**. Se cotejó el digest del
artefacto `15512242541` con la descarga y se verificaron sus seis archivos,
776 entradas del inventario, 110 casos nativos y seis smokes frozen. En el
segundo CI `46693767630` pasaron ambos volúmenes y las cuatro variantes de
arranque minimizado. Terminó con 2.339 pases, 106 omisiones y un fallo de
activación del botón de cita del historial portable en 733,29 s.

El orquestador reprodujo ese fallo con `QT_SCALE_FACTOR=1.25` tras los
cuatro casos de reproducción precedentes, en
`m5-b-ci-history-scale-probe-ce9f3c2` (4 pases, 1 fallo, 5,75 s). Chat B
tiene asignado solo `tests/test_ui_portable_history.py`, rama y worktree
`m5-b-qt-history-activation`, base `ce9f3c2`. Corregirá la interacción
offscreen y preservará la comprobación de la cita exacta. Sigue abierto
el gate de suite completa, el merge de B y el despacho de C por R14.

Chat B entregó `05ed02b` con la activación del botón visible y habilitado
con Espacio. No cambia la producción. La misma secuencia pasó 5/5 a
escala 1,25 y a escala estándar, **nivel 2**. Los controles antiguos
aislado a escala 1,25 y ordenado a escala estándar también pasaron.
El revisor dio GO sobre `05ed02b` y ambos checks Windows se reiniciaron.
Los briefs de C y la preparación de roles quedan en
`m5-release-p0-prep/dispatch-briefs.md`. T4, T5 y evidencia esperan el
SHA del handoff R14.

### Arranque de M5 B, 1 de diciembre

El [PR documental #37](https://github.com/srodriguez-lefebre/here/pull/37)
se mergeó a las 12:29:45 de Montevideo como
`9f0cfd898000a278b6ceb90cbee49d70a1032362`. Su árbol coincide con el
head `e3cb5d955f79ef3519115e1831aa03e248968ad6` aprobado por
`m5_b_handoff_independent_sol`. Copilot se omite por ruling 64.
**Nivel 2** para el contrato. Windows pasó 2.140 casos y omitió 106 en
650,41 s. Paquete Windows con artefacto 15505370909.
[CI 46677339433](https://github.com/srodriguez-lefebre/here/actions/runs/46677339433)
· [Paquete 46677339320](https://github.com/srodriguez-lefebre/here/actions/runs/46677339320/artifacts/15505370909).

M5 B partió del merge de #37 en `codex/m5-portability-group`, worktree
`m5-portability-group/here`. El merge `9c351fc` conserva el producto de
`cf1e599` junto a A. La base común `ad820c7ba7956ae66b3a4002767925540007f8b0`
suma los fixtures y controles existentes. Ruff, formato y diff de integración
pasaron. El nivel 2 integrado espera la corrida de compatibilidad.
El orquestador conserva los archivos productivos compartidos.

| Frente | Responsable y archivo | Rama o worktree bajo `C:/Users/savar/.codex/worktrees/` |
| --- | --- | --- |
| Compatibilidad A+B | Chat B `01a1af04-b158-75a2-8933-98783880f3e8`. Primer foco, con la ventana local Windows. | `m5-b-integrated-baseline-verification/here`, detached en `ad820c7`. |
| RED admisión | `m5_b_admission_red_sol`, `tests/test_m5_portability_root_admission.py`. | `codex/m5-b-portability-admission-red`, worktree homónimo. |
| RED traslado y exportes | `m5_b_relocation_exports_red_sol`, `tests/test_m5_portability_relocation_exports.py`. | `codex/m5-b-relocation-exports-red`, worktree homónimo. |
| RED traslado y citas | `m5_b_relocation_citations_red_sol`, `tests/test_m5_portability_relocation_citations.py`. | `codex/m5-b-relocation-citations-red`, worktree homónimo. |
| Ledger de #37 | Chat de borrado nativo `01a22ec0-e793-7043-ac0e-df2c72e3cfba`, DELIVERY y ACCEPTANCE. | `codex/m5-b-handoff-merge-ledger`, worktree homónimo. |

Los RED comparten base y se escriben en paralelo. Sus corridas Windows
van en serie después del foco de Chat B. C conserva el plan preparado
en `812a945` y espera el cierre de B.

### Integración de los cruces A+B

En `ad820c7` la compatibilidad pasó 14/14, nivel 2. El primer canario de
privacidad pasó y el de borrado se detuvo en el traslado por el audio
omitido. El RED común `713f69a` registró 16 fallos y dos controles. La
sonda encontró errores de E/S con el prefijo temporal largo, en archivos
sintéticos de hasta 277 caracteres. El RED corto del mismo commit registró
15 fallos causales y tres controles, incluidos los dos de CLI.

El integrado `064f528312d4f605843dc81e476a4501b511fa31` pasó **27 casos y
omitió uno**, nivel 2, en `m5-b-ab-green-064f528` (77,45 s). Pasaron las
citas activas y antiguas, la reconstrucción, la custodia mixta y ambos
canarios. El segundo volumen sigue sin medición local. `357b2ec` obtuvo
25 pases y una omisión por privilegio de symlink, y `8e31a18` obtuvo 11/11
en admisión y 3/3 regresiones Qt. `87ab5c4` permitió el audio omitido
verificado. El canario pasó tras componer su reimport con el dueño
explícito de sesiones, en `be62c72`. Los recibos están en
`m5-b-windows-foci-20261130`.

- `m5_b_static_green_sol` corrige seis diagnósticos nuevos de mypy y
  tres archivos de tests con formato pendiente en `codex/m5-b-static-quality`,
  worktree homónimo, base `064f528`. El orquestador revalida tipos.
- `m5_b_integrated_evidence_sol` tiene DELIVERY y ACCEPTANCE en
  `codex/m5-b-integrated-evidence`, worktree homónimo, base `064f528`.
  Integra el ledger `90e9909` y los recibos medidos.
- Chat de borrado nativo revisa README y ARCHITECTURE en
  `codex/m5-b-integrated-product-docs`, worktree homónimo. Chat B coteja
  la cobertura de las 14 casillas y sus próximos focos.

### Revisión final en preparación

`ba9959f` corrigió el tipado y formato con GO independiente. Mypy volvió a
82 errores anteriores y 33 notas, sin diagnósticos nuevos respecto de
`b5e95da`. La primera medición nativa `m5-b-native-timing-ba9959f` registró
389,525345 ms p95 (5+40 consultas, 1.000 reuniones y 100.000 segmentos) y
15,6115 ms de heartbeat máximo, nivel 2. El foco ampliado
`m5-b-regressions-c4f40d5` pasó 75/75 en 109,02 s. Incluye los controles
de temporales presentes y reconstrucción con reimportación R92, cuyos
focos separados `f067396` y `1e423de` pasaron 4/4 cada uno.

`m5_b_group_independent_sol` encontró un enlace nativo que podía darse por
válido con el recibo del dueño portable solamente. El RED `31718e5`
reprodujo la reproducción sin recibo nativo al final del escenario mixto.
Su corrección `12d986b` comprueba el enlace en el recibo de la propia
revisión citada. El revisor aprobó `13db9a8`. En esa fuente, las cuatro
pruebas de citas y las 11 de admisión pasaron usando el prefijo temporal
largo. El foco `m5-b-final-green-13db9a8` registró 27 aprobadas, una
omitida por volumen y un fallo del canario de borrado al preparar el
sello portable. Chat B acorta solo el directorio temporal de ese fixture
en `codex/m5-b-delete-canary-short-path`, worktree homónimo.

El grupo `codex/m5-portability-group` integra fuente y docs en `ffdb648`.
El orquestador conserva la ventana local para tipos y rendimiento en
`13db9a8`. Quedan el foco final, revisión del SHA del PR, suite completa,
CI, paquete y merge. Chat C ajustó su preparación documental a R99/R100
en `5dfa403`, rama `codex/m5-release-prep` y worktree homónimo.

### Merge de A y relevo a B, 1 de diciembre

El [PR #36](https://github.com/srodriguez-lefebre/here/pull/36) se mergeó
a las 12:11:31 de Montevideo como `a417059dcd5075536da431df76a8d9f3d6b03e9a`.
Su árbol coincide con el de `4565d628779f0d7ac879de2314087e0931ffb2a5`,
aprobado por `m5_a_hosted_independent_sol`. Copilot se omitió por ruling 64.

- **Niveles 1 y 2.** La suite completa Windows offscreen aprobó 2.140 casos
  y omitió 106 en 666,30 s. El intento local quedó interrumpido al 39 %,
  salida 1073807364 y sin JUnit. El foco separado `m5-a-wheel-4565d62-01`
  aprobó las dos entradas del wheel no editable. [CI 46666741965](https://github.com/srodriguez-lefebre/here/actions/runs/46666741965)
- **Nivel 2.** Windows verificó SQLite v2, Qt Multimedia, Inicio, AppId estable,
  bloqueo del reemplazo activo, cierre en reposo, reinstalación y desinstalación.
  El canario sintético se conservó. [Paquete 46666742024](https://github.com/srodriguez-lefebre/here/actions/runs/46666742024/artifacts/15498586210)
- **Nivel 3.** La instalación limpia y la actualización real 0.2.0 → 1.0.0
  siguen para M5 C. La prueba de dos horas queda **omitida por ruling 5**.

El [PR documental #37](https://github.com/srodriguez-lefebre/here/pull/37) de R14
está abierto en `codex/m5-portability-handoff`, worktree
`m5-portability-handoff/here`, con base `a417059` y head
`e3cb5d955f79ef3519115e1831aa03e248968ad6`.
`m5_b_handoff_independent_sol` aprobó ese SHA. Ancla el SPEC y PLAN de
portabilidad y agrega los planes de cierre de A de Chat A en `bbceabf`
y el ledger de `m5_a_merge_ledger_sol` en `3b56527`.
[CI 46677339433](https://github.com/srodriguez-lefebre/here/actions/runs/46677339433)
y [paquete 46677339320](https://github.com/srodriguez-lefebre/here/actions/runs/46677339320)
corren en ese commit.

La integración A+B espera el merge de #37. B mantiene `cf1e599` como
base de producto y su chat preparó los tres frentes de pruebas en
`m5-b-windows-foci-20261130/m5-b-ab-red-brief-a417059-cf1e599.md`.
La vista previa de la combinación señala `memory/service.py`,
`ui/contract.py`, `ui/library.py` y el PLAN de portabilidad. El
orquestador integra los archivos compartidos y conserva el PLAN aceptado
en #37. Los tests RED se asignan después del handoff. La ventana Windows
local está libre.

### Correcciones de A después de reanudar el 1 de diciembre

El orquestador retomó desde `2280f9d` con el PR #36 abierto en `8387ea7`.
Los dos fallos hospedados se investigan en paralelo. Las corridas Windows
locales van en serie. Los chats y subagentes usan GPT-6.2 Sol.

| Frente | Responsable y alcance | Rama y worktree bajo `C:/Users/savar/.codex/worktrees/` |
| --- | --- | --- |
| M5 A T1 · destino inválido | `m5_a_windows_destination_red_sol` entregó `661ed74`. El orquestador midió el fallo y corrigió la clasificación en `58d9bf6`. Nivel 2 en el foco final con 22 aprobadas y una omitida por permisos de symlink. | `codex/m5-a-hosted-destination-red` en `m5-a-hosted-destination-red-cli/here`, y `codex/m5-a-hosted-destination-green` en el worktree homónimo. |
| M5 A T2 · cierre instalado | Chat A `01a1af04-e779-7363-be61-c840651b0b18` reprodujo el efecto del diálogo inicial en el portable exacto de `8387ea7`. `8276dcc` aísla el perfil del smoke e inicia con preferencias sintéticas. Nivel 2 con 38 aprobadas y tres omisiones opt-in. | `codex/m5-a-hosted-idle-exit-red` y `codex/m5-a-hosted-idle-exit-green` en `m5-a-hosted-idle-exit/red/here` y `m5-a-hosted-idle-exit/green/here`. |
| M5 A · evidencia | `m5_a_windows_failures_docs_sol` entregó el registro `ab01a82`, con ambos fallos hospedados y ambos focos. | `codex/m5-a-hosted-failure-evidence`, worktree homónimo, base `8387ea7`. |
| M5 B · volúmenes | Chat B `01a1af04-b158-75a2-8933-98783880f3e8` completó la revisión y ejecutó el foco `m5-b-export-volumes-bb8f5dd`. Pasó el mismo volumen y quedó omitido el segundo por falta de otro volumen temporal autorizado, nivel 2 parcial. | `codex/m5-b-export-volumes`, worktree homónimo, `bb8f5dd`. |
| M5 C · evidencia de instalación | Chat C `01a22d1d-191a-7481-b7c4-f6ecc89a4ccc` comprueba el protocolo y el kit sintético. | `codex/m5-release-prep`, worktree homónimo, `812a945`. El producto espera A y B. |

El orquestador publicó en el PR #36 el head
`4565d628779f0d7ac879de2314087e0931ffb2a5`, árbol `a976ab8b`.
`m5_a_hosted_independent_sol` aprobó el commit exacto. Ruff y formato
pasaron para los 79 archivos Python modificados y PowerShell verificó la
sintaxis del smoke. El orquestador tiene la ventana Windows y corre
`m5-a-full-4565d62-01` en `codex/m5-t2-integration`, worktree homónimo.
Antes de reiniciar una suite, consultar el recibo y log bajo
`m5-settings-20261130-01/m5-a-full-4565d62-01/`.
[CI 46666741965](https://github.com/srodriguez-lefebre/here/actions/runs/46666741965)
y [paquete 46666742024](https://github.com/srodriguez-lefebre/here/actions/runs/46666742024)
corren en el mismo head. No se ha mergeado.

El chat de borrado nativo `01a22ec0-e793-7043-ac0e-df2c72e3cfba` publicó
el fixture de destino ocupado `7881dc0` en `codex/m5-b-relocation-destination-fixture`,
worktree homónimo. Su revisión es estática. La ejecución queda para A+B.

### Punto guardado en la pausa del 30 de noviembre

El [PR #36 de M5 A](https://github.com/srodriguez-lefebre/here/pull/36)
queda abierto sobre `main` en `b5e95da`. Su head es
`8387ea77070f6a8c8b65c1ff9416b85d9e16f005`, rama `codex/m5-settings`,
worktree `m5-settings-group/here`. La revisión independiente aprobó ese commit
y su árbol `7653abc6`. Copilot se omite por ruling 64.

**Nivel 1.** La suite local `m5-a-full-8387ea7-01` terminó en ese head con
2.123 aprobadas, 121 omitidas y cero fallos o errores en 1.030,822 s de
JUnit. Pasaron las dos entradas del wheel instalado. JUnit SHA-256
`e1cbae7fabdca7a5f06f9c86da03b6981fefea97b6c20bdb719bba70170eff11`.
El recibo local está en `m5-settings-20261130-01/m5-a-full-8387ea7-01/`.
Ruff y formato pasaron para los 79 archivos Python modificados. Mypy añadió
cero diagnósticos frente a `b5e95da`.

**Nivel 2.** El foco local de `4b43349` pasó 94 casos y omitió uno por
privilegio de symlink. En el head del PR, Windows CI registró 2.137 aprobadas,
106 omitidas y un fallo. En el caso `alias` de
`test_unsafe_destination_is_rejected_before_staging`, el resultado fue
`failed` y el test esperaba `blocked`. El workflow de paquete falló en la
verificación de instalación con AppId estable. El smoke no confirmó la
salida de la GUI inactiva mediante `CloseMainWindow` y su espera de hasta
diez segundos. El recibo no identifica cuál de esas dos comprobaciones falló.
[CI de Windows](https://github.com/srodriguez-lefebre/here/actions/runs/46552462176/job/142319054404)
· [Paquete de Windows](https://github.com/srodriguez-lefebre/here/actions/runs/46552462154/job/142319053949).

**Nivel 3.** La instalación limpia y la actualización sobre el 0.2.0 real
siguen pendientes para M5 C. La prueba de dos horas queda **omitida por ruling 5**.

Al pausar quedaron los cuatro chats inactivos y la ventana Windows libre.
El cierre de A depende de verificar el nuevo head con revisión independiente,
CI y paquete antes del merge. Después corresponde anclar el PR documental de B
al merge real de A.

| Frente pausado | Rama y worktree bajo `C:/Users/savar/.codex/worktrees/` | Último trabajo y paso pendiente |
| --- | --- | --- |
| Chat A · cierre de Ajustes | `codex/m5-a-plan-closeout`, `m5-a-plan-closeout/here` | `37bf95b` contiene el cierre documental preparado. Completar los recibos cuando A se integre. |
| Chat B · exportación por volumen | `codex/m5-b-export-volumes`, `m5-b-export-volumes/here` | `bb8f5dd` guarda dos controles sobre `cf1e599`. Ruff y diff pasaron. Pytest y la revisión independiente están pendientes. Este equipo tiene un solo volumen temporal autorizado. |
| Chat C · release | `codex/m5-release-prep`, `m5-release-prep/here` | `812a945` guarda el protocolo y la preparación documental. Ejecutar sobre el paquete 1.0.0 cuando llegue M5 C. |
| Chat de borrado nativo · portabilidad | `codex/m5-b-portability-product-docs` y `codex/m5-b-worker-cleanup-fixture`, worktrees homónimos | Documentación de B en `d653661` y fixture sintético en `db9a8d0`. La corrida del fixture requiere A+B. |

El contrato de B está en `324bffb`. El producto de B está en `cf1e599`,
con 28/28 en el foco Windows de adaptadores. El detalle de los tres archivos
con conflictos al combinarlo con A está en
`m5-b-windows-foci-20261130/m5-b-conflict-preservation-8387ea7-cf1e599.md`.

### Historial previo a esta pausa

| Responsable | Rama y worktree | Trabajo abierto y evidencia |
| --- | --- | --- |
| Chat A `01a1af04-e779-7363-be61-c840651b0b18` | `codex/m5-t2-integration`, `m5-t2-integration/here`. Para ubicación, `codex/m5-settings-move-location-red` y `-green`, worktrees homónimos | El selector reprodujo seis fallos en `8105bfd`. El primer candidato pasó 8/9 por la pérdida del widget padre en el fixture. Con ese fixture corregido, `9079a9e` pasó 9/9, nivel 2. El archivo Qt pasó a R95. |
| Chat B `01a1af04-b158-75a2-8933-98783880f3e8` | `codex/m5-a-mode-preference-red` y `-green`, worktrees homónimos. Los fixtures de B viven en `codex/m5-privacy-canary-fixture` y `codex/m5-selected-delete-canary-fixture` | Preguntar y Extraer aprobaron 9/9 casos y 14/14 regresiones Qt en `2e9077d`, nivel 2, con revisión independiente. Los canarios de B `c7c5c22` y `accab21` esperan A+B. Contrato B preparado en `d4d8850`; R95 queda local. |
| Chat C `01a22d1d-191a-7481-b7c4-f6ecc89a4ccc` | `codex/m5-a-cli-diagnostic-feedback` y `-red`, worktrees homónimos. Kit de release en `codex/m5-release-prep` | El RED `c72819a` reprodujo cinco diagnósticos ausentes. El GREEN `2328acc` pasó 23/23 con sink real y entradas sintéticas, nivel 2. El protocolo de máquina limpia `8ae1ee5` incluye los originales de captura y sus controles por generación. |
| Chat de borrado nativo `01a22ec0-e793-7043-ac0e-df2c72e3cfba` | `codex/m5-a-native-delete-red`, `-green`, `-qt` y `-focus`, en sus worktrees separados | `46a5669` reprodujo cuatro fallos y preservó el importado de control. `86b65c6` reprodujo el aviso sin identificación de la copia pendiente. En `e4f4e83` pasaron 54 casos y se omitió uno por permisos de symlink, nivel 2. |
| Orquestador, autor RED `m5_env_red_sol` | `codex/m5-a-r94-red` y `-green`, worktrees homónimos | Los RED `5e41e2f`, `b5f7693` y `dae53e0` reprodujeron las selecciones incorrectas. `558dae0` pasó 58/58 en 21,935 s de JUnit, revisión GO y nivel 2 de fuente Windows con modo frozen simulado. |

Las corridas RED documentan defectos reproducidos. La revisión independiente
de grupo `61571b9` pidió cinco correcciones. El nuevo foco, el full definitivo,
la nueva revisión y CI/paquete Windows corresponden al head que las reúna.
R94 regula dotenv al pasar de desarrollo a instalado. R96 usa el `.env` de
usuario para la ruta histórica sin procedencia verificable. El arranque deja
intactos los ajustes y evita inspeccionar la biblioteca anterior. `HERE_ENV_FILE`
conserva prioridad. R95 regula la reunión seleccionada y conserva las carpetas
importadas y los archivos ajenos. La prueba en máquina limpia sigue para el
artefacto de M5 C.

La segunda revisión independiente, en `76bcb04`, encontró dos casos del
ciclo de recuperación que requieren trabajo. El chat de borrado nativo, en
`codex/m5-a-native-retry-red` y `-green` con worktrees homónimos,
reprodujo en `567b298` que el reintento fallido sobre una revisión parcial
renueva los originales y deja el borrado pendiente con su huella anterior.
El chat C investiga la pertenencia de una captura interrumpida y recuperada
después de reiniciar, también si el catálogo estuvo ocupado al comenzar.
Tiene `tests/test_native_originals_after_recovery.py` y `src/application/recovery.py`
en `codex/m5-a-recovered-originals-red` y `-green`. El chat de borrado conserva
`processing.py` y `memory/service.py` hasta el relevo entre ambos. El full
espera esa integración. En `7402299`, Ruff y formato pasaron para los 70
archivos Python modificados. La comparación de mypy sobre la misma fuente
de producto, en `76bcb04`, retiró dos errores anteriores y añadió cero.

En el reintento de solo estado, `8983b40` reprodujo cuatro fallos y pasó el
control importado. El candidato `c431b02` recibió revisión independiente y
está en verificación Windows. En recuperación después de un reinicio, la
corrida `t1-r95-recovered-originals-red-bc1b6d3` terminó con dos errores al
preparar el catálogo sintético. No llegó a comprobar el comportamiento. El
autor de tests corrigió el fixture en `493ef6c` y agregó el caso de final
normal tras contención en `6ec2cea`.
Codex interrumpió el turno del chat C con una alerta automática. El
orquestador retoma el flujo de recuperación en un worktree propio después
del relevo de `processing.py` y `memory/service.py` por el chat de borrado.

El chat de borrado devolvió los archivos y Windows con `c431b02` aprobado
por revisión independiente y 56/56 en el foco sintético, nivel 2. El
orquestador integró ese candidato en `codex/m5-a-managed-recovery-fix`,
worktree `m5-a-managed-recovery-fix/here`. La corrida de `6ec2cea` alcanzó
las tres aserciones de borrado y reprodujo los tres fallos. `a3ea9c3`
pasó los 26 casos de recuperación y regresión, nivel 2. La indisponibilidad
de SQLite durante la creación de la carpeta reprodujo un fallo en `230a82c`
y dos en `6544671` al incluir el reinicio. En `793ddb2` pasaron 45 casos y
se omitió uno por permisos de symlink en 225,098 s de JUnit, nivel 2. Ruff
y formato pasaron en sus 74 archivos Python modificados y mypy añadió cero
diagnósticos respecto de `b5e95da`. `m5_capture_offline_red_sol` escribió
el test de contención en `codex/m5-a-capture-unavailable-test`, worktree homónimo.

La revisión en `793ddb2` pidió cubrir el caso del dispositivo que guardó
muestras antes de fallar, sin llegar a devolver el handle al controlador.
El chat de borrado tiene `codex/m5-a-native-start-failure-red` y `-green`,
worktrees homónimos. En `b8c7395`, Ajustes informó completado mientras el WAV
seguía presente, con y sin traslado. Pasaron los controles de cancelación y
conservación del importado. La corrección `e395b30` pasó 18/18 con revisión
independiente. El integrado `da38ca0` pasó Ruff y formato en sus 77 archivos
Python modificados, sin diagnósticos nuevos en mypy. La revisión de grupo
aprobó la fuente y confirmó el head `38a987f` con el ledger actualizado.
La primera corrida `m5-a-full-38a987f` construyó el wheel y terminó antes
de pytest por un error de parámetros de PowerShell. La corrida nueva en el
mismo head es `m5-a-full-38a987f-02`, en `m5-settings-20261130-01`. Para
reanudar, consultar antes su `pytest.log` y `receipt.json`. El orquestador
tiene la ventana Windows para la suite. El JUnit de `m5-a-full-38a987f-02`
registró 2.118 aprobadas, dos fallos de Ajustes y 121 omisiones en 1.204,857 s.
Los dos smokes del wheel pasaron. Ambos traslados activaron su destino. Los
dos tests pasaron aislados y fallaron después de un solo test anterior de
salida Qt. El test fortalecido `ec9c080` exige que el escritorio anterior se
retire por sí mismo. Su worktree es `m5-a-qt-cutover-exit-red/here` y el del
arreglo es `m5-a-qt-exit-spies-green/here`, con ramas `codex/` homónimas.
El orquestador integra y `m5_settings_group_review_sol` revisa. El recibo del
full fallido se documentó en `84b55c4`. El nivel 1 del grupo sigue abierto.

B completó el mapa estático de 14 casillas del plan. El foco de `c0423a8`
pasó los cuatro casos en 11,542 s de JUnit, nivel 2 de B antes de integrar A.
En los seis casos de presentación `de5e131` reprodujo cuatro fallos. El
chat A verificó el arreglo `cf1e599` con 28/28, nivel 2. El chat de borrado preparó el README y la arquitectura de B en
`d653661`, rama `codex/m5-b-portability-product-docs`, worktree homónimo.
El contrato de B `324bffb` espera el merge real de A. C publicó el protocolo
R94/R96, el recorrido separado para «Borrar mis datos» y la verificación del
mismo instalador, ZIP y avisos desde la aceptación hasta la entrega en
`812a945`. Su revisión es documental. La prueba del paquete instalado queda en C.

| Preparación concurrente durante la suite de A | Rama y worktree bajo `C:/Users/savar/.codex/worktrees/` | Relevo |
| --- | --- | --- |
| Chat B · respuestas portables | `codex/m5-b-answers-contract-controls-red`, `m5-b-answers-contract-controls-red/here` | `c0423a8` sobre `e8d4ed5`, cuatro controles aprobados en Windows. |
| Chat B · historial nativo y portable | `codex/m5-b-native-portable-retry-fixture`, `m5-b-native-portable-retry-fixture/here` | Fixture sintético `a9ef4fd` sobre `38a987f`. Revisión estática aprobada. La verificación del traslado y borrado mixtos requiere A+B. |
| Chat A · respuesta parcial de importación | `codex/m5-b-partial-answer-adapters-red` y `-green`, worktrees homónimos | `cf1e599` revisado y medido, listo para integrar en B. El chat prepara ahora el cierre del PLAN de A en `codex/m5-a-plan-closeout`, worktree homónimo. |
| `m4_product_contract_review_sol` · contrato de B | `codex/m5-b-root-contract-delta`, `m5-b-root-contract-delta/here` | SPEC y PLAN preparados en `324bffb`. El PR documental se ancla al merge efectivo de A antes de integrar el producto. |
| Orquestador · concurrencia de Ajustes y cancelación | `codex/m5-a-preferences-reader-red` y `-green`, `codex/m5-a-move-cancel-before-replace-red` y `-green`, worktrees homónimos | `d042b7a` midió WinError 5 real; `1801363` reprodujo una activación posterior a Cancelar. `4b43349` pasó ambos casos, incluido rollback. Evidencia a cargo de `m5_logging_evidence_sol` en `e7eae08`. |

### Reanudación del 30 de noviembre después de la pausa de las 19:35

El orquestador retomó desde `9c3c587`. `main` está en `b5e95da` y el
grupo A en `0ade4d5`. Los tres chats trabajan con GPT-6.2 Sol.

| Trabajo | Chat responsable | Rama y worktree (bajo `C:/Users/savar/.codex/worktrees/`) | Próximo recibo |
| --- | --- | --- | --- |
| M5 A, runtime Windows | `01a1af04-e779-7363-be61-c840651b0b18` | `codex/m5-settings`, `m5-settings-group/here` y los cuatro pares de ramas T2 del checkpoint de las 19:35 | A recuperó la ventana Windows. Verifica instancia `f70768d`, bandeja `ad86343` y captura `1b07038`. El autor del test de inicio corrige primero el fixture `beffa9a`. |
| M5 B, fixture de privacidad | `01a1af04-b158-75a2-8933-98783880f3e8` | Producto `codex/m5-b-post-m3-integration`, `m5-b-post-m3-integration/here` en `e8d4ed5`. Fixture asignado a `codex/m5-privacy-canary-fixture`, `m5-privacy-canary-fixture/here` | Prepara `tests/test_m5_privacy_canary.py` para el recorrido del criterio 5. La verificación integrada requiere la composición de A y el exportador de B. |
| M5 A, verificación de paquete | `01a22d1d-191a-7481-b7c4-f6ecc89a4ccc` | Frente asignado `codex/m5-a-t2-packaged-runtime`, `m5-a-t2-packaged-runtime/here`, desde `0ade4d5` | Prepara el RED de recursos Qt para instancia y bandeja. Coordina el foco Windows con A. La preparación de M5 C sigue en `codex/m5-release-prep`, `m5-release-prep/here`, `4793fb8`. |

La documentación de uso y arquitectura de T1 corresponde a
`m4_a_architecture_docs_sol` en `codex/m5-a-product-docs`,
`m5-a-product-docs/here`. El ledger de evidencia corresponde a
`m5_logging_evidence_sol` en `codex/m5-a-checkpoint-ledger`,
`m5-a-checkpoint-ledger/here`. Ambos parten de `0ade4d5`.
Los 241 casos aprobados y una omisión del foco integrado de T1 aportan
nivel 2. La suite completa, la revisión del grupo y los gates de M5 A
siguen pendientes.

La verificación local de T2 registró 13 pases para instancia única en
`f70768d` y 50 para exclusión de captura en `1b07038`, nivel 2. El fixture
corregido de Ajustes produjo dos fallos causales en `aed3859`. También se
midió un fallo de arranque lento en `542c89e` y otro de rechazo desde la
bandeja en `5a50b6f`. El RED del smoke de paquete `d285b26` falló en los
tres casos previstos. El candidato `faa7e90` agrega un intercambio local
de Qt y construye el icono oculto. Su foco fuente aprobó 3/3 en 10,572 s
de JUnit, nivel 2. La prueba sobre el ejecutable congelado requiere el
workflow del head final. El foco integrado de instancia y bandeja en
`83cedc9` aprobó 59/59. Los JUnit están en `m5-settings-20261130-01`.

B publicó el fixture del criterio 5 en `3cbcb04`, revisado estáticamente.
El chat publicó el SPEC y PLAN completos en `codex/m5-b-contract-for-main`,
`m5-b-contract-for-main/here`, head `2485ff4` sobre `b5e95da`. El PR
documental se reancla al merge de A e incorpora el ruling 92 de `d1f4cda`.
La comprobación de integración sobre `0ade4d5`
y `e8d4ed5` anticipa conflictos en `src/memory/service.py`,
`src/ui/contract.py` y `src/ui/library.py`. B conserva su rama de producto.

El grupo A integró las notas de uso y los planes revisados, y el ajuste
de formato `1e1042c`. La comparación estática en `88255ce` encontró diez
errores nuevos de mypy y dos notas frente a `b5e95da`. La corrección de
migración y logging `43e6da9` pasó 9/9 en 11,145 s de JUnit tras el RED
`6cbeda4`, nivel 2. El chat de A integró ese código y su ajuste de
`src/ui/gui.py` en `dfcf7fc`. La comparación de tipos del grupo y el full
se corren en serie en la ventana Windows, devuelta a A a las 20:01:54.

El usuario confirmó el alcance de **«Borrar mis datos»**. R93 quedó
registrado y revisado en `64c896e`, rama publicada `codex/m5-library-erasure-r93`,
worktree `m5-library-erasure-r93/here`. Al confirmar se vaciarán la biblioteca
activa y todas sus copias administradas verificadas, conservando credenciales
y archivos ajenos. R88/R91 siguen rigiendo la reunión seleccionada y la
desinstalación sigue conservando los datos. C actualizó su protocolo en
`4876a37` y preparó el kit sintético `m5-release-synthetic-kit-0d1b022`
con sesión 0.2.0, WAV de seek y dos estímulos de captura. La comprobación
del kit y la revisión documental no certifican el producto instalado.

B amplió el fixture en `c7c5c22` para seguir la misma credencial sintética
en el JSON fijo, QSettings temporal, ZIP portable, logs y diagnóstico. Su
revisión es estática. El nuevo fixture del borrado seleccionado corresponde
al mismo chat, rama `codex/m5-selected-delete-canary-fixture`, worktree
`m5-selected-delete-canary-fixture/here`. Ambos requieren el producto A+B
para su corrida de nivel 2.

El [PR #34](https://github.com/srodriguez-lefebre/here/pull/34) se mergeó
a las 15:00:40 Montevideo en `ad110ccf8424bce9fceca25b518ab3388c738999`.
La suite local de nivel 1 pasó 1.886 casos y omitió 122 sobre `e15b144`.
Windows CI `46476864478` pasó 1.902 casos y omitió 106 en `d852d96`, head
revisado. Paquete Windows `46476864901`, también nivel 2 y sobre el mismo
head, publicó el artefacto `15405767152`. Copilot se omitió por ruling 64.
El smoke R19 de nivel 3 corresponde al proveedor real con texto sintético
en `688a49c`. La instalación en máquina limpia y el upgrade siguen en M5 C.
La prueba de dos horas sigue **omitida por ruling 5**.

El registro del cierre y los rulings R88/R89 se guardaron en `132c41e`.
Los contratos M5 A y B, el cierre de M4 y el nuevo STATUS se integraron en
`codex/m5-settings-contract`, worktree `m5-settings-contract/here`, head
`69ed682`, aprobado por `m4_product_contract_review_sol` y
`m5_portability_claim_contract_review_sol`. El [PR #35](https://github.com/srodriguez-lefebre/here/pull/35)
se mergeó a las 15:21:43 Montevideo en `b5e95da`. CI `46480926424` pasó
1.902 casos y omitió 106. El paquete `46480926409` produjo el artefacto
`15406074356`. Los dos checks aportan nivel 2 sobre `69ed682`.
Copilot se omitió por R64. La anotación de merge está en `c15f023` y queda
para integrar en M5 A desde la rama `codex/m5-contract-merge-ledger`.

M5 A T1 arrancó en `codex/m5-settings`, worktree `m5-settings-group/here`,
base `b5e95da` y fixture `8b755be`. El chat `01a1af04-e779-7363-be61-c840651b0b18`
(GPT-6.2 Sol) tiene el RED de preferencias y arranque y la primera ventana
Windows local. El chat M5 B `01a1af04-b158-75a2-8933-98783880f3e8`
(GPT-6.2 Sol) prepara el RED de claims en su rama de producto existente
`codex/m5-b-post-m3-integration`, worktree `m5-b-post-m3-integration/here`.
El merge de continuidad `5e45561` llevó `b5e95da` a `750e7bb`, y `993b2a5`
agrega su fixture de claims. El diff y Ruff de los conflictos son limpios.
`m5_portability_claim_contract_review_sol` aprobó estáticamente el integrado
en `m5-b-handoff-review/here`. Quedan por correr los focos. CLI y los dos
archivos Qt compartidos esperan un relevo explícito del orquestador.

Para T1 de M5 A, `m4_a_architecture_docs_sol` escribe el RED de logs y
diagnóstico en `codex/m5-settings-redaction-red`, `m5-settings-redaction-red/here`,
base `8b755be`. Solo dos archivos nuevos de tests. La ejecución espera la
ventana Windows. El orquestador conserva ambos módulos de implementación y
coordina su posterior relevo al chat de M5 A.

El chat `01a22d1d-191a-7481-b7c4-f6ecc89a4ccc` (GPT-6.2 Sol) preparó
el protocolo de máquina limpia y el plan M5 C en `codex/m5-release-prep`,
worktree `m5-release-prep/here`, commit `03c6688` sobre `ad110cc`.
El protocolo provisional recibió revisión independiente estática. La
corrección `73e437e` verifica los dos archivos entregados por GitHub y
selecciona el 0.2.0 original de M1 (`37153737648`, artefacto `11284653479`,
checkout `81f749a`). Su setup tiene SHA-256
`7474cb69e2584dc6c04cb7c1926e89a8835754f7c107240339f0808952df4943`.
El paquete posterior procede de `42102224714` y coincide con la copia local
anterior. Los recibos están en `m5-original-windows-package-37153737648`.
El upgrade requiere el candidato 1.0.0 exacto y una corrida de nivel 3.
El mismo chat preparó el fixture sintético de aceptación y upgrade
en `codex/m5-release-acceptance-fixture`, `m5-release-acceptance-fixture/here`,
commit `0d1b022` sobre `b5e95da`. El plan en `9e31d10` separa el flujo local
sin clave, el smoke R19 de captura instalada con audio sintético y el smoke
R19 de texto. A y B conservan sus chats y worktrees de producto separados.

### Reanudación tras el reinicio de la PC

M5 A conserva el RED de preferencias `c487341`, con siete fallos causales
y cuatro controles aprobados (nivel 2). El GREEN `64748b4` está en
`codex/m5-settings-bootstrap-green`, worktree `m5-settings-bootstrap-green/here`.
El chat de M5 A retomó con la ventana local para verificar ese candidato.
También prepara el RED separado del traslado de biblioteca.

El RED de exportación de claims `4aaf3b2` conserva sus dos fallos de
aserción y cero errores (nivel 2). M5 B retomó el GREEN en
`codex/m5-claims-export-green`, `m5-claims-export-green/here`. Espera
su turno de Windows antes del foco local, sin repetir el RED.

El RED de logs y diagnóstico `96711d9` se ejecutó tras reanudar.
Los cuatro casos se recolectaron y fallaron por módulos todavía ausentes
(12,86 s, nivel 2). El recibo está en `m5-settings-20261130-01/t1-redaction-red-96711d9`.
`m4_grounded_checkpoint_docs_sol` implementa esos dos módulos en
`codex/m5-settings-redaction-green`, `m5-settings-redaction-green/here`.
El candidato inicial de preferencias `64748b4` pasó 33 casos de nivel 2.
El intento anterior quedó registrado por su conflicto entre dos INI de
prueba. La revisión pidió aislar el ancla de preferencias en el smoke
y mostrar la configuración ilegible cuando un override permite continuar.
El candidato corregido `1f5ab27` pasó 35/35 y tiene aprobación independiente.
El RED inicial de traslado `2e92108` dio 12 fallos por el módulo ausente,
un control aprobado y una omisión por privilegio de symlink. Ambos recibos
están en `m5-settings-20261130-01`. El GREEN de traslado y sus correcciones
siguen en worktrees separados. El foco `a81ffb0` dio 31 pases y una
omisión (nivel 2). El RED posterior al corte `c39b1c4` comprueba que un
fallo al liberar la lease no retire una raíz ya activada y cubre IDs
históricos. Su GREEN `8aa8329` pasó 7/7. RootAdmission `9a21dd8` pasó 6/6
con dos procesos reales y se integró en `81f1bb2`. Falta conectar la
admisión a los trabajos normales de la aplicación.

Los módulos de log y diagnóstico están en `bd6d4e7` y su conexión con las
tres entradas normales en `94eea87`. El foco `t1-log-integration-green`
pasó 8 casos. Los RED posteriores aislaron la rotación concurrente,
el destino inaccesible, el límite de registros, la salida de CLI y la
contención al arrancar. El foco `t1-log-followup-green-3168458` pasó 71
casos sin omisiones ni errores (nivel 2), con review independiente aprobada.
El orquestador integró el tramo y sus recibos en `codex/m5-settings`,
head `c585ed9` también en remoto. La acción de diagnóstico en Qt y el
canario integral todavía pertenecen al grupo M5 A.
El ruling 90 de rotación y contención entró al grupo en `818fbe1`.
El diálogo de primera ejecución `046deeb` pasó 4/4 y recibió revisión
independiente. Divulga el envío de audio al iniciar una grabación y el
estado de la credencial sin mostrar el valor. Root integró el widget,
tests y recibos en `7f39c7e`. El RED Qt `fbff35a` registra cinco fallos
causales de conexión al arranque y cuatro controles aprobados (nivel 2).
El foco conjunto `t1-settings-baseline-7f39c7e` dio 137 pases y una omisión
por creación de enlace simbólico, en 62,82 s (nivel 2). El wiring Qt
`faaaeae` corregido pasó 15/15 y entró al grupo: Cerrar, Escape y
Continuar guardan ajustes si la persistencia se verifica, y la escritura
concurrente conserva el acento más reciente. El usuario confirmó en R91 que
el borrado R88 conserva la cadena de traslados y alcanza la reunión elegida
en la raíz activa y en todas las copias administradas verificables. La
definición está publicada en `b11d281`, rama `codex/m5-settings-r91-contract`,
worktree `m5-settings-r91-contract/here`, con revisión independiente de
`m4_product_contract_review_sol`, e integrada en la rama remota de A.
Las notas del baseline T1 y del primer arranque Qt están en `9b178dc`.
El enlace de trabajo `7ec1d2e` registra los focos revisados de nivel 2:
consola `6187605`, 17/17 (`t1-console-admission-review-green-6187605`),
y diagnóstico Qt `863209d`, 8/8 (`t1-qt-settings-review-green-863209d`).

R88 para una mudanza pasó 7/7 en `51d44ca`, nivel 2
(`t1-r88-acceptance-boundary-green-51d44ca`). R91 tuvo dos fallos causales
en `b7dea3c` y 46/46 en `28e7e7b`, nivel 2 en los focos
`t1-r91-multihop-red-b7dea3c` y `t1-r91-multihop-green-28e7e7b`.
El candidato GREEN sigue sin integrar por un P1 de reactivación de una
raíz pendiente mediante la selección fija. El RED de revisión `6ec837d`
confirmó cuatro fallos (`t1-r91-selection-review-red-6ec837d`). El foco
`t1-r91-selection-review-green-0721ed0` conserva 49 pases y un fallo.
`db2554e` ajustó solo el test de ACK y pasó 5/5, nivel 2
(`t1-r91-selection-contract-aligned-db2554e`), con el mismo código
de producto que `0721ed0`.

La admisión Qt `c0cf633` pasó 51/51, nivel 2 parcial
(`t1-qt-admission-green-c0cf633`). Tras los hallazgos de cierre y
reproducción, las acciones de Ajustes `838d576` pasaron 6/6
(`t1-qt-library-actions-review-green-838d576`) y la admisión de
reproducción `f57c5bb` pasó el foco de revisión 74/74
(`t1-qt-playback-admission-green-f57c5bb`), ambos de nivel 2.
El candidato integrado `bf7ddf7` pasó 26/26 en
`t1-qt-settings-candidate-bf7ddf7`, nivel 2, con revalidación de R91,
preferencias concurrentes y cierre diferido de Qt. La revisión exacta
del tramo Qt dio GO. El foco de salida Qt `ec5bc39` pasó 50/50, nivel 2
(`t1-qt-exit-detach-green-ec5bc39`).

El precheck de arranque registró tres fallos causales y un control
aprobado en `b957fdc`. El GREEN `cf25ebb` pasó 35/35, nivel 2, y
recibió GO estático de `m4_product_contract_review_sol` sobre ese
commit exacto. El GREEN y la evidencia `d08b3ea` están publicados.
El orquestador incorporó la evidencia localmente como `637d4ae`.
Los recibos `t1-startup-precheck-red-b957fdc` y
`t1-startup-precheck-green-cf25ebb` están en `m5-settings-20261130-01`.

A conserva la ventana Windows. El foco amplio
`t1-settings-integrated-gate-414a533` pasó 239 casos en 178,59 s, con
una omisión porque el entorno no permitió crear un enlace simbólico de
directorio. Es evidencia de nivel 2 sobre `414a533`, árbol `527f595`.
La revisión previa del núcleo dio GO para recuperación y arranque.
La corrección del P2 de uso de disco `5765da9` evita leer WAV bajo
R50. Recibió GO de revisión y pasó 21/21, nivel 2
(`t1-library-usage-no-audio-read-green-5765da9`). El foco integrado
`t1-settings-integrated-gate-88255ce` pasó 241 casos, con una omisión
por privilegios de symlink y 172,894 s en JUnit. Esta evidencia de
nivel 2 corresponde a `88255ce`, árbol `1512eacd`. El checkpoint
documental `d351f98` de T1 está publicado en `codex/m5-settings`.
A conserva la escritura de `library.py`, `playback.py` y
`playback_widget.py` para T2. B consulta esos archivos en solo lectura.

El RED de inicio opt-in T2 `b3b21c0` registró dos fallos causales por
ausencia de `here.windows_startup`, cero errores y 0,65 s con registro
simulado. El recibo `m5-settings-20261130-01/t2-windows-startup-red-b3b21c0`
confirma cero procesos residuales. T2 arrancó sobre `d351f98` en el
mismo chat y rama de A, con la ventana Windows desde las 19:26:48 de
Montevideo. El helper aislado `a4614fc` pasó 2/2 en 0,71 s, nivel 2
(`t2-windows-startup-green-a4614fc`, worktree
`m5-settings-windows-startup-green/here`). El orquestador avanzó la
rama remota `codex/m5-settings` a ese commit tras el GO estático de
`m4_product_contract_review_sol`. La evidencia cubre el helper aislado.
Queda conectarlo a sus puntos de llamada. El resto de T2 queda en el chat de A.

La exportación de claims en `9665a79` pasó dos casos y otros diez controles
de CLI, Qt, Markdown y reproducción (nivel 2). Su RED previo está en
`4aaf3b2`. El RED de importación `b3715d9` tiene dos fallos causales y cero
errores con los recibos en `m5-b-windows-foci-20261130`. El chat de M5 B
verificó el GREEN revisado `6d9e238` de T2. Pasaron los dos casos de
importación y el control CLI de reimportación sin respuestas (nivel 2).
El orquestador avanzó `codex/m5-b-post-m3-integration` a `6d9e238` y lo
publicó en remoto. El RED Qt `dbd7943` abrió la respuesta y su cita, pero
falló porque el historial omitía la pregunta original. Tras corregir el
fixture de scroll de `ded4aa2`, el foco `c40967e` pasó cuatro casos sin
omisiones (nivel 2). Se integró y publicó en la rama de M5 B. La prueba
abrió la pregunta importada y su cita y mantuvo tres controles nativos.
El checkpoint documental B `26adaf0` entró en su rama remota. El RED de
informe parcial `bc62b96` confirmó dos fallos causales tras commits de
reuniones. El GREEN `6669688` pasó dos casos en 5,86 s (nivel 2).
Conserva las reuniones ya publicadas y distingue `failed` de `cancelled`
al publicar las respuestas. Recibo
`m5-b-windows-foci-20261130/m5-b-claims-partial-report-green-6669688`.
Queda llevar el informe parcial a CLI y Qt. El head remoto de B
`9a14311` pasó 2/2 en 6,216 s, nivel 2, para la exclusión de caché R83
y la purga R51/R85 de una dependencia sin cita visible. Recibo
`m5-b-windows-foci-20261130/m5-b-portable-answer-lifecycle-9a14311`.
El fixture sintético de traslado `962369e` se publicó en
`codex/m5-portability-relocation-fixtures`, worktree
`m5-portability-relocation-fixtures/here`, con revisión estática.
El fixture y el relevo detallado de portabilidad quedaron con verificación
estática. En el head remoto `2ffcc6c`, B registró el foco R92 de
`7088af6`: 2/2 en 8,986 s, nivel 2, sin fallos ni omisiones
(`m5-b-windows-foci-20261130/m5-b-portable-answer-recovery-r92-7088af6`).
El ruling `d1f4cda` está publicado y recibió GO estático. Se integra en
la documentación de B después de A. El control de caída real del proceso
importador en `fa12620` pasó 1/1 en 10,163 s, nivel 2
(`m5-b-windows-foci-20261130/m5-b-portable-answers-crash-fa12620`).
B lo documentó en el head remoto `e8d4ed5`. Quedan pendientes los
adaptadores y la integración con el cambio de raíz. B publicó el
borrador de relevo `0da4c50` con GO estático sobre la base de producto
`e8d4ed5`. El reanclaje y las verificaciones de integración esperan
el cierre de A. B recuperó la escritura de `service.py`.
La auditoría estática delimitó el contrato compartido de traslado y
portabilidad. A coordina admisión exterior y R88 en composición; B conserva
los módulos de catálogo y ZIP. Los cruces pendientes son activos `missing`
sin WAV, exportaciones pendientes y revalidación de procedencia de citas
portables tras mover la raíz. El gate cubre el job de raíz antes del catálogo.
El canario integral del criterio 5 espera A y B porque la rama de A carece
del exportador portable. El alcance M2 se limita a lo publicado cuyo
inventario se compruebe. En un origen externo corresponde la supresión.
La ruta por sí sola no da autoridad para borrar. Cada retiro pasa por
el dueño del artefacto.

C publicó `4793fb8` en `codex/m5-release-prep` con revisión estática GO
para el protocolo R91. Las pruebas de release esperan A y B y el
candidato exacto.

## Pausa solicitada — 2026-11-30, 19:35 Montevideo

Los tres chats de M5 quedaron inactivos. A devolvió la ventana Windows
con cero procesos de prueba y sus nueve worktrees limpios. El head
publicado de `codex/m5-settings` es `0ade4d5`. Incluye el cierre medido
de T1 y la evidencia del helper aislado de inicio, ambos de nivel 2.

T2 conserva estos checkpoints locales. Los worktrees llevan el mismo
nombre que la rama sin `codex/`, con el sufijo `/here`.

| Frente | Sufijo de rama | RED | Candidato local |
|---|---|---|---|
| Instancia única | `m5-t2-single-instance` | `194bec8` | `f70768d` |
| Bandeja | `m5-t2-tray` | `6f0b4ac` | `ad86343` |
| Exclusión de captura | `m5-t2-capture` | `14d259c` | `1b07038` |
| Inicio desde Ajustes | `m5-t2-startup-callsite` | `beffa9a` | La rama candidata conserva `beffa9a` |

Los candidatos de instancia, bandeja y captura esperan ejecución y revisión.
En el RED de inicio, Qt destruyó el editor antes de que el fixture pudiera
comprobar la preferencia. Corregir ese fixture antes de medir el RED causal.
Los recibos de estos cuatro focos están en `m5-settings-20261130-01`.
Al reanudar, asignar de nuevo la ventana Windows y retomar el chat de A
desde estos heads.

B espera el merge de A en `e8d4ed5` y conserva el borrador de handoff
`0da4c50`. C conserva la preparación `4793fb8` y espera A y B.
El trabajo de producto de M5 sigue pendiente.

## Reanudación — 2026-11-30

Se reanudó desde `15ab91c`, con `main` en `5792a08` y M3 cerrado en
0.4.0. T2 `t2-full-resumed-02` pasó en Windows sobre `a06ce01` con
1.772 pases, 121 omisiones y cero fallos. T2 tiene nivel 1 y conserva
su foco de nivel 2. La corrida anterior sigue registrada como interrumpida.
El chat M4 A obtuvo 104 pases y una omisión del smoke R19 en el foco de T3
sobre `46d740b`, nivel 2 parcial para ese candidato. El full de T3 se
interrumpió por supersesión del candidato tras la revisión transversal.
Los recibos están en `m4-grounded-20261130-01` bajo la carpeta de evidencia.

Se corrigieron los tres hallazgos de la revisión transversal sobre la
vigencia antes de enviar evidencia, los campos de extracción de otro
evento y las fechas locales que describen el objeto de la tarea.
El RED del control de envíos dio cuatro fallos causales, con una repetición
tras corregir el fixture. `ae5151e` pasó el foco de 38 pruebas. El RED de
extracción en `550d219` dio cuatro fallos y tres controles aprobados.
El código integrado `81846b4` pasó 115 pruebas en el foco sintético,
nivel 2 parcial, y recibió revisión independiente. Su suite de Windows
`t3-final-full-81846b4` pasó 1.819 pruebas y omitió 122, nivel 1.
`t3-r19-provider-smoke-81846b4` certificó Responses con `gpt-6-luna` y
texto sintético, nivel 3. Informó 542 tokens de entrada y 60 de salida.
El control de tres reuniones `t3-three-meeting-provider-acceptance-retry`
resolvió dos citas tras un solo POST simulado, con inicio medido en cero
y otro ausente. El [PR #32](https://github.com/srodriguez-lefebre/here/pull/32)
se mergeó en `a626190` a las 13:34:55 Montevideo, desde el head revisado
`c4ce3b2`. Su fuente, pruebas e insumos de build coinciden con `81846b4`.
CI Windows `46461413383` y paquete `46461413282` quedaron verdes, nivel 2.
Copilot se omitió por ruling 64. M4 B seguía pendiente en ese checkpoint.

`m5_wav_playback_exact_review_sol` revisó `116a85b` en su propio worktree.
La revisión estática no encontró bloqueantes en el diff y señaló la
ausencia de tests para historiales que combinan revisiones nativas e
importadas. También identificó un caso preexistente en el que una revisión
nativa puede reutilizar un activo sin bytes por hash aunque aporte el WAV.
El chat de M2 B, reutilizado para M5 B, ejecutó los dos casos sintéticos de
`37e1fa7`. Pasó el control con WAV importado y falló la cita nueva tras
importar solo texto. El GREEN `750e7bb` pasó ambos casos en Windows con
revisión independiente, nivel 2 para ese foco. El orquestador lo integró
en `codex/m5-b-post-m3-integration`. La ventana volvió a M4 A.
El foco adicional `m5-b-valid-portability-cross-group-750e7bb` pasó dos
casos sobre la misma fuente, búsqueda tras importación y citas de dos
revisiones legacy. `m5-b-valid-portability-adapters-750e7bb` pasó ocho
casos de CLI, Qt y Markdown, también nivel 2. Claims esperaba a M4 B.
El ajuste documental de M4 B [PR #33](https://github.com/srodriguez-lefebre/here/pull/33)
se mergeó en `298cc4b` a las 13:39:40 Montevideo, desde `cdeac7e`
revisado. CI Windows `46462020369` y paquete `46462020238` verdes, nivel 2
para el contrato. Copilot se omitió por ruling 64. Los dos merges están
anotados en `d3ec05e`, junto con el ruling 85 del inventario de fuentes.
El ruling 82 conserva las abstenciones durante la consulta, sin
persistencia ni caché. El ruling 83 exige que un acierto de caché coincida
con los bloques admitidos, su orden y la cobertura. El caso sintético de
hashes iguales e identidades distintas quedó en `0ce18f0`.
M4 B arrancó en `codex/m4-product` sobre `298cc4b`, con fixtures ya
transferidos en `7701250`. El foco base pasó 30 casos y omitió uno.
Nivel 2 RED en Windows: T4 registró 11 fallos esperados sobre `a6d23eb`,
CLI T5 11 sobre `764a77f` y Qt T5 10 sobre `f6cbf36`. T4 tiene la
migración y la ventana Windows. El RED ampliado de T4 registró 31 fallos
sin errores de preparación sobre `1148eb9`. El candidato `7888994`
pasó 116 controles de T4 con una omisión. La revisión pidió corregir
la carrera de cancelación en el límite del commit. Los dos casos RED
del corte fallaron sobre `c188d5a` y pasaron en el foco de `6e102aa`,
que dio 118 pases y una omisión. Esa fuente coincide en T4 con `7adffb3`
del grupo y recibió aprobación independiente. La suite completa
`t4-full-6e102aa` pasó 1.852 tests y omitió 122 en 775,20 s, nivel 1 de
T4 en su worktree exclusivo. T5 conectó Qt y CLI.
La revisión transversal de `29e639c` pidió corregir la protección R50
al presentar respuestas, la salida textual CLI y el alcance al reabrir
Preguntar desde una selección. Los RED transversales quedaron en `2d097ca`.
Las correcciones en `e15b144` pasaron 13 controles dirigidos y 259 en el
foco ampliado, con una omisión por symlinks. La revisión transversal
aprobó ese head. La suite integrada de Windows registró 1.886 pases y
122 omisiones, nivel 1. `0709cbe` corrigió el tipado, pasó 104 controles
y conservó los 117 diagnósticos de base sin nuevos. Se verificó localmente
la instalación editable 0.5.0. El smoke R19 del candidato `688a49c` pasó
con texto sintético y `gpt-6-luna`, nivel 3 para ese recorrido.
El [PR #34](https://github.com/srodriguez-lefebre/here/pull/34) se abrió
en `d852d96` con revisión independiente. El cierre posterior se registra
al inicio de este archivo.
Los recibos están en `m4-product-20261130` bajo la carpeta de evidencia.
M5 A prepara solo el ajuste del PLAN. Por ruling 86, el usuario eligió
mantener `%LOCALAPPDATA%\here\settings.json` fijo al mover la biblioteca.
Por ruling 87, el traslado conserva la fuente `.env` anterior, con
prioridad para `HERE_ENV_FILE` explícito. Por ruling 88, un borrado confirmado
desde Ajustes alcanza la reunión en la raíz activa y el origen retenido cuya
pertenencia Here pueda probar. Por ruling 89, una respuesta exportable lleva
la pregunta original, la respuesta y las citas si viajan todas sus fuentes.
La respuesta importada queda consultable y fuera de la caché local. Los dos
rulings nuevos quedaron escritos en `4e69184` en la rama del registro de M4.

Los cambios de M5 A siguen en revisión documental en su chat y worktree
asignados, con el traslado y R88 en `cb1eae3`. Los fixtures están en `62a3742`.
El borrador de claims de M5 B `59968a4` recibió revisión independiente y el
chat de M5 B corrige su SPEC/PLAN con R89. Ambos contratos esperan el merge
de #34 y los PR documentales correspondientes para iniciar producto.

## Pausa solicitada — 2026-11-30, 11:52 Montevideo

La ventana Windows quedó devuelta, con cero procesos propios y cero
subagentes activos en el chat M4 A. La suite T2 `t2-full` se interrumpió
por pedido del usuario sobre `a06ce01`, al 19%, después de 3m05s. Conserva
logs y `t2-full-interrupted.json`. Al reanudar, ejecutar el full T2 sin
otras pruebas o builds pesados. Nivel 2 se limita al foco T2 68/68,
con revisión independiente aprobada, y a la evidencia registrada de T1.

El candidato T3 conserva el adaptador SDK en `5ed87f4` y el verificador
en `3c550d0`, todavía separados. El RED del transporte simulado quedó en
`072fbda` con 17 fallos, 13 errores esperados y una omisión opt-in.
Integrar el verificador, completar la orquestación de `service.py` y
ejecutar foco, suite, revisión independiente y smoke R19 antes del PR.
El modelo quedó decidido por ruling 80. El smoke real sigue pendiente.

En M5 B, `116a85b` preserva la corrección de compatibilidad tras
`945d54e`. Falta revisión y ejecución del candidato exacto. La validación
R50 pasó 5/5 sobre `baf2000`, nivel 2. El filtro automático interrumpió
el chat de M5 B durante esa revisión. Claims esperan M4 B. `main` queda
en `5792a08`, con M3 0.4.0 cerrado. No hay PR de implementación abierto.

## Trabajo realizado — 2026-11-30

El usuario reactivó los hitos desde el checkpoint remoto `32fd6d4`.
`main` se verificó en `5792a080544688e7d7da59056128748c28f276b7`.
Los dos chats existentes retoman sus worktrees con GPT-6.2 Sol.
M4 A integra T1 en `codex/m4-grounded` y recibe la ventana Windows después
de los dos focos iniciales de M5 B.

- **M5 B, nivel 2.** R50 `baf2000` pasó 5/5 en 18,71 s, sin skips. El
  orquestador avanzó `codex/m5-b-post-m3-integration` hasta ese commit.
  El RED de audio `67e93bb` registró un pase y tres fallos causales en
  13,16 s. Recibos en `C:/Users/savar/.codex/evidence/here/m5-b-windows-foci-20261130/`.
  El filtro automático interrumpió el turno del chat después de escribirse
  los recibos. Cero procesos propios residuales. La ventana Windows pasó
  a M4 A. El filtro volvió a interrumpir el turno durante la corrección
  de compatibilidad de audio. El autor conservó el candidato `945d54e`
  y la corrección `116a85b` en su worktree. La revisión exacta de la
  corrección queda pendiente.
- **M4 B, datos preparados.** `9d74e39` en `codex/m4-product-fixtures`,
  worktree `m4-product-fixtures/here`, aporta datos de contexto sin cita,
  dependencia de múltiples reuniones, cambio de revisión y canarios. La
  verificación es estática. Responsable `m4_answer_fixtures_sol`.
- **M4 A, nivel 2.** T1 `429c88b` pasó 311 focos, sin fallos ni skips,
  incluidos los casos de 1.201 términos recuperados con parámetros planos.
  Full Windows `t1-full` sobre ese mismo commit dio 1.737 pases, 121 skips,
  tres fallos y un error en 2.083,56 s. Los 37 casos nuevos de T1 pasaron.
  Los cuatro casos que agotaron plazos pasaron al repetir los mismos
  nodos, sobre el mismo commit, en `t1-full-deadline-replay` (4/4).
  La corrida completa conserva su resultado original.
  T2 tuvo 22 fallos RED iniciales y cinco fallos RED suplementarios. Su
  foco final `t2-final-focus` pasó 68/68 sobre `a06ce01`, nivel 2, con
  revisión independiente aprobada. Suite completa interrumpida por la pausa.
  El RED simulado de T3 registró 17 fallos, 13 errores esperados y una
  omisión opt-in sobre la base T2. T3 tiene escritores separados y
  `service.py` asignado tras el traspaso de T2. Ruling 80 eligió `gpt-6-luna` para
  inteligencia en modo proveedor, con Responses Structured Outputs, y se
  registró en `c53d30f`. El arnés R19 `run-provider-smoke.py` espera la
  implementación. Tiene revisión estática y siete casos sintéticos del
  lector aislado. La prueba real sigue pendiente.
  Recibos en `C:/Users/savar/.codex/evidence/here/m4-grounded-20261130-01/`.

## Pausa anterior — 2026-11-27, 14:43 Montevideo

M3 quedó cerrado en 0.4.0. `main` termina en `5792a08`, merge documental de
M4 A. Ambos chats informaron worktrees limpios, leases devueltos y cero
procesos propios de pruebas. Las ramas de trabajo conservan los commits
de pausa. No hay PR de implementación abierto mientras dure esta pausa.

- **M4 A, nivel 2 RED.** Grupo `c9cb0d9`, sobre contrato `5792a08`.
  Modelos `dc94be6` falló en colección por faltar `here.intelligence`.
  Recuperación `86d8c89` dio 23 fallos causales por las interfaces faltantes.
  Al reanudar, integrar candidatos `2c3f2a7` y `8246910` en el grupo y
  registrar `here.intelligence` en `pyproject.toml` en serie. Luego ejecutar
  los focos T1. Los candidatos quedaron escritos y su GREEN sigue pendiente.
- **M5 B, nivel 2 RED.** El preflight `35c1fa0` dio cuatro fallos causales;
  probar `baf2000` en Windows después de reasignar la ventana. La cita
  legacy `15b5048` dio un fallo causal; el RED suplementario `67e93bb`
  quedó guardado y espera ejecución. Tras medirlo, reasignar el lease y
  retomar el GREEN de audio desde `ec9a7b1`. Claims siguen a la espera de M4 B.
- **M3, intento adicional.** Windows se desbloqueó y el paquete final
  `d29f83a` y su WAV sintético se verificaron al preparar la sonda, nivel 2.
  La toma adicional de 0 ms terminó con salida 1 sin señal sostenida.
  El recibo `0-first-exit.json` está en `m3-b-seek-d29f83a-20261127` bajo
  la carpeta de evidencia. R78 conserva la medición previa de nivel 3.

## M3 cerrado en 0.4.0

El [PR #30](https://github.com/srodriguez-lefebre/here/pull/30) entró a
`main` como `7239ba64e03e7e3230b36b5d8d952cefbbe54e47` el 27 de noviembre
a las 14:21 Montevideo. El head revisado y mergeado fue `d29f83a`. Copilot
se omite por ruling 64. La prueba de dos horas sigue **omitida por ruling 5**.

- **Nivel 2.** Windows CI de 0.4.0 pasó 1.720 casos y omitió 105, con
  credencial sintética y Qt offscreen. El paquete exacto verificó 776
  entradas, QtMultimedia, 110 controles nativos y seis smokes congelados.
  [CI](https://github.com/srodriguez-lefebre/here/actions/runs/46039586001)
  [Paquete Windows](https://github.com/srodriguez-lefebre/here/actions/runs/46039585947/artifacts/15219935874)
- **Nivel 2.** La búsqueda pública integrada dio 395,381 ms p95 en 5+40.
  El heartbeat Qt fue 13,2683 ms máximo en ocho consultas completas.
- **Nivel 3.** El ensayo `m3-b-seek-912f63f-20261127` midió cuatro marcas
  a 1× con cota máxima 36,245 ms. La atribución del render y la equivalencia
  de reproducción de nivel 2 en los paquetes sucesores están registradas
  en [ACCEPTANCE.md](docs/development/ACCEPTANCE.md) y ruling 78.

El [PR documental #31](https://github.com/srodriguez-lefebre/here/pull/31)
se mergeó a las 14:33 Montevideo en `5792a080544688e7d7da59056128748c28f276b7`
desde el head revisado `f900d11`. [CI 46041541216](https://github.com/srodriguez-lefebre/here/actions/runs/46041541216)
y [paquete 46041541205](https://github.com/srodriguez-lefebre/here/actions/runs/46041541205)
pasaron sobre ese head, nivel 2. La anotación de merge en `DELIVERY.md`
está en `4641742` para llevar a la entrega M4 A.

El chat M4 A recibió el brief de T1 sobre el merge exacto. Los focos M5 B
pasaron cuatro casos de búsqueda/importación en `15b5048` y el guard de
escritura de importación en `35c1fa0`, nivel 2. Los JUnit se conservan junto
al handoff de cada chat. La próxima ventana de tests local se reasigna
explícitamente al reanudar.

## Orden de grupos

| Grupo | SPEC y PLAN en `docs/development/` | Estado |
| --- | --- | --- |
| M2 A | `M2_CATALOG` | [Merge #21](https://github.com/srodriguez-lefebre/here/pull/21) |
| M2 B | `M2_LIFECYCLE` | [Merge #25](https://github.com/srodriguez-lefebre/here/pull/25), 0.3.0 |
| M3 A | `M3_SEARCH` | [Merge #28](https://github.com/srodriguez-lefebre/here/pull/28), contrato #29 |
| M3 B | `M3_LIBRARY` | [Merge #30](https://github.com/srodriguez-lefebre/here/pull/30), 0.4.0 |
| M4 A | `M4_GROUNDED` | [Merge #32](https://github.com/srodriguez-lefebre/here/pull/32) `a626190`, CI y paquete exactos verdes |
| M4 B | `M4_PRODUCT` | [Merge #34](https://github.com/srodriguez-lefebre/here/pull/34), `ad110cc`, 0.5.0 |
| M5 A | `M5_SETTINGS` | T1 publicado en `d351f98` con foco integrado de nivel 2. T2 en curso sobre esa base |
| M5 B | `M5_PORTABILITY` | `e8d4ed5` en remoto, caída real R92 nivel 2. Relevo `0da4c50` revisado estáticamente. Reanclaje y verificaciones después de A |
| M5 C | `M5_RELEASE` | `4793fb8` publicado, revisión estática GO. Espera A y B |

## Ramas, chats y reanudación

Worktrees bajo `C:/Users/savar/.codex/worktrees/`. El orquestador integra,
coordina contratos compartidos, hace los merges y controla la ventana de
suites sensibles. Migraciones, `pyproject.toml` y versiones van en serie.

| Frente | Rama y worktree | Responsable y checkpoint |
| --- | --- | --- |
| M3 A, cerrado | `codex/m3-a-r75-integration`, `m3-a-r75-integration/here` | Chat `01a1af04-e779-7363-be61-c840651b0b18` y orquestador. Merge `a1a8362` |
| M3 B, cerrado | `codex/m3-library` → remoto `codex/m3-library-product`, `m3-library-group/here` | Orquestador, review `m5_portability_package_io_review_sol`, merge `7239ba6` |
| M4 A, contrato | `codex/m4-grounded-accepted-handoff`, `m4-grounded-accepted-handoff/here` | Orquestador, docs `m3_b_native_handoff_docs_sol`; base `7239ba6` y preparación `f10c3ec` |
| M4 A, grupo | `codex/m4-grounded`, `m4-grounded-group/here` | Chat `01a1af04-e779-7363-be61-c840651b0b18`, GPT-6.2 Sol, T1–T3. PR #32 exacto `c4ce3b2` y merge `a626190` |
| M4 A, RED T1 | `codex/m4-grounded-models-red`, `m4-grounded-models-red/here`; `codex/m4-grounded-retrieval-red`, `m4-grounded-retrieval-red/here` | Chat M4 A, escritores separados. `dc94be6` y `86d8c89` |
| M4 A, candidatos T1 originales | `codex/m4-t1-intelligence-green`, `m4-t1-intelligence-green/here`; `codex/m4-t1-memory-green`, `m4-t1-memory-green/here` | Chat M4 A, `2c3f2a7` y `8246910` ya trasladados al grupo |
| M4 A, T2 candidato | `codex/m4-t2-integration`, `m4-t2-integration/here` | Chat M4 A, foco 68/68 y review en `a06ce01`; full `t2-full-resumed-02` verde |
| M4 A, T2 roles | `codex/m4-t2-local-red`, `m4-t2-local-red/here`; `codex/m4-t2-local-green`, `m4-t2-local-green/here` | Chat M4 A, `aebcef4` y `07390c2` |
| M4 A, T3 integración y SDK | `codex/m4-t3-integration`, `m4-t3-integration/here`; `codex/m4-t3-sdk-green`, `m4-t3-sdk-green/here` | Chat M4 A, fuente final `81846b4` revisada, foco y full verdes. R19 a cargo del orquestador |
| M4 A, T3 otros roles | `codex/m4-t3-provider-red`, `m4-t3-provider-red/here`; `codex/m4-t3-verifier-green`, `m4-t3-verifier-green/here` | Chat M4 A, `b6f68b5` y `3c550d0` |
| M4, ledger de contrato, modelo y evidencia | `codex/m4-delivery-ledger`, `m4-delivery-ledger/here` | Orquestador, docs `m4_grounded_checkpoint_docs_sol`, `edf3acd` |
| M4 A, arquitectura y documento del hito | `codex/m4-a-architecture-closeout`, `m4-a-architecture-closeout/here` | Docs `m4_a_architecture_docs_sol`, `ea020e5`, trasladado al PR |
| M4 A, revisión transversal | `m4-grounded-group-exact-review/here`, `HEAD` separado | `m4_grounded_group_review_sol`, cambios pedidos en `46d740b`, fuente corregida `81846b4` aprobada |
| M4 A, RED de extracción | `codex/m4-local-due-review-red`, `m4-local-due-review-red/here`; `codex/m4-extraction-field-review-red`, `m4-extraction-field-review-red/here` | `m4_local_due_red_sol` y `m4_provider_field_red_sol`, `48b4dd1` y `46bb61f` |
| M4 A, verificación RED de extracción | `codex/m4-extraction-review-red-integration`, `m4-extraction-review-red-integration/here` | Chat M4 A, `550d219`, cuatro fallos causales y tres controles verdes |
| M4 A, GREEN de extracción | `codex/m4-local-due-review-green`, `m4-local-due-review-green/here`; `codex/m4-extraction-field-review-green`, `m4-extraction-field-review-green/here` | `m4_local_due_green_sol` y `m4_provider_field_green_sol`, `c2b5ff8` y `e11467a` |
| M4 A, candidato para el PR | `codex/m4-a-pr-assembly`, `m4-a-pr-assembly/here` | Orquestador, fuente `81846b4`, head revisado y publicado `c4ce3b2` |
| M4, anotaciones de merges | `codex/m4-hosted-merge-ledger`, `m4-hosted-merge-ledger/here` | `m4_grounded_checkpoint_docs_sol`, #32/#33 y R85–R87 hasta `50afa2e` |
| M4 A, fixtures | `codex/m4-grounded-fixture`, `m4-grounded-fixture/here`; `codex/m4-grounded-verifier-fixtures`, `m4-grounded-verifier-fixtures/here` | `dc5e0e3` y `38bdd2e`. El chat transfirió `tests/grounded_fixtures.py` para T1. Transferir el blob final de verificador una sola vez para T3 |
| M4 B, preparación documental | `codex/m4-product-contract-prep`, `m4-product-contract-prep/here` | `m4_answer_fixtures_sol`, `ad71d08` revisado. Handoff T1/T2 provisional, espera A exacto |
| M4 B, contrato T3 | `codex/m4-product-contract-t3-prep`, `86e3/here` | Chat `01a22d1d-191a-7481-b7c4-f6ecc89a4ccc`, GPT-6.2 Sol. #33 `cdeac7e`, revisión `m4_product_contract_review_sol`, merge `298cc4b` |
| M4 B, grupo | `codex/m4-product`, `m4-product-group/here` | Handoff del chat M4 B a root. Suite `e15b144`, tipos `0709cbe`, R19 `688a49c`, PR #34 `d852d96` |
| M4 B, registro de cierre | `codex/m4-product-merge-ledger`, `m4-product-merge-ledger/here` | `m4_grounded_checkpoint_docs_sol`, R88/R89 en `4e69184`; espera CI exacto y merge |
| M4 B, roles RED y GREEN | `codex/m4-product-t4-red`, `m4-product-t4-red/here`; `codex/m4-product-t4-green`, `m4-product-t4-green/here`; `codex/m4-product-t5-red`, `m4-product-t5-red/here` | Chat M4 B, RED T4 `a6d23eb`, RED T5 `c3a8132`, GREEN T4 transferido |
| M4 B, verificación T4 | `codex/m4-product-t4-validation`, `m4-product-t4-validation/here` | Chat M4 B, `6e102aa`, foco 118/1, full 1.852/122 y revisión independiente |
| M4 B, implementación T5 | `codex/m4-product-t5-qt-green`, `m4-product-t5-qt-green/here`; `codex/m4-product-t5-cli-green`, `m4-product-t5-cli-green/here` | `m4_t5_qt_green_sol` en Qt y chat M4 B en CLI, foco tras correcciones |
| M4 B, revisión transversal | `m4-product-group-cross-review/here`, `HEAD` separado | `m4_product_contract_review_sol`, cambios pedidos en `29e639c` y recheck aprobado en `e15b144` |
| M4 B, fixture de equivalencia de caché | `codex/m4-product-cache-fixture`, `m4-product-cache-fixture/here` | `m4_cache_fixture_sol`, `0ce18f0` sobre `9d74e39`, verificación estática |
| M5 A, preparación del contrato | `codex/m5-settings-contract-prep`, `m5-settings-contract-prep/here` | Chat `01a1af04-e779-7363-be61-c840651b0b18`, GPT-6.2 Sol, `87d9f7d` sobre `298cc4b`, revisión estática |
| M5 A, fixtures de ajustes | `codex/m5-settings-fixtures`, `m5-settings-fixtures/here` | `m4_cache_fixture_sol`, `62a3742`, datos sintéticos y verificación estática |
| M5, preparación del plan del hito | `codex/m5-milestone-plan-prep`, `m5-milestone-plan-prep/here` | `m4_a_architecture_docs_sol`, `d5427c0`, incorpora R86/R87 y espera el cierre M4 B |
| M5 B, core y adaptadores | `codex/m5-portability-adapter-integration`, `m5-portability-adapter-integration/here` | Chat `01a1af04-b158-75a2-8933-98783880f3e8`, GPT-6.2 Sol, checkpoint `5f6324f` |
| M5 B, mapa de traslado | `codex/m5-b-post-m3-prep`, `m5-b-post-m3-prep/here` | Mismo chat, `c643b1e`, cruces R50 y claims |
| M5 B, traslado sobre 0.4.0 | `codex/m5-b-post-m3-integration`, `m5-b-post-m3-integration/here` | Chat `01a1af04-b158-75a2-8933-98783880f3e8`, R50 `baf2000` y reproducción `750e7bb` integrados |
| M5 B, RED de cruces | `codex/m5-b-m3-cross-group-red`, `m5-b-m3-cross-group-red/here`; `codex/m5-b-read-preflight-red`, `m5-b-read-preflight-red/here` | Chat M5 B, RED medidos `15b5048` y `35c1fa0` sobre `ff6805d` |
| M5 B, GREEN de R50 | `codex/m5-b-read-preflight-green`, `m5-b-read-preflight-green/here` | Chat M5 B, `baf2000`, revisión aprobada y 5/5 nivel 2 |
| M5 B, autoridad de audio importado | `codex/m5-b-imported-citation-authority-red`, `m5-b-imported-citation-authority-red/here`; `codex/m5-b-imported-citation-audio-green`, `m5-b-imported-citation-audio-green/here` | Chat M5 B, `67e93bb` medido y `116a85b` revisado. Corresponden a árboles distintos. Corrida en `116a85b` pendiente |
| M5 B, revisión de audio | `m5-b-audio-resumed-exact-review/here`, `HEAD` separado en `116a85b` | `m5_wav_playback_exact_review_sol`, GPT-6.2 Sol, revisión estática terminada |
| M5 B, casos de reproducción mixta | `codex/m5-b-mixed-playback-red`, `m5-b-mixed-playback-red/here` | Chat M5 B, tests sintéticos `37e1fa7` sobre `116a85b`, un control verde y un fallo causal |
| M5 B, GREEN de reproducción mixta | `codex/m5-b-mixed-playback-green`, `m5-b-mixed-playback-green/here` | Chat M5 B, `750e7bb` con revisión independiente y foco 2/2 en Windows |
| M5 B, preparación de claims | `codex/m5-portability-claims-contract-prep`, `m5-portability-claims-contract-prep/here` | Chat `01a1af04-b158-75a2-8933-98783880f3e8`, GPT-6.2 Sol, base `750e7bb`; mapa provisional mientras corre CI de #34 |
| M5 B, fixture legado | `codex/m5-b-cross-group-fixtures`, `m5-b-cross-group-fixtures/here` | Mismo chat, `8d70d6f`, dos revisiones sintéticas con WAV legado |

Evidencia local de M3 en
`C:/Users/savar/.codex/evidence/here/m3-native-windows-distribution-20261127/`
y `C:/Users/savar/.codex/evidence/here/m3-b-seek-063d974-20261127/`.
El baseline real 0.2.0 para el upgrade M5 sigue guardado y verificado.
