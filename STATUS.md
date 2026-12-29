# Estado de here

Actualizado el 2026-12-29. Para retomar, leé CLAUDE.md, este archivo,
docs/MASTER_PLAN.md y el SPEC y PLAN del frente activo. Los rulings, las
corridas y sus límites se registran en [DELIVERY.md](docs/development/DELIVERY.md)
y [ACCEPTANCE.md](docs/development/ACCEPTANCE.md).

## Here 0.8.2 · Preparación del PR

2026-12-29 · `codex/here-dev` está preparada para abrir el PR contra
`main`. La selección explícita de dispositivos, los avisos de silencio
y los medidores por canal recibieron **GO** adversarial independiente
en `a81adac`. Tras la [verificación local de Nivel 2](docs/development/ACCEPTANCE.md#here-082)
quedan pendientes la CI de Windows y **Windows package** en el PR.
Para el Nivel 3 falta certificar la captura con hardware real.

## Here 0.8.1 integrada e instalada

2026-12-28 · El [PR #52](https://github.com/srodriguez-lefebre/here/pull/52)
se integró en `main` en `da385dd` tras el **GO** independiente en `837638c`
y la CI verde del PR en `32b8bae`. [Nivel 2 completo](docs/development/DELIVERY.md#here-081-pr-52).
El instalador generado desde `main` actualizó esta PC de 0.8.0 a 0.8.1
y conservó el perfil. La CI posterior al merge seguía en ejecución al cierre.
Para el Nivel 3 falta registrar en [ACCEPTANCE.md](docs/development/ACCEPTANCE.md)
la certificación con hardware real y en una máquina limpia.

## Here 0.8.0 integrada e instalada

2026-12-28 · El [PR #51](https://github.com/srodriguez-lefebre/here/pull/51)
se integró en `main` en `0dfcf24` tras los **GO** independientes y la CI
verde en `103ac8a`. [Nivel 2 completo](docs/development/DELIVERY.md#here-080-pr-51).
El instalador generado desde `main` actualizó esta PC de 0.7.0 a 0.8.0
y conservó el perfil. La CI de `main` pasó tras el relanzamiento por un fallo de temporización.
Para el Nivel 3 falta registrar en [ACCEPTANCE.md](docs/development/ACCEPTANCE.md)
la certificación con hardware real y en una máquina limpia.

## Here 0.7.0 integrada e instalada

2026-12-26 · El [PR #50](https://github.com/srodriguez-lefebre/here/pull/50)
se integró en `main` en `e353756` tras el **GO** independiente y la CI
verde en `db26e03`. [Nivel 2 completo](docs/development/DELIVERY.md#here-070-pr-50).
El instalador generado desde `main` actualizó esta PC de 0.6.0 a 0.7.0
y conservó el perfil. Para el Nivel 3 queda probar el micrófono y los
auriculares físicos del usuario.

## Here 0.6.0 integrada e instalada

2026-12-21 · El [PR #49](https://github.com/srodriguez-lefebre/here/pull/49)
se integró en `main` en `845230f` tras el **GO** independiente y la CI
verde en `bd4afa4`. [Nivel 2](docs/development/DELIVERY.md#here-060-pr-49)
verificado en Windows. La actualización local de 0.5.0 a 0.6.0 conservó
el perfil. Para el Nivel 3 queda probar el micrófono y los auriculares
físicos del usuario.

## Prueba local de Here Dev · Halo y Biblioteca

2026-12-21 · M-A y M-B, ajustes de captura y fuentes web con **GO**
adversarial independiente en `d3aa764`. [Nivel 2](docs/development/ACCEPTANCE.md#here-dev-m-a-y-m-b)
con 465 pruebas aprobadas y una omitida. Pasaron además 282 pruebas web.
En **Testeo**, probá una invocación directa entre comentarios en **Súper
activa**. Al guardar, revisá el título, los hablantes y el salto al audio
desde **Aportaciones de Halo**. Sigue pendiente la prueba con hardware real.

## Prueba local de Here Dev · Dictado V3

2026-12-21 · **GO** adversarial independiente en `c160934`.
[Nivel 2](docs/development/ACCEPTANCE.md#here-dev-live-channel-v3) con
287 pruebas aprobadas. En **Tiempo real**, el micrófono y el sistema
dictan por separado. La prueba sintética con OpenAI produjo 23 parciales,
dos frases exactas y cero alucinaciones. Falta probar ambos canales con
el micrófono y la salida reales en **Testeo**.

## Prueba local de Here Dev · V2, N1 y N2

2026-12-21 · **GO** adversarial independiente en `2f5c4b8`.
[Nivel 2](docs/development/ACCEPTANCE.md#here-dev-v2-n1-y-n2) con 843 pruebas
aprobadas y una omitida. **Tiempo real** alimenta a Halo en vivo y guarda
la transcripción por intervalos con hablantes. El resumen del proyecto
y la consolidación con IA al guardar tienen permisos separados.

**Pendiente de Nivel 3.** En **Testeo**, probá el micrófono y cambiá
auriculares o salida durante la grabación y en pausa. Dejá un canal en
silencio para revisar los avisos a los 1, 2 y 3 minutos. Al guardar,
comprobá la continuidad del audio, los hablantes y los pendientes.

## Prueba local de Here Dev · Ajustes y Biblioteca

El usuario prueba los cambios en `codex/here-dev` antes de decidir
si pasan a la versión instalada. [Here Dev](README.md#here-dev-on-windows)
ejecuta este árbol editable con datos separados. Después de editar,
terminá la captura, elegí **Salir** y volvé a abrir el acceso directo.
Conservá la instalación 0.5.0 y esperá el feedback antes de integrar.

En `44b6073`, se reinició Here Dev y se verificaron **Testeo** y los
botones **Guardar y cerrar** y **Cancelar** de Ajustes. En Biblioteca,
seleccioná varias reuniones y hacé clic derecho para exportar un ZIP,
crear uno o varios Markdown o revisar la confirmación para eliminar.
Las [pruebas locales](docs/development/ACCEPTANCE.md#here-dev-settings-and-library-selection)
usaron grabaciones sintéticas y no hicieron consultas a OpenAI.

## Prueba local de Here Dev · Halo

2026-12-20 · Cierre en `cb9cccf` con **GO** adversarial independiente.
[Nivel 2](docs/development/ACCEPTANCE.md#here-dev-microphone-calibration-and-halo)
con 901 pruebas aprobadas, 3 omitidas y 10 advertencias. Tras calibrar
el detector de voz, el replay local detectó 10/10 tramos y 284/284 paquetes
de voz sin activaciones en silencio. Con OpenAI, la voz sintética en español
se transcribió fielmente, sin texto en los silencios, y pasaron 6/6 casos
de Halo. **Falta que el usuario certifique una grabación en vivo con su
micrófono** en Here Dev, proyecto **Testeo**, modo **Tiempo real**.

2026-12-20 · Track 3B. La revisión adversarial independiente dio **GO**
en `b558b01`. [Nivel 2](docs/development/ACCEPTANCE.md#here-dev-track-3b)
con audio sintético y transporte HTTP simulado. Pasaron 825 pruebas,
se omitieron 3 y hubo 10 advertencias. Quedan sin certificar el micrófono
real y OpenAI en vivo. En **Testeo**, probá **Tiempo real** con voz baja
y pausas. Con **Súper activa** y el contexto de 90 s, preguntá por la
lluvia de hoy y después «¿Y mañana?». Revisá las decisiones en **Logs**.

Se reinició Here Dev en `fdaadd9` y se verificaron **Testeo**, **Tiempo real**
y **Asistencia** sin grabar. Pasaron 645 pruebas locales y se omitieron tres.
La [prueba de clasificación con OpenAI](docs/development/ACCEPTANCE.md#here-dev-question-classification)
falló y se agotaron las cuatro consultas autorizadas. Tras ajustar las
instrucciones, Halo reconoció la pregunta de temperatura. Quedan sin
verificar la respuesta web y el uso del micrófono.

En `5d09f95`, Halo reúne los pendientes de la grabación, las reuniones
del proyecto y su archivo de contexto opcional. En `5f9069d`, reconoce
cambios de tareas y acuerdos y revisa localmente la transcripción al
guardar. En **Testeo**, **Actualizar la memoria en vivo con IA** permite
enviar solo frases relevantes de la grabación actual que Halo no pudo
interpretar. La [verificación local](docs/development/ACCEPTANCE.md#here-dev-project-recall-and-live-memory)
terminó con 615 pruebas aprobadas y dos omitidas, sin red ni micrófono.

Se reinició Here Dev en `66b6fe4` con **Testeo**, **Tiempo real** y
**Asistencia** activos, sin grabar. Halo reconoce más formas de preguntar
por pendientes, distingue el período al consultar lluvia y acorta datos
puntuales sin recortar listas. Pasaron 457 pruebas y se omitieron dos
con proveedor. La [consulta de lluvia](docs/development/ACCEPTANCE.md#here-dev-task-recall-and-rain)
usó texto sintético antes del último ajuste de períodos. Queda probar
con el micrófono. Se mantienen los límites por hora y la versión instalada.

Se reinició Here Dev en `4503d32` con **Testeo** listo, sin iniciar
una grabación. En clima y gastronomía, **Fuentes** permite elegir entre
páginas consultadas cuando falta una cita directa. La
[prueba de clima](docs/development/ACCEPTANCE.md#here-dev-web-sources)
recibió ocho páginas para Montevideo. Tras los últimos ajustes pasaron
557 pruebas locales y se omitieron las dos que usan el proveedor.

En `2963e11`, probá **Tiempo de lectura** con un dato y una lista.
Halo ajusta la duración al texto, acorta el clima y evita repetir la
pregunta. Los pendientes se consultan localmente. El permiso para usar
frases de esta reunión con IA viene desactivado. En la
[selección ampliada](docs/development/ACCEPTANCE.md#here-dev-reading-recall-and-judge)
pasaron 515 pruebas y se omitió una. El juez acertó 6 de 7 controles
en vivo. Al reutilizar sus veredictos con un filtro local, el conjunto
acertó los 7 controles.
Se agotaron las cuatro consultas autorizadas para esta prueba.

En `3f2feec`, Halo reconoce algunas dudas indirectas con la web habilitada.
Probá cerrar una respuesta con **×** y activar o detener la asistencia
desde el aro durante la grabación y en pausa. Pasaron las 436 pruebas
de la [selección ampliada](docs/development/ACCEPTANCE.md#here-dev-indirect-questions-and-controls).
mypy mantiene el error previo de `_requests` en `src/ui/app.py:51`.

En `f175e26`, Halo tiene un borde más grueso y ondas más visibles.
Probar consultas sobre acuerdos y precios del proyecto y revisar los
títulos sugeridos. Las [pruebas sintéticas](docs/development/ACCEPTANCE.md#here-dev-halo-and-project-recall)
también cubren respuestas web con varias partes de texto.

En `3771589`, **Cápsula** se abre hacia el centro de la pantalla sin
mover Halo. El engranaje de **Asistencia** permite ajustar por proyecto
el máximo por hora y el tiempo de lectura. Queda probar estos ajustes
y los enlaces con audio real. Ver las
[pruebas locales](docs/development/ACCEPTANCE.md#here-dev-halo-capsule).

En `ba6df8b` se amplió la cola de arranque de Tiempo real y se agregaron
eventos de conexión, saturación y transcripción alternativa. Al probar
capturas consecutivas, revisar **Logs** desde el inicio de cada una.
Se [reprodujo una saturación](docs/development/ACCEPTANCE.md#here-dev-realtime-startup)
con audio sintético. Queda por confirmar la causa de las capturas reales.

En `b025d30`, **Yes** vuelve a confirmar la cancelación desde Captura
y Halo. [Las pruebas del diálogo](docs/development/ACCEPTANCE.md#here-dev-cancellation)
incluyen el descarte de la grabación y la cancelación recuperable del procesamiento.

En `30ae801`, **Asistencia** se activa o desactiva con un clic por
proyecto. La tilde violeta indica que está habilitada. El engranaje
contiguo abre sus preferencias e historial. El del selector de modos
abre los ajustes de captura. Ver las [pruebas de los controles](docs/development/ACCEPTANCE.md#here-dev-capture-controls).

El [diagnóstico de Halo](docs/development/HERE_ASSISTANT.md#halo-diagnostics)
distingue la recepción de texto, el análisis y los motivos de descarte.
En `52e23fc`, Clima pide una página pública de pronóstico por hora.
El código histórico `citation_rejected` no identifica la causa exacta.
Si vuelve a ocurrir, revisá la hora y el nuevo motivo en **Logs**.
Se completaron las [tres consultas autorizadas](docs/development/ACCEPTANCE.md#here-dev-weather-citations).
No hay más consultas al proveedor autorizadas para esta prueba.
Antes de integrar, investigá el fallo intermitente de validación de una
ruta auxiliar de SQLite en `test_ui_delete_ack.py` al eliminar una reunión.
Ver el [registro de pruebas locales](docs/development/ACCEPTANCE.md#here-dev-local-preview)
y el [plan del hito](docs/MILESTONE_5_PLAN.md).

## Integración de Windows · 0.5.0 de prueba

La integración conserva **0.5.0** por pedido del usuario. No crear
etiqueta ni publicar 1.0.0. Los PR #45, #46 y #47
entraron con el [PR #48](https://github.com/srodriguez-lefebre/here/pull/48)
en `bd77232`. El [PR #40](https://github.com/srodriguez-lefebre/here/pull/40)
integró `07633c6` en `96f7561`. Esa revisión de origen corresponde
a la instalación de Windows.

En **Biblioteca**, **Eliminar** actúa solo sobre la reunión abierta.
El diálogo propone **Cancelar** y la limpieza pendiente se reintenta en
**Ajustes**. El borrado integral restablece General y los permisos de Halo.
En `6f9d749` también se actualizan las sesiones recuperables y el reintento
de **Captura**. En las [pruebas de nivel 2](docs/development/ACCEPTANCE.md#desktop-deletion-checks--2026-12-19)
con datos sintéticos pasaron 79 casos en una corrida y 75 en otra.
La segunda omitió tres controles de empaquetado.

El [SPEC](docs/development/M5_RELEASE_SPEC.md) y el
[PLAN](docs/development/M5_RELEASE_PLAN.md) conservan los requisitos de
publicación. Antes de publicar hay que fijar otro candidato y verificarlo
en Windows 11 limpio, incluida la actualización desde el 0.2.0 original. La prueba de dos
horas sigue **omitida por ruling 5**.

## Preview integrada en main · 2026-12-19

La [entrega coordinada](docs/development/DELIVERY.md#windows-integration)
y las [verificaciones de la Preview](docs/development/ACCEPTANCE.md#here-preview)
corresponden a `ba8b466`. Para retomar, leé los contratos de
[Asistencia](docs/development/HERE_ASSISTANT.md),
[Proyectos](docs/development/HERE_PROJECTS.md) y [Grabación](docs/development/HERE_RECORDING.md).
La [guía de prueba](README.md#integrated-windows-preview) describe las
opciones de red y la copia automática del catálogo antes de migrar a v4.

## Biblioteca · GUI-3

**Biblioteca** reúne las sesiones recuperables y los errores de recuperación.
**Captura** conserva el reintento de la sesión actual. El lector permite
copiar la revisión visible y volver a la lista sin perder los filtros.
Pasaron 152 pruebas locales con datos sintéticos, nivel 2. La
[entrega de Biblioteca](docs/development/DELIVERY.md#gui-3--library)
enlaza el PR y sus verificaciones.

## Actualización de Windows con Halo

La rama `codex/m5-halo-update` conserva la corrección de bloqueos del diario
de recuperación de la compilación instalada `895af31`. Ambas compilaciones
son 0.5.0 sin firma. El [registro de integración](docs/development/DELIVERY.md#halo-windows-update)
enlaza el PR de esta actualización.

## Halo integrado · GUI-2

El [PR #42](https://github.com/srodriguez-lefebre/here/pull/42) se integró
en `79905da` con el mismo árbol que la revisión aprobada `8fbf4e1`.
**Iniciar** empieza a grabar y **Personalizar Halo** permite ajustar el
color y la transparencia antes o durante la grabación.

**Nivel 2.** Pasaron 2.452 pruebas locales con 22 omisiones. En GitHub
pasaron 2.368 con 106 omisiones al repetir la suite sobre el mismo código.
Se verificaron el paquete 0.5.0 sin firma y el flujo de Halo con audio
sintético. El detalle figura en [ACCEPTANCE.md](docs/development/ACCEPTANCE.md#gui-2--halo).

## Rediseño de escritorio integrado · GUI-1

El [PR #41](https://github.com/srodriguez-lefebre/here/pull/41) se integró
en `4afc50c`. **Nivel 2.** Pasaron la suite de Windows y la verificación
del paquete 0.5.0. Para probar la selección de fuentes, el monitor y el
indicador flotante con audio simulado, usá `here-gui-preview`.

## Historial de M5 C · Preparación del candidato anterior

El relevo R14 se mergeó en `ca318d48d06ba57a1b208e3e67ac01fc571892cf`
a las 14:41:37 de Montevideo. Su árbol coincide con el head `c03d8c4`,
aprobado por `m5_c_r14_independent_sol`. Copilot se omitió por R64.
La suite Windows aprobó 2.340 casos y omitió 106 en 1.126,62 s. Conserva
el nivel 1 del producto. El relevo y el paquete de 0.5.0 tienen nivel 2.
[PR #39](https://github.com/srodriguez-lefebre/here/pull/39)
· [CI 46702130550](https://github.com/srodriguez-lefebre/here/actions/runs/46702130550/job/142838246136)
· [Paquete 46702130428](https://github.com/srodriguez-lefebre/here/actions/runs/46702130428/artifacts/15517179647).

Los contratos de esa etapa fueron `docs/development/M5_RELEASE_SPEC.md` y
`docs/development/M5_RELEASE_PLAN.md`. El trabajo de C partió de
`ca318d4`, con GPT-6.2 Sol y worktrees independientes.

| Frente | Responsable | Rama y worktree |
| --- | --- | --- |
| Integración, workflow, versión y lockfile | Orquestador | `codex/m5-release`, `m5-release-group/here` |
| T4, distribución, probes y Acerca de | Chat `01a22d1d-191a-7481-b7c4-f6ecc89a4ccc` | `codex/m5-release-t4`, `m5-release-t4/here` |
| T5, R93 y accesibilidad | Chat `01a1af04-e779-7363-be61-c840651b0b18` | `codex/m5-release-t5-settings`, `m5-release-t5-settings/here` |
| T5, upgrade e inventario de preservación | Chat `01a1af04-b158-75a2-8933-98783880f3e8` | `codex/m5-release-t5-upgrade`, `m5-release-t5-upgrade/here` |
| R19, entorno del helper y arnés de captura sintética | Chat `01a1af04-b158-75a2-8933-98783880f3e8` | `codex/m5-release-r19-helper-env`, `m5-release-r19-helper-env/here` |
| Ledger y matriz de evidencia | Chat `01a22ec0-e793-7043-ac0e-df2c72e3cfba` | `codex/m5-release-evidence`, `m5-release-evidence/here` |

- **Nivel 2.** El paquete preliminar T4 en `19f5dbc` verificó los probes
  FTS5 y Qt Multimedia, SQLite v2, el wheel no editable, el ciclo de
  instalación y la concordancia del aviso externo con el instalado.
  [Paquete 0.5.0 preliminar](https://github.com/srodriguez-lefebre/here/actions/runs/46708881414/artifacts/15522955307)
- **Nivel 2.** El foco `m5-c-r93-green-d7161e8` pasó 20 casos en 41,43 s.
  Incluye confirmación, conservación de datos ajenos, reintento y
  accesibilidad. Ajustes difiere la carga de reuniones durante el
  borrado integral para que no compita con la admisión exclusiva.
  Acerca de pasó cinco casos y el arnés de upgrade pasó 23, con dos
  omisiones por privilegios de symlink, en sus respectivas corridas.
- **Pendiente.** Suite completa, gates del candidato exacto 1.0.0,
  control instalado de selección de dotenv y protocolo de nivel 3.
  La prueba de dos horas queda **omitida por ruling 5**.

El orquestador conserva la única ventana local de tests y builds Windows
y serializa esquema, `pyproject.toml`, `uv.lock` y versión. El foco integrado
`m5-c-integration-regressions-e1e92f5` pasó 192 casos y omitió nueve por
privilegios de symlink en 293,44 s, **nivel 2**. Incluyó catálogo, borrado
seleccionado e integral, traslados, accesibilidad y el arnés de upgrade.

Las correcciones pedidas por las revisiones de `d7161e8` y `11c9052`
pasaron el foco Windows `m5-c-r93-review-green-6f82e88`, con 128 casos y
seis omisiones por symlinks en 171,93 s, **nivel 2** y GO independiente.
El reinicio conserva un backup ajeno aunque el catálogo estuviera
vacío. El borrado retira el registro local de exportación bajo custodia
verificada y conserva los bytes del temporal externo.

El arnés R19 detectó que el helper de audio heredaba el entorno de la
interfaz. El RED `m5-c-r19-helper-red-1de7487` reprodujo la herencia de
los dos centinelas sintéticos en captura, dispositivos y diagnóstico
de señal. El filtro, integrado en `cb9ccdd`, pasó las tres llamadas
al proceso hijo real y el foco de 60 casos, con tres omisiones por
prerrequisitos de wheel y bundle, **nivel 2**. El cambio anterior a 1.0.0 quedó
en `a5a6c77`. El lock conserva las dependencias y verificó con Python
3.13.15. La revisión independiente de `d36426f` dio GO de código.

En `94b33a3` se verificaron la variante de instalación, el CI de
Windows, el paquete y una consulta de texto sintético al proveedor.
La [evidencia de esa revisión](docs/development/ACCEPTANCE.md#previous-pr-40-candidate)
queda como antecedente. La instalación limpia y el control de dotenv
siguen pendientes para la entrega.

Los recibos y arneses locales, incluido el control instalado R94/R96,
quedan en `m5-release-p0-prep` y `m5-b-windows-foci-20261130`.

## Historial del relevo de M5 C

El PR #38 se mergeó el 2026-12-01 a las 14:14:44 de Montevideo en
`b4f07a531ba01068c4e7bececd5f87b4d18060a4`. El segundo padre
`05ed02bb9679c48f8c20bbb94fbaa2c21aebfc2f` recibió GO independiente
de `m5_b_group_independent_sol`. El árbol mergeado coincide con el
revisado. Copilot se omitió por ruling 64.
[PR #38](https://github.com/srodriguez-lefebre/here/pull/38)

- **Nivel 1 y 2.** La suite completa de Windows aprobó 2.340 casos y
  omitió 106 en 1.052,83 s. Pasaron la publicación del ZIP en el mismo
  volumen y en un volumen distinto, la cita del historial y los cuatro
  arranques minimizados. [CI 46697090181](https://github.com/srodriguez-lefebre/here/actions/runs/46697090181/job/142819974905)
- **Nivel 2.** El artefacto de 0.5.0 pasó el control del AppId estable
  con inicio, cierre, reinstalación y desinstalación que preservan el
  canario. Se verificaron 776 entradas y 110 casos de SQLite nativo,
  incluidos los tokens v2 y el fallback. El benchmark exacto con el DLL
  embarcado dio 365,214430 ms p95 y 8,8512 ms de heartbeat máximo.
  [Paquete 46697090102](https://github.com/srodriguez-lefebre/here/actions/runs/46697090102/artifacts/15514663107)
- **Nivel 3 pendiente.** M5 C debe producir y fijar el candidato 1.0.0,
  ejecutar el protocolo en Windows limpio y verificar la actualización
  sobre el instalador original de 0.2.0. La prueba de dos horas queda
  **omitida por ruling 5**.

El relevo R14 de C fija el SPEC y el PLAN al merge efectivo de B. Los
frentes de implementación esperan el merge documental y el despacho del
orquestador. Los worktrees se ubican bajo `C:/Users/savar/.codex/worktrees/`.

| Frente | Responsable | Rama y worktree |
| --- | --- | --- |
| Integración del relevo, STATUS y gates | Orquestador | `codex/m5-release-handoff`, `m5-release-handoff/here` |
| SPEC y PLAN de C, luego T4 de distribución | Chat `01a22d1d-191a-7481-b7c4-f6ecc89a4ccc`, Sol | `codex/m5-release-prep`, `m5-release-prep/here`; reserva `m5-release-t4/here` para T4 |
| Checklist de B y criterios de portabilidad, luego arnés T5 de upgrade | Chat `01a1af04-b158-75a2-8933-98783880f3e8`, Sol | `codex/m5-b-closeout-prep`, `m5-b-closeout-prep/here`; reserva `m5-release-t5-upgrade/here` |
| R93 en Ajustes y accesibilidad T5 | Chat `01a1af04-e779-7363-be61-c840651b0b18`, Sol | Reserva `codex/m5-release-t5-settings`, `m5-release-t5-settings/here` |
| DELIVERY y ACCEPTANCE de B, luego evidencia C | Chat `01a22ec0-e793-7043-ac0e-df2c72e3cfba`, Sol | `codex/m5-b-closeout-ledger`, `m5-b-closeout-ledger/here`; reserva `m5-release-evidence/here` |

El orquestador serializa el cambio de versión, lockfile, migraciones y la
ventana de pruebas Windows local. Los briefs y el protocolo se prepararon
a partir de los contratos y del kit sintético verificado.

### Registro del merge de M5 A

El PR #36 se mergeó en `a417059dcd5075536da431df76a8d9f3d6b03e9a` el
1 de diciembre de 2026 a las 12:11:31 de Montevideo. El segundo padre
`4565d628779f0d7ac879de2314087e0931ffb2a5` recibió GO de
`m5_a_hosted_independent_sol`. Copilot se omitió por ruling 64.
[PR #36](https://github.com/srodriguez-lefebre/here/pull/36)

- **Nivel 1 y 2.** La suite Windows offscreen del head revisado pasó
  2.140 casos y omitió 106 en 666,30 s. [CI 46666741965](https://github.com/srodriguez-lefebre/here/actions/runs/46666741965/job/142710649070)
- **Nivel 2.** Pasaron la instalación automatizada 0.5.0 con AppId
  estable, el arranque desde Inicio, el rechazo del reemplazo con la app
  activa, el cierre en reposo, la reinstalación y la desinstalación
  con preservación del canario sintético. También pasaron SQLite v2 y
  Qt Multimedia. R99 fija el perfil sintético aislado para el cierre
  en reposo. [Paquete 46666742024](https://github.com/srodriguez-lefebre/here/actions/runs/46666742024/job/142710649201)
- La suite local del mismo head se interrumpió al 39 % con causa
  indeterminada y sin JUnit. La corrida local separada del wheel exacto
  pasó 2/2. DELIVERY y ACCEPTANCE guardan los recibos y los fallos históricos.

En el relevo histórico de M5 A, R14 exigía anclar el SPEC y PLAN de B
al merge efectivo de A y mergear el contrato antes de integrar B.
El PR documental #37 completó ese paso en `9f0cfd8`. Los canarios
integrados A+B de privacidad y borrado seleccionado pasaron en Windows
local. En ese checkpoint seguían pendientes la suite completa, CI y paquete hospedados
sobre el head exacto del PR de producto. M5 C conserva la aceptación
de nivel 3 del primer inicio instalado, la instalación limpia y la
actualización desde 0.2.0 con el candidato exacto 1.0.0.
La prueba de dos horas queda **omitida por ruling 5**.

Checkpoints de los frentes al momento del relevo de A.

| Frente | Rama y checkpoint |
| --- | --- |
| Chat A · cierre del PLAN de Ajustes | `codex/m5-a-plan-closeout`, `3222422`. |
| Chat B · fuente de portabilidad | `codex/m5-b-partial-answer-adapters-green`, `cf1e599`, 28/28 en el foco Windows. En el foco de volúmenes `bb8f5dd` pasó el mismo volumen y se omitió el segundo por falta de otro volumen temporal autorizado. |
| Chat B · contrato y fixtures | `codex/m5-b-root-contract-delta`, contrato `324bffb`. Canarios `c7c5c22` y `accab21`, historial mixto `a9ef4fd` y destino ocupado `7881dc0` esperan la corrida A+B. |
| Chat C · lanzamiento | `codex/m5-release-prep`, `812a945`, protocolo y kit sintético. |
| Chat de borrado nativo · portabilidad | `codex/m5-b-portability-product-docs`, `d653661`; fixture de limpieza `db9a8d0`. |


## Checkpoint histórico de M5 A tras la primera suite integrada

La suite `m5-a-full-38a987f-02` dio 2.118 pases, dos fallos Qt,
121 omisiones y cero errores. Pasaron los dos smokes del wheel 0.5.0
no editable. Los dos casos Qt pasan aislados y fallan tras el caso de
salida que espera terminal y finalización. Ambas mudanzas activan el
destino. El RED instrumentado confirmó que la aplicación despachó la
salida con el método Qt oculto por un spy de prueba. La repetición de
47 casos tras corregir los spies pasó. La causa del fallo previo de
activación sigue sin confirmación. R98 tuvo un RED de cancelación en
`1801363` y GO de código y foco Windows de nivel 2 en `4b43349`
(94 pases, una omisión por symlink). A verifica el candidato integrado.
El nivel 1 y los gates hospedados siguen pendientes.

| Frente | Rama y worktree bajo `C:/Users/savar/.codex/worktrees/` | Relevo |
| --- | --- | --- |
| Chat A · cancelación durante publicación | `codex/m5-a-move-cancel-before-replace-red`, `m5-a-move-cancel-before-replace-red/here` y `codex/m5-a-move-cancel-before-replace-green`, `m5-a-move-cancel-before-replace-green/here` | RED `1801363`, GREEN `4b43349`. |
| Chat B · respuestas portables | `codex/m5-b-answers-contract-controls-red`, `m5-b-answers-contract-controls-red/here` | `c0423a8` sobre `e8d4ed5`, revisión estática aprobada y 4/4 Windows, nivel 2. |
| Chat B · historial mixto | `codex/m5-b-native-portable-retry-fixture`, `m5-b-native-portable-retry-fixture/here` | Fixture `a9ef4fd`, revisión estática aprobada. Verificación de traslado y borrado con A+B. |
| Chat A · adaptadores de B | `codex/m5-b-partial-answer-adapters-red`, `m5-b-partial-answer-adapters-red/here` | RED `de5e131`. GREEN `cf1e599`, 28/28 en 21,31 s de pytest, nivel 2 y GO propio, en `codex/m5-b-partial-answer-adapters-green`, `m5-b-partial-answer-adapters-green/here`. |
| `m4_product_contract_review_sol` · contrato de B | `codex/m5-b-root-contract-delta`, `m5-b-root-contract-delta/here` | `324bffb`. Reanclar el PR documental al merge efectivo de A. |
| Chat D · documentación de B | `codex/m5-b-portability-product-docs`, `m5-b-portability-product-docs/here` | README y arquitectura de portabilidad. |
| Chat C · release | `codex/m5-release-prep`, `m5-release-prep/here` | Plan `812a945`. Verificación espera A+B y el candidato exacto. |

## M4 cerrado en 0.5.0

El PR de M4 B entró a main a las 15:00:40 de Montevideo como
ad110ccf8424bce9fceca25b518ab3388c738999. El segundo padre y la fuente
del paquete corresponden al head revisado d852d967c1ea18a9f901751b55329181a2691b29.
Copilot se omitió por ruling 64. [PR #34](https://github.com/srodriguez-lefebre/here/pull/34)

- **Nivel 1.** Revisión independiente del grupo sobre d852d96. La suite local
  integrada sobre e15b144 pasó 1.886 casos y omitió 122.
- **Nivel 2.** Windows CI sobre d852d96 pasó 1.902 casos, omitió 106 y
  construyó el wheel y el sdist 0.5.0. El paquete sobre el mismo head pasó
  la batería de distribución, Qt Multimedia, SQLite v2 e instalación
  automatizada con datos sintéticos. [CI](https://github.com/srodriguez-lefebre/here/actions/runs/46476864478) ·
  [Artefacto Windows 0.5.0](https://github.com/srodriguez-lefebre/here/actions/runs/46476864901/artifacts/15405767152)
- **Nivel 3.** El smoke opt-in R19 sobre 688a49c usó texto sintético con
  gpt-6-luna. El proveedor informó 542 tokens de entrada y 60 de salida.
  La instalación en Windows limpio y el upgrade de M5 siguen pendientes.
- La prueba de dos horas queda **omitida por ruling 5**.

## Desarrollo histórico de M5 antes del merge de A

M5 A trabaja sobre el contrato del [PR #35](https://github.com/srodriguez-lefebre/here/pull/35),
merge `b5e95da`. En su rama de desarrollo, el foco de T1 sobre `88255ce`
pasó 241 pruebas y omitió una por privilegios de symlink. Acredita nivel 2
para los ajustes fijos de R86, la continuidad de la fuente `.env` (R87),
el traslado, el borrado de la reunión seleccionada en las copias
verificadas (R88/R91), los logs y el diagnóstico. El foco posterior de
`43e6da9` pasó 9/9 para logging y traslado.

En T2, el foco integrado de instancia única y bandeja en `83cedc9` pasó
59/59. El smoke Qt sobre fuente en `faa7e90` pasó 3/3, incluidos los
controles de fallo de IPC y bandeja. Ambos aportan nivel 2 local. Quedan
pendientes la suite completa del grupo, su revisión final y los checks del
head que se presente a GitHub.

La revisión independiente de `61571b9` pidió cinco correcciones. En Windows,
`558dae0` pasó 58/58 para R94 y R96, con directorios temporales y modo frozen
simulado. Un recibo del primer traslado acredita una fuente `.env` de usuario.
Una referencia histórica sin esa prueba usa el `.env` fijo por usuario, sin
inspeccionar la biblioteca anterior ni reescribir los ajustes. `HERE_ENV_FILE`
mantiene su prioridad. La CLI pasó 23/23 en `2328acc`, el aviso de ubicación
pasó 9/9 en `9079a9e` y las vistas de inteligencia pasaron 9/9 casos y 14/14
regresiones en `2e9077d`. Para R95 se reprodujeron cuatro fallos con capturas
sintéticas en `46a5669` y la omisión de la copia pendiente en Ajustes en
`86b65c6`. El candidato `e4f4e83` pasó 54 casos y omitió uno por permisos
de symlink. La revisión independiente verificó el origen de los archivos y
el reintento. El foco cubrió grabaciones propias tras dos traslados y conservó
el original importado de control. Todos estos focos son de nivel 2.

La revisión del grupo encontró dos casos adicionales de recuperación.
El reintento fallido o cancelado y la conservación de la revisión activa
pasaron 56/56 en `c431b02`. La captura recuperada después de reiniciar
y el cierre tras encontrar SQLite ocupado pasaron 26/26 en `a3ea9c3`.
La corrida conjunta de `793ddb2` pasó 45 pruebas y omitió una por permisos
de symlink en 225,098 s de JUnit. Incluyó la indisponibilidad de SQLite
hasta después de reiniciar. Son verificaciones automáticas de nivel 2
sobre fuente Windows. Ruff y formato pasaron en los 74 archivos Python del
grupo. La comparación de mypy con `b5e95da` retiró dos errores y agregó cero.
En ese mismo candidato, la revisión pidió cubrir el dispositivo que guarda
muestras y falla antes de que el controlador reciba el handle. `b8c7395`
reprodujo el defecto en la raíz activa y tras el traslado. El foco de la
corrección `e395b30` pasó 18/18 y obtuvo revisión independiente. Son
pruebas de nivel 2 con muestras sintéticas. En el integrado `da38ca0`,
los 77 archivos Python modificados pasaron Ruff y formato. La suite de
grupo, su revisión final y los gates de GitHub se verifican por separado.

M5 B conserva el adelanto de portabilidad en `e8d4ed5`. Los focos de
exportación e importación de respuestas completas, historial con pregunta
original (R89), exclusión de caché, supresión y caída del importador
tienen evidencia parcial de nivel 2. La integración con la raíz activa,
los adaptadores pendientes y los canarios de privacidad y borrado de
los criterios 3, 5 y 13 siguen abiertos. El siguiente PR documental parte
del SPEC y PLAN preparados en `d4d8850` y se reancla al merge de A.
R92 permite la reimportación explícita de respuestas tras perder el catálogo.
El paquete portable conserva la procedencia importada. La prueba de pertenencia
para borrar originales propios de R95 queda en la biblioteca que la generó.

M5 C espera A y B. Por R93, la acción confirmada «Borrar mis datos»
alcanzará la biblioteca activa y todas sus copias administradas
verificadas. Se conservan credenciales y archivos ajenos. La desinstalación
conserva los datos. El 0.2.0 original de M1 está disponible para el
upgrade. Su setup tiene SHA-256
`7474cb69e2584dc6c04cb7c1926e89a8835754f7c107240339f0808952df4943`.
La instalación limpia y el upgrade requieren el candidato exacto 1.0.0 y
su corrida de nivel 3.
[Artefacto original 0.2.0](https://github.com/srodriguez-lefebre/here/actions/runs/37153737648/artifacts/11284653479)

## Orden de grupos

| Grupo | SPEC y PLAN en docs/development | Estado |
| --- | --- | --- |
| M2 A | M2_CATALOG | [Merge #21](https://github.com/srodriguez-lefebre/here/pull/21) |
| M2 B | M2_LIFECYCLE | [Merge #25](https://github.com/srodriguez-lefebre/here/pull/25), 0.3.0 |
| M3 A | M3_SEARCH | [Merge #28](https://github.com/srodriguez-lefebre/here/pull/28), contrato #29 |
| M3 B | M3_LIBRARY | [Merge #30](https://github.com/srodriguez-lefebre/here/pull/30), 0.4.0 |
| M4 A | M4_GROUNDED | [Merge #32](https://github.com/srodriguez-lefebre/here/pull/32), a626190 |
| M4 B | M4_PRODUCT | [Merge #34](https://github.com/srodriguez-lefebre/here/pull/34), ad110cc, 0.5.0 |
| M5 A | M5_SETTINGS | [Merge #36](https://github.com/srodriguez-lefebre/here/pull/36), a417059, niveles 1 y 2 |
| M5 B | M5_PORTABILITY | [Merge #38](https://github.com/srodriguez-lefebre/here/pull/38), `b4f07a5`, niveles 1 y 2 |
| M5 C | M5_RELEASE | Integración del [PR #40](https://github.com/srodriguez-lefebre/here/pull/40) en 0.5.0. Certificación pendiente en Windows 11 limpio |

## Ramas, chats y reanudación

Los worktrees de la tabla se ubican bajo C:/Users/savar/.codex/worktrees.
Los chats activos para M5 usan GPT-6.2 Sol. El orquestador controla
responsabilidades por archivo, la ventana de pruebas de Windows, los
contratos compartidos, las migraciones, pyproject y versiones en serie.

| Frente | Rama y worktree | Responsable y checkpoint |
| --- | --- | --- |
| M4 B, cerrado | codex/m4-product, m4-product-group/here | Orquestador y chat 01a22d1d-191a-7481-b7c4-f6ecc89a4ccc. Head d852d96, merge ad110cc |
| M5 A, ajustes y runtime | `codex/m5-settings`, `m5-settings-group/here`. Integración de T2 en `codex/m5-t2-integration`, `m5-t2-integration/here` | Chat `01a1af04-e779-7363-be61-c840651b0b18`, pruebas Windows locales y código. Orquestador para la revisión del grupo y el merge |
| M5 A, smoke de IPC y bandeja | `codex/m5-a-t2-packaged-runtime`, `m5-a-t2-packaged-runtime/here` | Chat `01a22d1d-191a-7481-b7c4-f6ecc89a4ccc`, entrega `faa7e90` para T2 |
| M5 A, originales de grabación | `codex/m5-a-native-delete-red` y `codex/m5-a-native-delete-green`, worktrees homónimos | Chat `01a22ec0-e793-7043-ac0e-df2c72e3cfba`. R95 alcanza los originales propios verificados en activa y copias registradas. Los originales importados quedan preservados |
| M5 A, recuperación y contención | `codex/m5-a-managed-recovery-fix`, `m5-a-managed-recovery-fix/here`. Tests en `codex/m5-a-recovered-originals-red` y `codex/m5-a-capture-unavailable-test`, worktrees homónimos | Orquestador para la corrección, chat C y `m5_capture_offline_red_sol` para los tests, `m5_settings_group_review_sol` para la revisión. Fuente integrada `793ddb2` |
| M5 A, fallo temprano del dispositivo | `codex/m5-a-native-start-failure-red` y `codex/m5-a-native-start-failure-green`, worktrees homónimos | Chat `01a22ec0-e793-7043-ac0e-df2c72e3cfba`. RED `b8c7395`, corrección `e395b30` aprobada y verificada en el foco Windows |
| M5 B, portabilidad | `codex/m5-b-post-m3-integration`, `m5-b-post-m3-integration/here` | Chat `01a1af04-b158-75a2-8933-98783880f3e8`, adelanto en `e8d4ed5` |
| M5 B, contrato y fixtures | `codex/m5-b-contract-for-main`, `m5-b-contract-for-main/here`. Fixtures en `codex/m5-privacy-canary-fixture` y `codex/m5-selected-delete-canary-fixture`, worktrees homónimos | Mismo chat. `c7c5c22` y `accab21` están revisados estáticamente. La corrida integrada requiere los grupos A y B |
| M5 C, preparación | `codex/m5-release-prep`, `m5-release-prep/here`. Fixture en `codex/m5-release-acceptance-fixture`, `m5-release-acceptance-fixture/here` | Chat `01a22d1d-191a-7481-b7c4-f6ecc89a4ccc`. El orquestador coordina los artefactos y la máquina limpia |

Los JUnit y los recibos se conservan en `m5-settings-20261130-01` y
`m5-b-windows-foci-20261130` dentro de la carpeta de evidencia de Here.
La prueba de dos horas sigue **omitida por ruling 5**.
