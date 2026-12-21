# Hito 5 — Producto cotidiano

Base al 2026-11-30, con M4 cerrado en `ad110ccf8424bce9fceca25b518ab3388c738999`.
El ruling 20 reemplaza la pausa del ruling 15. M5 A empezó tras el merge
del contrato de ajustes en el PR #35. El diseño acordado se detalla
en las secciones 7, 8 y 9 de
[`PRODUCT_DESIGN.md`](development/PRODUCT_DESIGN.md) (ruling 3).

### Prueba local de Ajustes y Biblioteca · 2026-12-20

En Here Dev, comprobar que **Guardar y cerrar** mantenga abierto el
diálogo ante un error y que **Cancelar** descarte las preferencias en
edición. En una biblioteca temporal, seleccionar varias reuniones y
abrir el menú con clic derecho. Probar ZIP con y sin audio, Markdown
numerados y un Markdown conjunto en el orden visible. Verificar la
confirmación única de borrado con **Cancelar** predeterminado. Ver las
[pruebas de selección](development/ACCEPTANCE.md#here-dev-settings-and-library-selection).

### Prueba local de Halo · 2026-12-20

Con respuestas simuladas, verificar que Halo clasifique solo la pregunta
final y consulte la memoria local para recuperar pendientes. La búsqueda
web requiere permiso y una segunda consulta disponible para la misma
tarjeta. Se agotaron las cuatro consultas autorizadas para la
[prueba con proveedor](development/ACCEPTANCE.md#here-dev-question-classification).

En **Testeo**, combinar una tarea del archivo de contexto, otra de una
reunión anterior y una nueva. Preguntar en singular qué tarea queda y
verificar las fuentes. Cerrar y reabrir una tarea, cambiar un presupuesto
y comprobar el resultado al guardar y volver a consultar. Con el proveedor
simulado, verificar que la IA en vivo requiera permiso propio y que el
archivo y el historial sigan locales. Ver las
[pruebas de memoria](development/ACCEPTANCE.md#here-dev-project-recall-and-live-memory).

En **Testeo**, registrar dos tareas de ejemplo y dar una por resuelta.
Preguntar de distintas maneras qué queda por hacer. Comprobar que Halo
recupere la tarea abierta sin enviar las tareas explícitas al proveedor.
Con respuestas simuladas, distinguir «por la mañana», «mañana» y «pasado
mañana» al consultar lluvia. Verificar que un dato puntual conserve su
fuente y que una lista mantenga sus renglones. Ver las
[pruebas de pendientes y lluvia](development/ACCEPTANCE.md#here-dev-task-recall-and-rain).

El usuario evalúa los mensajes y la respuesta al audio real en
[Here Dev](../README.md#here-dev-on-windows). En Captura, **Asistencia**
guarda la elección del proyecto al hacer clic. Los dos engranajes
separan los ajustes de captura de las preferencias de asistencia.
Probar [Cápsula](development/ACCEPTANCE.md#here-dev-halo-capsule) con
Halo en cada mitad de la pantalla. Comprobar que el indicador mantiene
su posición al responder y al mostrar los pulgares. Ajustar el límite
por hora y el tiempo de lectura de las listas en **Preferencias**.
Comparar **Corto**, **Medio** y **Largo**. En cada opción, una lista
debe durar más que dos palabras. Con la IA desactivada, indicar una
tarea, preguntar «¿Hay algún pendiente?» y volver a consultar después
de marcarla como resuelta. Verificar que Halo responda sin repetir la
pregunta. La [prueba de contexto y juez](development/ACCEPTANCE.md#here-dev-reading-recall-and-judge)
agotó las cuatro consultas autorizadas. Repetir los controles sin red.

Cerrar una respuesta con **×**. Desde el aro, detener y reactivar la
asistencia en pausa. Verificar que la captura siga en pausa y que
**Captura** refleje la preferencia del proyecto. Las
[pruebas con web simulada](development/ACCEPTANCE.md#here-dev-indirect-questions-and-controls)
cubren dudas indirectas y pedidos explícitos sobre el mismo tema.
Probar el movimiento con voz y silencio. En un proyecto de prueba,
consultar un acuerdo, seguir su cita y revisar el título sugerido
después de una prueba de sonido.
La [confirmación de cancelación](development/ACCEPTANCE.md#here-dev-cancellation)
se verificó con diálogos reales de Qt y una captura simulada.
El acceso directo usa el árbol editable y guarda los datos en otro perfil.
Para investigar un fallo, comparar la hora con los eventos de **Logs**.
La [prueba de Clima](development/ACCEPTANCE.md#here-dev-weather-citations)
agotó las tres consultas autorizadas con una ciudad de prueba. Su alcance
fue la validación de la cita.
La [consulta adicional de clima](development/ACCEPTANCE.md#here-dev-web-sources)
devolvió ocho páginas sin cita directa. Probar con respuestas simuladas
que **Fuentes** permita elegir una página, que la cita directa conserve
su enlace y que Halo descarte respuestas web sin fuentes válidas.

La [prueba de arranque](development/ACCEPTANCE.md#here-dev-realtime-startup)
cubre dos fuentes, una conexión demorada y capturas consecutivas.
La [evidencia local](development/ACCEPTANCE.md#here-dev-local-preview)
corresponde a esta iteración. El paso a la versión instalada queda para
después del feedback y la indicación del usuario.

### Integración de prueba · 2026-12-19

Asistencia, Proyectos y Grabación entraron en `main` por el PR #48.
El [acuerdo de integración](development/DELIVERY.md#windows-integration)
incluye el PR #40 con versión **0.5.0**, sin etiqueta ni publicación.
La verificación del candidato anterior queda como antecedente. Para
publicar 1.0.0 siguen pendientes un candidato nuevo y la aceptación en
Windows 11 limpio, incluida la actualización desde el 0.2.0 original.

## Propósito

Que `here` pueda usarse todos los días sin fricción ni sorpresas: abrir sin credencial,
saber dónde están los datos y qué sale a la red, llevarse la memoria a otra máquina y
traerla de vuelta, dejar la aplicación en la bandeja si se quiere, instalar una versión
nueva sin perder nada, y borrar lo que se decida borrar sin que quede rastro en lo que
`here` administra. Es la productización de M1 a M4, no una capacidad nueva de memoria.

## Qué dejan M1 a M4 y qué falta

Lo que ya existe y M5 consume tal cual:

- De M1, real y cerrado: rutas por usuario en `%LOCALAPPDATA%/here` con `HERE_DATA_DIR`
  (`src/config/paths.py`), credencial opcional por `.env` (`src/config/settings.py`),
  preferencia de color en `QSettings` (`src/ui/preferences.py`), overlay con sus
  semánticas de cierre, acción `Salir` que detiene y guarda, mutex de aplicación para
  el instalador (`src/distribution.py`), entrada `--smoke-check`, pipeline PyInstaller
  onedir + Inno Setup por usuario (`packaging/`, `scripts/`,
  `.github/workflows/windows-package.yml`) con avisos, inventario y checksums.
- M2 cerró en 0.3.0 con catálogo SQLite, revisiones inmutables, operaciones
  recuperables, borrado íntegro y backups administrados.
  [PR #25](https://github.com/srodriguez-lefebre/here/pull/25)
- M3 cerró en 0.4.0 con biblioteca, búsqueda FTS5, aceleración nativa de
  búsqueda con cursores públicos v2, reproductor con seek y QtMultimedia en
  el paquete Windows. [PR #30](https://github.com/srodriguez-lefebre/here/pull/30)
- M4 cerró con el merge de #34 el 2026-11-30. M4 A entregó inteligencia
  con citas verificadas y M4 B incorporó persistencia, GUI y CLI en
  0.5.0. El árbol de `ad110ccf8424bce9fceca25b518ab3388c738999` coincide
  con el de `d852d967c1ea18a9f901751b55329181a2691b29`, aprobado en revisión
  independiente. El CI Windows `46476864478` pasó con 1.902 pruebas
  aprobadas y 106 omitidas. El paquete Windows `46476864901` pasó y
  publicó el artefacto `15405767152`. Se omitió Copilot por R64.
  La evidencia local registra 1.886 aprobadas y 122 omitidas en `e15b144`
  y 104 aprobadas del ajuste de tipos en `0709cbe`. El smoke opt-in R19
  de nivel 3 quedó acreditado en `688a49c` para su alcance sintético.
  [PR #32](https://github.com/srodriguez-lefebre/here/pull/32)
  [PR #33](https://github.com/srodriguez-lefebre/here/pull/33)
  [PR #34](https://github.com/srodriguez-lefebre/here/pull/34)
  [CI Windows](https://github.com/srodriguez-lefebre/here/actions/runs/46476864478)
  [Paquete Windows](https://github.com/srodriguez-lefebre/here/actions/runs/46476864901)
  [Artefacto 0.5.0](https://github.com/srodriguez-lefebre/here/actions/runs/46476864901/artifacts/15405767152)

M5 agrega las siguientes capacidades.

- Ajustes no secretos versionados en archivo y escritos de forma atómica.
- Primera ejecución que explique dónde se guardan los datos y qué usa red.
- Logs rotativos y redactados.
- Bandeja opcional, instancia única, lock de captura entre CLI y GUI, inicio opt-in.
- Exportación e importación portables con validación hostil.
- Verificación del paquete final con QtMultimedia y FTS5, pantalla Acerca de,
  prueba de actualización N→N+1 y matriz final de aceptación en Windows.

## Alcance

Entra en M5:

- Archivo de ajustes versionado con `data_dir`, `accent`, `close_to_tray`,
  `launch_at_login`, `intelligence_mode`, `intelligence_model`, nivel de log y política
  de retención manual; compatible con el `.env` existente; nunca copia credenciales.
- Pantalla de primera ejecución y pantalla de ajustes con uso de disco y borrado de
  reuniones seleccionadas por el flujo íntegro de M2.
- Cambio de raíz de datos como caso de uso explícito: detiene trabajos, copia,
  verifica, cambia la configuración y conserva rollback.
- Logs rotativos (10 MiB por archivo, tres archivos) sin transcript, preguntas,
  prompts, nombres de participantes, encabezados ni secretos; exportación de
  diagnóstico bajo acción explícita que enumera lo que incluye.
- Bandeja opcional, instancia única de GUI, lock de captura por usuario y raíz, inicio
  al iniciar sesión opt-in y reversible, salida segura con trabajo activo.
- Formato `.here.zip` versionado, exportación con snapshot consistente y progreso,
  importación validada en staging publicada por las operaciones recuperables de M2.
- Build empaquetado con multimedia y sonda de FTS5, pantalla Acerca de, procedimiento
  de actualización documentado, prueba N→N+1, pruebas Qt, accesibilidad y matriz final.
- Versión 1.0.0 al cerrar (ruling 9).

No entra en M5:

- Sincronización en nube, cuentas, telemetría remota, actualizador automático,
  descarga o ejecución silenciosa de binarios.
- Cifrado propio de la biblioteca; se documenta la protección del usuario de Windows
  y la compatibilidad con el cifrado de disco del sistema.
- Integraciones con calendario, correo o videollamadas.
- Retención o purga automáticas; la retención es indefinida con borrado manual.
- Servicio de Windows o proceso residente distinto de la bandeja opt-in.
- Rediseño del overlay o de la marca (ruling 8).

## Grupos de PR

Tres grupos, cada uno con su SPEC y PLAN en `development/`, revisables por separado.

| Grupo | Tareas del diseño | Documentos | Estado |
|---|---|---|---|
| A. Ajustes y runtime | 1 ajustes, rutas, primera ejecución, diagnóstico · 2 bandeja, instancia única, inicio opt-in, salida segura | `M5_SETTINGS_SPEC.md`, `M5_SETTINGS_PLAN.md` | [PR #36 mergeado](https://github.com/srodriguez-lefebre/here/pull/36) en `a417059`, revisión independiente y gates Windows aprobados en `4565d62` |
| B. Portabilidad y privacidad | 3 exportación e importación validadas, con y sin audio | `M5_PORTABILITY_SPEC.md`, `M5_PORTABILITY_PLAN.md` | [PR #38 mergeado](https://github.com/srodriguez-lefebre/here/pull/38) en `b4f07a5`. Niveles 1 y 2 sobre `05ed02b` |
| C. Distribución y aceptación | 4 build e instalador con actualización real · 5 pruebas Qt, inspección visual, accesibilidad y matriz Windows | `M5_RELEASE_SPEC.md`, `M5_RELEASE_PLAN.md` | [Candidato anterior](development/ACCEPTANCE.md#previous-pr-40-candidate) verificado en parte. Aceptación de publicación pendiente |

M5 integra los grupos A, B y C en ese orden. El adelanto permitido de B tras
M2 B cuenta con pruebas sintéticas parciales de portabilidad. La integración
de claims parte de M4 B aceptado. B conserva su dependencia de los ajustes
de raíz de A y aporta evidencia de portabilidad y backups al canario de R88.
C certifica el paquete con los grupos anteriores integrados.

### Evidencia disponible y verificaciones pendientes

El foco integrado de A T1 sobre `88255ce` registró 241 pases y una omisión
por privilegios de enlaces simbólicos, nivel 2. El relevo a T2 está en
`d351f98`. El foco cubre los ajustes fijos de R86, la primera ejecución,
el traslado con continuidad dotenv de R87, los logs de R90 y el
diagnóstico explícito. R88 y R91 tienen evidencia local de borrado en
raíces verificadas. El foco de T2 en `c3417bc` pasó 121 casos y omitió
tres smokes opt-in. Incluye Ajustes e inicio con registro simulado,
bandeja, instancia y captura.

El foco `t1-atomic-cutover-and-qt-green-4b43349` pasó 94 pruebas
en 47,868 s de JUnit y omitió un caso de alias del destino por falta
de privilegios para crear symlinks de directorio. Cubrió cancelación
durante el guardado de ajustes en el traslado, lecturas concurrentes
de preferencias, primera ejecución, acciones de biblioteca, admisión
de reproducción, bandeja y modo efectivo de inteligencia. Es evidencia
local de nivel 2.

La suite local histórica del PR #36 pasó 2.123 casos y omitió 121
en `8387ea7`. Pasaron ambos smokes del wheel no editable. El CI
hospedado falló en la clasificación del rechazo de un alias de destino
y el paquete falló en la prueba de cierre de la GUI instalada en reposo.
Los focos de corrección de ambos fallos se registran en el
[plan de ajustes](development/M5_SETTINGS_PLAN.md#handoff-and-group-gates).
La revisión independiente aprobó `4565d628779f0d7ac879de2314087e0931ffb2a5`
con ambas correcciones. El merge `a417059dcd5075536da431df76a8d9f3d6b03e9a`
lo tiene como segundo padre y conserva el árbol
`a976ab8b006ecbff29e783e86a76f74ea4b1b458`. Se omitió Copilot por R64.

- **Nivel 1.** La suite Windows offscreen hospedada pasó 2.140 pruebas
  y omitió 106 en 666,30 s sobre ese head. La corrida local exacta
  `m5-a-full-4565d62-01` se interrumpió al 39%, con salida 1073807364
  y sin JUnit. El foco local separado `m5-a-wheel-4565d62-01` pasó los
  dos smokes del wheel no editable.
  [CI Windows 46666741965](https://github.com/srodriguez-lefebre/here/actions/runs/46666741965)
- **Nivel 2.** El paquete exacto pasó el smoke sintético de AppId
  estable, apertura desde Inicio, cierre en reposo, reinstalación y
  desinstalación. El instalador pasó el control de ausencia de
  autorun. El inicio opt-in se ejercitó con registro simulado.
  [Paquete Windows 46666742024](https://github.com/srodriguez-lefebre/here/actions/runs/46666742024) ·
  [Artefacto 15498586210](https://github.com/srodriguez-lefebre/here/actions/runs/46666742024/artifacts/15498586210)

Los focos locales de nivel 2
cubren el aviso UNC/sincronización (`9079a9e`), el diagnóstico de CLI
(`2328acc`), el modo efectivo y el consentimiento (`2e9077d`), y el
dotenv de R94/R96 con arranque frozen simulado (`558dae0`, 58 pases).
El foco de R95 en `e4f4e83` (54 pases y una omisión por privilegios de
symlink de directorio) cubre la eliminación de originales propios
verificados bajo R42/R51 y preserva los originales importados. El
foco de recuperación de `793ddb2` pasó 45 y omitió uno por el mismo
privilegio. `green-e395b30` pasó 18/18 ante el fallo temprano de
dispositivo que guarda muestras antes de devolver el handle.
«Borrar mis datos» (R93) sigue siendo una acción separada.
[Registro de aceptación](development/ACCEPTANCE.md#checkpoint-de-m5-a-t1--arranque-y-preferencias--2026-11-30)

El foco integrado de B `m5-b-ab-green-064f528` pasó 27 casos en
77,454 s de JUnit y omitió uno por falta de un segundo volumen temporal
elegible. Incluyó el traslado, la recuperación de exportaciones pendientes,
las citas de audio desde la raíz activa y los canarios de privacidad y
credencial (3 y 5) y de borrado seleccionado A→B→C (13).
El foco de búsqueda y Qt `m5-b-native-timing-ba9959f` pasó 2/2 en 41,068 s
de JUnit, con p95 de 389,525345 ms y heartbeat máximo de 15,6115 ms.
Los focos adicionales pasaron 4/4 en 6,28 s sobre `f067396` para recuperar
un temporal presente antes de copiar, y 4/4 en 20,84 s sobre `1e423de`
para restaurar una respuesta por reimportación explícita tras trasladar y
reconstruir un historial mixto. La respuesta conserva la cita nativa y
la dependencia sin cita, y queda fuera de la caché. Son corridas locales
de nivel 2 y ambas se integraron en `c4f40d5`. El head final de B
`05ed02bb9679c48f8c20bbb94fbaa2c21aebfc2f` recibió GO independiente
y se mergeó en `b4f07a531ba01068c4e7bececd5f87b4d18060a4`. La suite
Windows pasó 2.340 pruebas, con 106 omitidas en 1.052,83 s y ambos
volúmenes verificados. El paquete 0.5.0 exacto pasó a nivel 2.
El foco `m5-b-native-timing-05ed02b`, con la DLL de ese paquete, midió
365,214430 ms p95 y 8,8512 ms de heartbeat máximo.
[CI 46697090181](https://github.com/srodriguez-lefebre/here/actions/runs/46697090181/job/142819974905) ·
[Paquete 46697090102](https://github.com/srodriguez-lefebre/here/actions/runs/46697090102/artifacts/15514663107).
[Recibos y alcance en el plan de portabilidad](development/M5_PORTABILITY_PLAN.md#evidencia-local-de-integración-ab)

El contrato R14 de C se mergeó en `ca318d4`. El paquete preliminar T4
verificó FTS5, Qt Multimedia, SQLite v2, la concordancia del aviso
externo y el ciclo automatizado del instalador en 0.5.0, a nivel 2.
Las corridas del candidato exacto 1.0.0 y su instalación limpia y
actualización en Windows a nivel 3 siguen pendientes.
[Protocolo y gates](development/M5_RELEASE_PLAN.md) ·
[Paquete preliminar](https://github.com/srodriguez-lefebre/here/actions/runs/46708881414/artifacts/15522955307).
La prueba de dos horas sigue **omitida por ruling 5**.

### Evidencia de los criterios 10–12 en M5 B

| Criterio | Evidencia automática disponible |
| --- | --- |
| 10. Exportación | Los controles de exportación verificaron selección con y sin WAV, hashes y tamaños del manifiesto, rename atómico, cancelación y exclusión de material privado. El foco `m5-b-ab-green-064f528` confirmó la publicación en el mismo volumen y la exclusión de credenciales en el canario. El control de otro volumen se omitió en el equipo local y pasó en el CI final de Windows junto al caso del mismo volumen. |
| 11. Importación | Los round-trips con y sin audio de `ad820c7` conservaron reuniones, revisiones, segmentos, tiempos, participantes, asignaciones y audio. Los controles de `c4f40d5` y `13db9a8` verificaron reimportación, procedencia y resolución de citas y conflicto sin sobrescritura. `m5-b-mixed-reimport-1e423de` verificó la restauración explícita de la respuesta y su evidencia después de trasladar y reconstruir el historial mixto. |
| 12. Rechazo de paquetes | El corpus defensivo, integridad y ausencia de publicación se midieron en `m5-portability-verified-b04d30f-20261127.xml`. La regresión `m5-b-regressions-c4f40d5` volvió a comprobar los límites R68 y la limpieza de staging. El corpus completo pasó en la suite Windows del head revisado. |

Los criterios 10–12 quedan verificados en M5 B, con la suite completa
de nivel 1 y la evidencia focal y empaquetada de nivel 2. La instalación
limpia y la actualización real siguen pendientes de nivel 3 en M5 C.
[Recibos y merge de B](development/M5_PORTABILITY_PLAN.md#final-windows-evidence-and-merge)

## Decisiones acordadas

- Overlay y marca no cambian (ruling 8). La bandeja no reemplaza al overlay: el
  overlay sigue siendo el indicador de trabajo activo.
- Hay máquina Windows limpia a pedido; la credencial real está autorizada para los
  smokes vía `HERE_PROVIDER_SMOKE_KEY` (ruling 19); la reunión de dos horas con
  medición de recursos sigue omitida y así se registra en la matriz (ruling 5).
- Versión 1.0.0 al cerrar M5 (ruling 9). Un tag no publicado se renumera sin costo.
- Retención indefinida con borrado manual. Sin purga programada; si algún día se
  agrega, es opt-in y reutiliza el borrado íntegro de M2.
- Sin cifrado propio. Sin nube ni cuentas. Bandeja e inicio al iniciar sesión son
  opt-in, apagados por defecto, reversibles y sin privilegios de administrador.
- Sin actualizador automático. Acerca de muestra versión, procedencia del build y un
  enlace al canal oficial verificado; si no existe canal, muestra el procedimiento de
  instalación manual y lo dice.
- El instalador de una versión nueva sigue rechazando reemplazar una aplicación en
  ejecución, como en M1. "Cerrar de forma segura" se cumple con `Salir` desde la
  aplicación, que detiene y guarda; el mensaje del instalador lo indica.
- La prueba N→N+1 usa como N el instalador 0.2.0 de M1. Si el artefacto de CI
  expiró, N se reconstruye desde `beeedac` con el mismo pipeline y se registra su hash
  como reconstrucción, no como el binario original.
- Los servicios de M5 (`memory/portability.py`, ajustes, diagnóstico) no importan Qt
  ni Typer; la instancia única vive en la UI y el lock de captura en la capa de
  aplicación.
- Idioma: este plan y los criterios en español; SPEC y PLAN en inglés (ruling 6).

## Criterios verificables de terminado

El hito se considera terminado cuando se cumplen conjuntamente:

1. La aplicación abre sin `OPENAI_API_KEY`, con la biblioteca navegable y la
   recuperación local disponibles; la primera ejecución muestra dónde se guardan los
   datos, qué operaciones usan red y cómo configurar la credencial, sin revelar su valor.
2. Los ajustes no secretos se leen desde un único archivo versionado por usuario en
   `%LOCALAPPDATA%\here\settings.json`, fijo al trasladar la biblioteca (ruling 86),
   se escriben con temporal + flush + replace, y un archivo corrupto o de
   versión futura produce un error legible sin perder la copia anterior.
3. Un `.env` existente sigue funcionando. Mover la biblioteca desde Ajustes
   conserva la fuente `.env` que se usaba antes, con precedencia para un
   `HERE_ENV_FILE` explícito (ruling 87). Ninguna credencial aparece en el archivo de
   ajustes, en `QSettings`, en exportaciones, en diagnósticos ni en logs, verificado
   con un valor canario.
4. Cambiar la raíz de datos detiene trabajos, copia y verifica hashes, cambia la
   configuración y, ante un fallo a mitad, deja la raíz anterior intacta y vigente.
5. Los logs rotan a 10 MiB por archivo con tres archivos, y un recorrido completo
   (grabación sintética, búsqueda, pregunta, exportación, borrado) con frases canario
   en transcript, títulos, nombres y pregunta no deja ninguna frase canario en los logs.
6. El diagnóstico exportado enumera su contenido, se genera solo por acción explícita,
   y no incluye sesiones, `.env`, credenciales ni frases canario.
7. Con `close_to_tray=false` (default) cerrar en reposo sale y cerrar con trabajo
   oculta; con `close_to_tray=true` cerrar deja la bandeja con abrir, nueva grabación
   y salir; `Salir` con trabajo activo detiene y guarda antes de terminar.
8. Una segunda instancia de la GUI restaura la ventana de la primera y termina; CLI y
   GUI no pueden grabar a la vez sobre la misma raíz, y los comandos de consulta sí
   pueden coexistir con la GUI.
9. `launch_at_login=true` crea una única entrada en `HKCU\...\Run` con la ruta del
   ejecutable entre comillas, solo en build frozen; `false` la elimina; en modo
   desarrollo la opción se rechaza con un mensaje.
10. Exportar reuniones seleccionadas produce un `.here.zip` cuyo manifiesto lista
    versión, IDs, hashes y tamaños, con o sin audio, sin DB cruda, rutas absolutas,
    `.env`, credenciales ni logs; el archivo aparece solo completo (temporal + rename).
11. Importar ese paquete en una raíz nueva conserva IDs de reunión, revisiones,
    segmentos, tiempos, participantes, asignaciones, citas y hash de audio; reimportar
    el mismo paquete es no-op; un paquete con el mismo UUID y contenido distinto
    reporta conflicto sin sobrescribir.
12. Un corpus de paquetes hostiles (rutas absolutas, `..`, UNC, prefijos de unidad,
    ADS, nombres de dispositivo, duplicados normalizados, enlaces, manifiesto futuro,
    ratio de compresión excesivo, exceso de archivos) se rechaza sin escribir nada
    fuera de `.staging/` y sin ejecutar contenido.
13. Borrar una reunión desde Ajustes o el detalle de Biblioteca deja cero rastro de su transcript en DB, FTS,
    respuestas de M4, caches, temporales de exportación y backups administrados,
    verificado buscando frases canario después de reiniciar.
14. El bundle incluye los plugins multimedia de Qt y pasa la sonda de FTS5; el
    `--smoke-check` empaquetado lo reporta; ningún plugin excluido en M1 vuelve sin
    justificación en el inventario.
15. El build es reproducible desde el lockfile con versiones de herramientas
    registradas, y `SHA256SUMS.txt` cubre instalador, ZIP, wheel e inventario.
16. En la máquina limpia disponible, la aplicación instalada abre desde Inicio, graba
    ambas fuentes por defecto, reproduce un WAV con seek y responde una pregunta en
    modo local, sin repo ni entorno de desarrollo en el PATH.
17. Instalar 1.0.0 sobre el 0.2.0 real conserva la biblioteca y los datos sintéticos,
    migra con backup y abre; desinstalar 1.0.0 conserva `%LOCALAPPDATA%\here`; una
    prueba aparte borra los datos solo por la acción explícita.
18. Acerca de muestra versión y procedencia del build; el enlace al canal oficial
    existe y responde, o la pantalla dice que no hay canal y cómo instalar a mano; no
    se afirma firma Authenticode sin certificado.
19. Las pantallas nuevas pasan recorrido por teclado, nombres accesibles y contraste
    en pruebas Qt offscreen; la inspección visual queda registrada con capturas.
20. La matriz de `ACCEPTANCE.md` para M5 nombra la corrida de cada fila; la reunión
    de dos horas figura como omitida por el ruling 5, no como aprobada; `README.md`,
    `ARCHITECTURE.md`, este plan y `WHATS_NEW.md` reflejan lo implementado.

## Lo que queda pendiente de decidir

- Si `accent` migra de `QSettings` al archivo de ajustes o convive. Default: migra
  una sola vez al primer arranque de M5 y `QSettings` deja de usarse.
- Dónde vive el lock de captura. Default: `<data_dir>/.locks/capture.lock` con lock
  de archivo del sistema operativo en la capa de aplicación, sin Qt.
- Qué canal oficial enlaza Acerca de. Default: la página de releases del repositorio
  declarada en `[project.urls]` de `pyproject.toml`; si no se publica ninguna release
  con binario, la pantalla lo dice.
- Si el tamaño máximo de un paquete importable es configurable. Default: límites
  fijos (10.000 archivos, 20 GiB descomprimido, ratio 1:100) con error explicativo.
- Si la exportación de texto/Markdown desde el detalle incluye citas de M4. Default:
  incluye solo transcript y metadatos de la reunión; las respuestas se exportan en el
  paquete `.here.zip`.

Estos defaults no requieren consulta; se registran como ruling si se adoptan.

## Fuera de alcance explícito

- Actualización automática, detección de versiones sin opt-in, descarga de binarios.
- Cifrado propio de datos en reposo.
- Cuentas, nube, colaboración, sincronización, telemetría.
- Integraciones con calendario, correo, videollamadas u otras aplicaciones.
- Clientes para macOS, Linux, web o móvil.
- Firma Authenticode sin certificado de publicación configurado.
- Cambios en captura, overlay, chunking, catálogo, búsqueda o inteligencia que no sean
  necesarios para empaquetar, configurar o portar lo que ya existe.
