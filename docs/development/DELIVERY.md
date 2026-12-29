# Autonomous product delivery

The user delegated product decisions, implementation, verification, GitHub pull requests,
Copilot review requests, replies to every review observation and merges on 2026-10-03.
This document is the recovery map for continuous execution; a milestone is not complete
merely because its code exists or its unit tests pass.

## Rulings vigentes — 2026-11-04

Decisiones tomadas por el usuario en sesión el 2026-11-04. Reemplazan cualquier
instrucción anterior de este documento que las contradiga; las secciones siguientes se
conservan como historia. Formato: Ruling / Cost if wrong, como el resto del ledger.
Los rulings nuevos se escriben en español por el ruling 6.

1. **Ruling:** el objetivo vigente es preparar el plan para ejecución autónoma, no
   implementar. M2 no arranca hasta nueva instrucción explícita. Las tareas de
   preparación están en `STATUS.md`. **Cost if wrong:** tiempo de planificación sin
   código; reversible en cualquier momento con una instrucción.
2. **Ruling:** la rama `codex/ui-configuration-errors` se descarta. Contradice "sin UI
   de credenciales en M1" y no tiene PR. Se borra en local y en `origin` cuando el
   usuario confirme la acción. **Cost if wrong:** dos commits (823 líneas) con editor
   de configuración, controles del indicador y errores persistentes se rehacen desde
   el diseño de M5 si se necesitan.
3. **Ruling:** `docs/development/PRODUCT_DESIGN.md` es decisión tomada para M2–M5,
   no propuesta. Un agente la implementa sin reconfirmar, salvo lo que el documento
   marca como pendiente o lo que contradiga un principio del plan maestro.
   **Cost if wrong:** rework de un hito entero si el diseño resulta equivocado; se
   mitiga con los criterios verificables por hito antes de implementar.
4. **Ruling:** ningún agente mergea a `main`. El agente abre el PR con self-review y
   review de un agente independiente, registra la evidencia y sigue en otra rama. El
   usuario revisa y mergea. El permiso de administrador no se usa para merges.
   **Cost if wrong:** PRs esperan al usuario; el agente puede acumular ramas apiladas.
5. **Ruling:** hay máquina Windows limpia y credencial real del proveedor disponibles
   a pedido del usuario. No hay disponibilidad para la reunión de dos horas; esa fila
   de aceptación sigue "omitida, no aprobada". **Cost if wrong:** si la máquina o la
   credencial no estuvieran cuando se pidan, las filas vuelven a "pendiente".
6. **Ruling:** idioma. Planes, `STATUS.md`, criterios de aceptación y rulings nuevos
   en español. Código, commits, mensajes de PR, specs técnicos y el resto de
   `docs/development/` en inglés. Lo existente no se traduce. **Cost if wrong:** docs
   bilingües; sin impacto en el producto.
7. **Ruling:** el modelo de `INTELLIGENCE_MODEL` para M4 se decide al implementar M4,
   con un ruling que registre modelo y fecha. La frase "coherente con el modelo de
   texto ya usado" de `PRODUCT_DESIGN.md` se refiere a `CLEANUP_MODEL`
   (`gpt-4.1-mini`, limpieza de transcript); no obliga a reutilizarlo.
   **Cost if wrong:** ninguno hasta M4.
8. **Ruling:** overlay. Una cancelación, destructiva o recuperable, hace que el logo
   vuelva a reposo y desaparezca sin check ni cruz; el detalle queda en la ventana
   principal. La marca actual no se rediseña en M2–M5. Cierra las dos decisiones
   pendientes de `docs/LIVE_LOGO_PLAN.md`. **Cost if wrong:** un cambio visual
   acotado al overlay.
9. **Ruling:** versionado por hito, una minor cada uno: M2 → 0.3.0, M3 → 0.4.0,
   M4 → 0.5.0, M5 → 1.0.0. Reemplaza "v0.3.0 = producto completo" registrado más
   abajo. **Cost if wrong:** renumerar tags no publicados.
10. **Ruling:** los documentos locales de `docs/` que git ignora (`CONTEXT.md`,
    `CHUNKING_*.md`, `PYTHON_VERSION_ARCHITECTURE.md`, `future_plans.md`, el draft
    duplicado de `PRODUCT_DESIGN.md`) son históricos. Se mueven a `docs/archive/` con
    un README y no se usan como contexto. **Cost if wrong:** ninguno; siguen en disco.
11. **Ruling:** el workflow manual de Ubuntu (`.github/workflows/ci-ubuntu-manual.yml`)
    se elimina junto con sus referencias en los docs. Linux no es objetivo de producto
    ni gate de nada. Se ejecuta en un PR aparte cuando el usuario confirme.
    **Cost if wrong:** recuperar el archivo del historial de git.
12. **Ruling:** no se piden más reviews a Copilot en ningún hito. La revisión de un
    PR es self-review del autor más review de un agente independiente; el único
    review humano es el usuario, que también mergea. Generaliza la instrucción de
    cierre de M1. **Cost if wrong:** menos ojos por PR; se compensa con CI de Windows
    y los criterios verificables por hito.

### Rulings del 2026-11-05

13. **Ruling:** se levanta el ruling 1. El objetivo vigente es implementar el hito 2
    según `docs/MILESTONE_2_PLAN.md`, empezando por el grupo A
    (`M2_CATALOG_PLAN.md`, tarea 1). Los PRs #16 y #17 están mergeados en `main`
    (`16d7beb`, `1d1e96f`). **Cost if wrong:** el trabajo queda en ramas y PRs sin
    mergear; nada toca `main` sin el usuario (ruling 4).
14. **Ruling:** el agente redacta los planes siguientes por su cuenta, sin preguntar:
    al cerrar un grupo de PRs escribe el SPEC y el PLAN del grupo siguiente; al cerrar
    un hito escribe el `MILESTONE_<n+1>_PLAN.md` con criterios verificables, en el
    mismo formato y los mismos idiomas que los de M2. Cada plan nuevo se entrega en un
    PR de documentación que el usuario revisa y mergea antes de que empiece su
    implementación; esa revisión es el único punto de contacto obligatorio entre
    hitos. Las preguntas de la sección 3 de `CLAUDE.md` siguen vigentes dentro de cada
    plan. **Cost if wrong:** un plan mal encaminado se corrige en su PR antes de que
    exista código.
15. **Ruling:** anula el ruling 13. El usuario aclaró el 2026-11-05 que no quiere
    implementación: el objetivo vigente es **determinar el plan completo de M2 a M5**
    (plan por hito con criterios verificables y SPEC/PLAN de cada grupo de PR) y
    dejarlo publicado. Ninguna implementación arranca sin una instrucción explícita
    posterior. El ruling 14 sigue vigente para mantener los planes al día durante la
    ejecución futura. **Cost if wrong:** ninguno; los planes se escriben una vez y se
    corrigen en PR.
16. **Ruling:** anula el ruling 4. El agente mergea sus propios PRs a `main` usando el
    bypass de administrador del ruleset `Main` (id 14750729, rol de repositorio 5),
    con `gh pr merge <n> --merge --admin --match-head-commit <sha>`, y solo cuando se
    cumplen las cuatro condiciones a la vez: CI de Windows verde en ese head exacto;
    review de Copilot solicitada sobre ese head y recibida; toda observación de
    Copilot, inline o de cuerpo, respondida con su disposición (corregida con commit,
    o rechazada con razón escrita); review de un subagente independiente del autor
    registrada en la descripción del PR. Un merge sin alguna de las cuatro es una
    violación del plan, no un atajo. **Cost if wrong:** un defecto entra a `main` sin
    ojos humanos; se mitiga con Copilot, CI y el ledger de evidencia por PR.
17. **Ruling:** anula el ruling 12. Cada PR pide review de Copilot sobre su head
    actual (`gh pr edit <n> --add-reviewer copilot`, o el mecanismo equivalente que
    GitHub exponga en ese momento), espera a que llegue, responde cada observación en
    el hilo, y vuelve a pedirla después de cualquier corrección sustantiva. El
    silencio de Copilot no es aprobación; si no responde en un plazo razonable se
    registra en el PR y se aplica el ruling 16 solo con las otras tres condiciones.
    Las reviews de Copilot son COMMENTED, no APPROVED; el ledger lo anota así, como
    en M1. **Cost if wrong:** observaciones sin atender; se detectan en el ledger.
18. **Ruling:** el ejecutor de M2–M5 es Codex (OpenAI). `AGENTS.md` en la raíz es su
    punto de entrada y remite a `CLAUDE.md`, que sigue siendo la hoja de arranque
    única; cualquier agente que lea uno de los dos tiene las mismas reglas. Codex
    trabaja como orquestador con subagentes según `CLAUDE.md` §11: un escritor por
    conjunto de archivos, review siempre por un subagente distinto del autor, y los
    solapamientos entre grupos que esa sección permite, ninguno más. **Cost if
    wrong:** conflictos de merge o contratos desalineados entre grupos; se detectan
    en CI y en la review independiente.
19. **Ruling:** el usuario autoriza el 2026-11-05 a usar su credencial real de OpenAI
    en los smokes opt-in contra el proveedor sin volver a preguntar. La credencial se
    expone como `HERE_PROVIDER_SMOKE_KEY` en el `.env` del usuario (mismo valor que
    `OPENAI_API_KEY`); solo los tests marcados como smoke de proveedor la leen, y se
    saltean cuando no está definida. La suite normal sigue usando una key sintética y
    transporte simulado. Sigue prohibido imprimir la key, copiarla a logs, evidencia,
    QSettings, exports o commits, y usar grabaciones privadas: los smokes usan solo
    audio y texto sintéticos. Cada corrida registra modelo, fecha y costo informado
    por el proveedor en `ACCEPTANCE.md`. Precisa el ruling 5: la credencial ya no es
    "a pedido" para los smokes; la máquina Windows limpia sí lo sigue siendo.
    **Cost if wrong:** gasto en la cuenta del usuario por smokes repetidos; se acota
    porque solo corren en los pasos que los PLAN nombran, con texto corto.

20. **Ruling:** por instrucción explícita del usuario el 2026-11-05, se reemplaza
    el ruling 15 y se autoriza implementar completos M2–M5 en los nueve grupos
    de PR de STATUS, empezando por M2_CATALOG_PLAN, tarea 1. Codex orquesta RED
    por subagente, implementación GREEN, review por otro subagente independiente
    y documentación/evidencia por otro, con worktrees separados, un escritor por
    archivo y los solapamientos exclusivos de CLAUDE §11. Migraciones, pyproject y
    versión siempre en serie. Cada grupo: PR abierto contra main con evidencia y
    review independiente; Copilot solicitado sobre el head actual y recibido;
    cada observación respondida en su hilo, corregida con commit o rechazada con
    razón y review repetida tras correcciones sustantivas; CI Windows verde en ese
    head; merge commit con --admin --match-head-commit; anotación en DELIVERY.
    Ninguna condición se omite, incluso si Copilot demora. Contratos que cambien
    requieren PR de documentación del PLAN siguiente antes de implementarlo. Cada
    hito verifica todos sus criterios con corridas reales y actualiza ACCEPTANCE,
    versión (0.3.0, 0.4.0, 0.5.0, 1.0.0), README, ARCHITECTURE, WHATS_NEW y STATUS.
    Se registran defaults menores como rulings; solo se pregunta lo previsto por
    CLAUDE §3. Smokes del ruling 19 usan HERE_PROVIDER_SMOKE_KEY del .env original,
    sin imprimirla ni persistirla, con texto/audio sintéticos. Máquina limpia se
    pide con protocolo cuando corresponda. Prueba de dos horas: **omitida por
    ruling 5**, nunca aprobada. Se mantienen los tres niveles de evidencia y las
    definiciones de terminado. M5 exige instalador 1.0.0 y portable como artefactos
    Windows con SHA256SUMS, inventario, provenance y avisos; matriz completa,
    instalación limpia y upgrade desde 0.2.0 real conservando biblioteca. Bloqueos
    humanos quedan en STATUS con PR abierto y evidencia; se retoma desde STATUS.
    **Cost if wrong:** implementación y gasto de CI/proveedor de cuatro hitos;
    los gates y la evidencia impiden confundir código con certificación.

21. **Ruling:** el archivo separado de texto fuente de cada transcripción se llama
    `raw_transcript.txt`. Conserva `raw_text` independientemente del texto de
    presentación en `transcript.txt`; el nombre concreta el requisito ya aprobado
    de preservar raw text, sin agregar tiempos ni hablantes. **Cost if wrong:**
    renombrar el artefacto y ajustar sus lectores, manifiestos y tests antes de
    publicar un formato estable.
22. **Ruling:** `MemoryService.ingest_session` admite el argumento opcional y
    aditivo `revision_of`, cuyo valor es el ID de revisión activa esperada. Solo la
    vía confiable de retry explícito lo aporta para publicar una revisión nueva;
    se valida la identidad y la revisión esperada antes de activar. Una importación
    ordinaria con el mismo UUID y contenido distinto sigue rechazada como conflicto;
    el contenido de una carpeta no otorga autoridad de retry. Precisa el contrato
    de tarea 3, cuyos tests RED e implementación siguen pendientes. **Cost if wrong:**
    ajustar los adaptadores de retry, tests de conflicto/concurrencia y contrato de
    ingestión antes de que ciclo de vida dependa de él; no se reescriben revisiones
    previas para resolver el conflicto.

23. **Ruling:** la publicación y reconciliación locales del catálogo se serializan
    con `<data_dir>/.memory.lock`; la propiedad real de captura/procesamiento se
    acredita con un lock de archivo del sistema operativo en
    `<data_dir>/.owners/<uuid>.lock`, sin inferir actividad de un PID o timestamp.
    Adquisición acotada a 250 ms devuelve `Busy`; los locks no sustituyen las
    transacciones cortas ni permiten copiar/calcular hashes dentro de ellas. No se
    agrega dependencia ni proceso residente. La aplicación puede conservar en su
    carpeta de sesión propia `memory_pending.json`, con versión, identidad y la
    revisión esperada del retry explícito, para reintentar solo ingestión local
    cuando la DB estuvo ocupada o corrupta. No contiene secretos, payloads del
    proveedor ni autoridad sobre rutas externas; nunca dispara proveedor al abrir.
    Los paths y cada componente se validan con los helpers existentes. La
    reconciliación conserva trabajos con propiedad real vigente; un archivo de
    lock residual no demuestra actividad. **Cost if wrong:** ajustar el layout
    interno de locks y el lector de marcadores antes de que M2 B/M5 dependan de
    ellos; los archivos originales y revisiones previas siguen preservados.

24. **Ruling:** se adopta el default de M2 que permite una raíz de datos de red
    con advertencia visible, sin recomendarla; incluye unidades de red mapeadas,
    y SQLite usa rollback journal en vez de WAL cuando el volumen es remoto.
    Las advertencias del catálogo se presentan separadas del error de captura en
    el campo aditivo `ApplicationSnapshot.memory_warning`: una captura completada
    sigue completada y no adquiere un `last_error` falso. La ventana muestra esa
    advertencia cuando no hay un error real con prioridad, y la limpia al iniciar
    otro trabajo o completar una persistencia sin advertencias. Precisa la forma
    de mostrar el aviso que ya exige el criterio 10; no agrega pantalla ni flujo.
    **Cost if wrong:** ajustar el canal de advertencias y el sondeo del volumen;
    ninguna revisión ni audio necesita reescribirse.

25. **Ruling:** el manifiesto de una sesión importada solo puede referenciar
    artefactos conocidos de sesión y audio WAV explícito validado. Una ruta
    contenida no basta para autorizar leerla: nombres como `.env`, logs ajenos o
    archivos desconocidos se rechazan antes de abrir, sondear o calcular hashes.
    Una referencia de audio tampoco convierte credenciales en audio. La regla
    conserva los artefactos v1 conocidos y nunca copia la carpeta completa.
    Concreta el principio de privacidad y la validación de entradas del SPEC.
    **Cost if wrong:** extender explícitamente los tipos de artefacto permitidos
    cuando un formato legítimo lo requiera; las fuentes externas no se modifican.

26. **Ruling:** la reconstrucción del catálogo usa snapshots administrados
    autocontenidos con IDs, revisiones, segmentos, assets, hashes y procedencia.
    `catalog.json` dentro de la revisión se publica después del commit de DB y
    sirve como recibo de terminación; un árbol preparado sin recibo no acredita
    una revisión publicada. Los estados durables se conservan sin reescribir
    historia en `meetings/<uuid>/states/<row_version>-<uuid>.json`. Con la DB
    vigente, reconciliación puede terminar recibos pendientes desde lo que fue
    comprometido; si se pierden DB/journal antes del recibo, el árbol incierto se
    informa y no se activa por conjetura. La reconstrucción valida rutas y hashes,
    usa solo archivos administrados y no escanea fuentes externas ni llama al
    proveedor. **Cost if wrong:** versionar los snapshots/recibos y ajustar el
    lector de reconstrucción y la purga de M2 B; las revisiones anteriores no se
    modifican para corregir el formato.

27. **Ruling:** transcribir un archivo y reintentar desde la aplicación también
    mantienen estado durable `processing` y propiedad real durante el trabajo del
    proveedor, sin mantener una transacción SQLite abierta. Si un retry falla sin
    devolver una transcripción, conserva la revisión activa anterior y solo cambia
    el estado a `failed`; no fabrica una revisión nueva con texto viejo. Cuando la
    DB está ocupada, el marcador local puede distinguir un intento de ingestión de
    una actualización de estado y guardar ese desenlace junto a la revisión esperada.
    El replay local respeta esa precondición y no ejecuta de nuevo al proveedor.
    **Cost if wrong:** ajustar el lector de intención del marcador y los adaptadores
    de procesamiento; el historial de evidencia previo permanece intacto.

28. **Ruling:** el retry explícito de una sesión v1 ya importada que conserva
    `meeting_id=None` en sus archivos reutiliza la identidad canónica del catálogo
    mediante su origen normalizado y la revisión activa esperada. La huella nueva
    del resultado no crea otra reunión en ese recorrido confiable. La importación
    ordinaria conserva el contrato ruta + huella; el retry no reescribe el ID
    opcional del artefacto legado para resolver la asociación. Si el origen apunta
    a varias identidades posibles, se informa conflicto en lugar de elegir una
    por conjetura. **Cost if wrong:** ajustar la resolución del contexto de retry
    y los mappings de origen, conservando audio y revisiones ya publicadas.

29. **Ruling:** el arnés sintético de captura espera de forma acotada una
    confirmación real de que su backend fake terminó el bootstrap antes de devolver
    el helper a la prueba del dispositivo. La confirmación no simula `ready` del
    protocolo: enumeración, apertura, lectura y cierre siguen siendo ejercidos con
    sus límites y watchdogs originales. No se cambia ningún deadline del producto.
    En los tests de consumidor/pipe bloqueados, progreso primario se observa sin
    abrir el journal activo; el journal se inspecciona tras el cierre real del hijo.
    Motivo medido: un fake sano agotó el lease de 1,5 s durante imports antes del
    request; un lector abierto reprodujo `WinError 5` en el writer sin cambios.
    La comparación pre-M2 A también falló 15 casos de 33; no se atribuye a la tarea
    3 ni se presenta una causa global no probada. **Cost if wrong:** rehacer la
    instrumentación del fixture y su evidencia, manteniendo intactos los límites
    operativos y criterios de captura.

30. **Ruling:** cada staging de publicación registra antes de copiar un plan
    propio `.publication.json` con versión, ID de operación y hashes de nombres
    reconocidos. Un UUID de carpeta por sí solo no prueba propiedad de sus hijos.
    La limpieza usa únicamente ese plan validado o los nombres registrados por la
    operación persistida; archivos o subdirectorios desconocidos se conservan y
    producen advertencia/limpieza diferida antes de borrar. Los snapshots de estado
    también validan nombre generado, versión e identidad antes de una purga propia.
    **Cost if wrong:** versionar el lector del plan de staging y reintentar limpieza
    local; material desconocido y fuentes originales permanecen preservados.

31. **Ruling:** cada revisión registra explícitamente los assets de audio que
    consumió, incluso si sus bytes ya existían y no se copian otra vez. La
    migración 2 agrega `revision_audio_assets` con reunión, revisión, asset, ordinal
    y nombre de fuente; las claves foráneas compuestas impiden cruzar reuniones y
    ordinal/nombre son únicos dentro de la revisión. No se altera el checksum de
    la migración 1. `MemoryService.show` y su JSON CLI exponen
    `revision_audio_assets`. El recibo de publicación versión 2 conserva esos
    vínculos y solo sus assets; rebuild restaura la misma asociación A→B→A, sin
    elegir audio por orden de archivos o por conjetura sobre el hash agregado.
    Un recibo antiguo sin prueba inequívoca no autoriza inventar el vínculo:
    material incierto se conserva y se advierte. La biblioteca real 0.2.0 no tenía
    este catálogo; esto no autoriza reescribir sus sesiones v1. **Cost if wrong:**
    nueva migración/versión de recibo y adaptación del lector/rebuild y de M2 B,
    conservando evidencia inmutable y asociaciones ya comprobadas.

32. **Ruling:** la protección de una captura empieza antes de publicar su journal,
    mientras el factory todavía puede estar esperando apertura/`ready`. El handle
    nativo mantiene una lease real en
    `<sessions_root>/.captures/.owners/<capture_id>.lock`, con componentes validados,
    además de la lease de catálogo del ruling 23. El lock se adquiere antes de crear
    o publicar el journal; discovery y materialize prueban ambos locks antes de
    inspeccionar media cambiante o intentar persistencia/cleanup. Ausencia de la
    fila de catálogo, PID o edad del journal no prueban abandono. El handoff entre
    handle, sesión y controlador no deja una ventana sin dueño; la lease se libera
    después del cierre real del helper y del desenlace de persistencia/publicación,
    incluso si el catálogo falló. Apertura fallida y cleanup cierran idempotentemente
    cuando ya no hay trabajo propietario. Se permite extraer el lock genérico a
    `output/ownership.py` y ampliar solo la propiedad en `recording/journal.py`,
    `isolated.py` y, si hace falta handoff, `models.py`; sin proceso residente nuevo,
    cambios de protocolo ni deadlines. Es una corrección de F5, con RED independiente
    y re-review pendientes, no evidencia de una carrera observada. **Cost if wrong:**
    ajustar el handoff/cierre y los lectores de recovery, preservando journals y
    audio; nunca sustituir propiedad real por heurísticas.

33. **Ruling:** un productor explícito sobre un v1 todavía sin mapping resuelve
    primero su identidad canónica mediante importación local validada, antes de
    normalizar, escribir pending o llamar al proveedor. Para el `meeting_id=None`
    legado y para el ID opaco que el productor M1 ya acepta, conserva exactamente
    el valor en metadata y en la entrada al proveedor; `meetings.id` sigue siendo
    UUID y el vínculo usa origen normalizado, huella y revisión activa esperada.
    El permiso para el ID opaco pertenece solo al recorrido interno confiable,
    no a la importación ordinaria, que conserva su validación UUID estricta. No
    se crea una segunda identidad determinista solo para saltar la propiedad.
    Si el catálogo no puede resolver la identidad, el productor falla de forma
    recuperable antes de mutar la sesión o ejecutar al proveedor. Es cobertura
    de F2/F5, con RED y review pendientes, sin comando/flujo nuevo ni modificación
    del origen v1. **Cost if wrong:** ajustar resolución y handoff de ownership,
    conservando el ID legado original, la evidencia previa y los mappings válidos.

34. **Ruling:** precisión de implementación del ruling 32: la lease nativa vive en
    `<sessions_root>/.capture_owners/<capture_id>.lock`. Así `.captures/` conserva
    su colección de directorios UUID de journals, utilizada por sus lectores
    existentes. Un scope interno por trabajo del controlador, propagado mediante
    `ContextVar`, registra la lease antes de publicar y la retiene hasta su salida,
    después de reaping y persistencia/publicación, incluso si el constructor falla
    antes de devolver el handle. El scope no agrega un proceso ni una autoridad
    persistente: mantiene el handle del lock OS. Fuera del controlador, `wait` y
    fallo de apertura conservan su contrato de liberar tras cierre real para permitir
    recovery directo. La extracción de lock no cambia límites operativos.
    **Cost if wrong:** ajustar el scope/handoff y sus lectores, manteniendo la
    protección de todo el trabajo y la recuperación de la API directa.

35. **Ruling:** por nueva instrucción explícita del usuario, primero se cierra M2 A
    completo con review, suite estable y todos los gates de Copilot/CI/merge. Solo
    después de ese merge y de completar los PRs de documentación de contratos
    necesarios, root crea dos chats separados del proyecto: M2 B (ciclo de vida y
    borrado) y M3 A (búsqueda/acciones), cada uno con rama y worktree propios. Antes
    de iniciar, cada brief incluye objetivo, SPEC/PLAN aceptados, SHA base real,
    archivos propios y compartidos, dependencias, límites y DoD verificable. Los
    chats ejecutan sus grupos completos con subagentes RED/GREEN/review/docs; root
    sigue como único orquestador de contratos, leases por archivo, integración y
    merges. IDs de chats, ramas, worktrees y responsables se registran en STATUS
    cuando existan; ahora están pendientes y la SHA del merge A no se inventa.
    Después de M2 B puede adelantarse M5 B con claims pendientes hasta M4 B; el
    resto conserva sus dependencias. Un writer por archivo; migraciones,
    pyproject/uv.lock y versión en serie; suites sensitivas sin otros tests/builds
    pesados. Calidad, privacidad, aceptación y gates de merge siguen intactos. No
    se reinicia ni duplica trabajo realizado; no se crea ningún chat en este
    checkpoint. **Cost if wrong:** conflictos o duplicación entre frentes y
    contratos desalineados; root los evita con briefs sobre la base mergeada,
    leases exclusivos, PRs docs previos y verificación de integración.

36. **Ruling:** cada publicación explícita usa un `publication_id` UUID nuevo,
    incluso si su evidencia coincide con la anterior. El marcador versión 2
    conserva ese token; el payload de operación y el recibo versión 3 registran
    token, padre esperado, origen normalizado, huella y revisión comprometida.
    Solo esa prueba durable exacta autoriza replay idempotente de una publicación
    ya aplicada y la retirada de su marcador, también después de reconstruir la
    DB desde recibos. Rebuild restaura las operaciones completas probadas por los
    recibos v3; acepta recibos v2 sin inventarles provenance. No se agrega una
    migración: se reutiliza `pending_operations`. Token ausente, diferente o sin
    commit probado no autoriza aceptar un padre stale ni borrar intención incierta.
    El controlador consume una vez el resultado privado ya publicado por su
    `SessionProcessor`; procesadores ajenos mantienen el fallback. Ese handoff
    evita un segundo callback de publicación, pero no sustituye la prueba durable
    del replay. **Cost if wrong:** versionar los lectores de marker/recibo y el
    handoff, conservando evidencia, padres y marcadores inciertos.

37. **Ruling:** el retry legado de una carpeta con WAV válido y sin `session.json`
    conserva el uso de M1. Antes de mutar o llamar al proveedor reserva una UUID
    canónica y su lease mediante origen normalizado y huella medida del WAV;
    `ingest_sources.revision_id` puede ser NULL, con cero revisiones anteriores.
    No fabrica un manifiesto v1 para importarlo ni una transcripción histórica.
    `source_kind=legacy_audio_only` queda en la provenance durable y en los recibos
    para conservar `started_at`/`completed_at` de captura NULL durante retries y
    rebuild, aunque el v1 de compatibilidad posterior contenga fechas inferidas.
    Los timestamps reales del procesamiento/publicación siguen siendo evidencia
    de esos eventos, sin convertirse en fecha de la grabación desconocida. No
    cambia la validación de rutas/roles ni se reescribe un ID legado opcional.
    **Cost if wrong:** ajustar reserva, provenance y lectores, manteniendo audio,
    identidad y fechas desconocidas sin conjeturas.

38. **Ruling:** para cerrar GR1, el writer de artefactos ofrece un callback interno
    justo antes del replace final de `session.json`, después de publicar los
    artefactos subordinados. El productor registra primero un marcador versión 3
    con el mismo token, padre esperado y source kind, más el hash del manifiesto
    prospectivo y un sello de hashes de sus artefactos con roles validados.
    Recovery solo publica si toda esa evidencia final coincide; una intención
    previa sin resultado final coincidente se conserva con aviso, sin importar
    el resultado viejo ni ejecutar al proveedor. Se mantiene lectura de markers
    1/2 y recibos 2/3, schema 2 y conflicto estricto de UUID/parent. Para GR3, el
    controlador real difiere la primera publicación de fallo de captura hasta
    sellar el resultado bajo el cutover de cancelación existente; la llamada
    directa a persistencia y los procesadores inyectados conservan su contrato.
    Una operación conserva una sola identidad/publicación, el audio y la causa
    original de captura. Hashes, copias y proveedor quedan fuera de transacciones
    SQLite. No cambia ningún flujo, dependencia, proceso, deadline, versión ni
    definición de terminado. Es diseño autorizado para una única tanda GR1–GR3,
    implementado en la tanda integrada `7bfd0cb`, con RED/GREEN/foco local y
    re-review independiente final APPROVED. **Cost if wrong:** ajustar el sello,
    su compatibilidad y el handoff de cutover, conservando evidencia incierta y
    las precondiciones de revisión, sin aceptar como final un intento incompleto.

39. **Ruling:** para las fechas de captura desconocidas de R37, M3 lista por
    `started_at DESC NULLS LAST, meeting_id ASC`. La búsqueda ordena por rank
    ascendente y luego la misma fecha/ID, con `segment_id ASC` como desempate
    final. La paginación usa cursor opaco versionado, vinculado a sus filtros,
    y representa NULL explícitamente en su tupla; nunca usa una fecha ficticia
    ni el timestamp de procesamiento como sustituto. Sin límites de fecha se
    incluyen reuniones sin fecha; un filtro `from` inclusivo o `to` exclusivo
    las excluye mediante la semántica SQL de NULL. La UI conserva la fecha como
    desconocida. El fallback conserva estos desempates para su ranking propio.
    Es precisión interna de los defaults de paginación del SPEC, sin nueva
    pantalla, dependencia, retención ni criterio de terminado. Queda preparado
    para el PR de contratos posterior al merge de A; no inicia M3 ni modifica
    el head publicado de PR #21. **Cost if wrong:** ajustar cursores/ordenación
    y sus tests antes de publicar M3, manteniendo determinismo y fechas NULL.

40. **Ruling:** se corrigen las tres observaciones de Copilot recibidas en PR #21
    sobre `3394149` sin cambiar producto ni terminado. El callback previo al commit
    forma parte de la publicación atómica: toda excepción ordinaria suya ejecuta
    el rollback de evidencia antes de propagarse; una terminación de proceso no
    se convierte en éxito ni se oculta. El procesador por defecto comparte el
    `MemoryService` del controlador, incluida una raíz inyectada, conservando los
    procesadores explícitos del caller. El replay local rechazado de una sesión
    completed queda visible por el mecanismo de advertencia existente, con
    candidato no reintentable (`can_retry=False`) si se usa la lista de recovery;
    nunca ofrece otra transcripción al proveedor, modifica el resultado final
    ni borra su marcador incierto. Cada corrección exige RED independiente,
    GREEN, review independiente del diff, nueva solicitud/recepción de Copilot y
    CI verde en el head nuevo. Las corridas previas siguen siendo históricas.
    **Cost if wrong:** ajustar rollback, composición e informe de recovery con
    los mismos datos/contratos; preservar audio, evidencia anterior y avisos reales.

41. **Ruling:** M3 obtiene los hits parciales opt-in mediante una rama SQL literal
    de solo lectura sobre segmentos de la revisión activa parcial. El índice
    persistente sigue conteniendo solo revisiones activas completas, mantenido por
    A/B5. Con FTS disponible, sus hits BM25 se combinan con la rama parcial literal
    de rank uniforme 0; sin FTS, ambas ramas usan el fallback literal de rank 0.
    Se consultan los mismos campos autorizados, se escapan también los comodines
    de LIKE y se aplican visibilidad/filtros antes de cursor/LIMIT. R39 ordena la
    unión, cuyo cursor incluye modo/backend e include_partial. Snippets de texto
    real acotados y badge/timing reales; reindexado no altera la rama parcial ni
    crea otro escritor. Es precisión del opt-in y fallback ya aprobados, con
    verificación de equivalencia pendiente en B/M3. **Cost if wrong:** ajustar la
    consulta literal/ranking y sus tests antes del cierre M3, preservando BM25,
    la visibilidad por defecto y la evidencia de origen.

42. **Ruling:** B conserva la misma supresión mínima ya definida por
    `deleted_origins` en un registro versionado bajo `<data_dir>/.deletions/`,
    fuera del árbol que se purga: UUID, pares de origen normalizado/huella y
    control pending/complete. Este registro no guarda texto, audio, títulos,
    participantes ni credenciales. Su replace/flush durable, después de validar
    la confirmación, propiedad real e inventario, es el punto de aceptación del
    borrado y precede a la primera transacción delete. Desde ahí cualquier Busy,
    fallo de archivos o backups se informa pending; la supresión ya aceptada se
    aplica antes de exponer filas, reimportar o reconstruir recibos/FTS, incluso
    si el catálogo SQL se perdió. Los lectores B/M3 comparten ese guard antes de
    LIMIT y la UI invalida callbacks anteriores de su operación de borrado.
    Reconcile restaura supresión/orígenes y estado delete antes del rebuild
    normal; recibos sobrevivientes sirven solo para probar inventario de limpieza.
    Registro inválido/inaccesible falla la exposición de catálogo de forma cerrada
    con error recuperable, sin autorizar una purga inferida. Desconocidos se
    conservan y mantienen pending. Solo tras verificar archivos, DB/WAL y backups
    se marca complete durable; el tombstone mínimo sigue reconstruyendo
    `deleted_origins`. Otra identidad/origen explícito con igual audio sigue
    permitido. Se extiende el journal/reconcile existente, mismo data_dir y misma
    política de borrado/supresión, con un solo escritor y sin proceso nuevo.
    **Cost if wrong:** ajustar barrera/guards y recuperación de inventario antes
    de implementar/certificar B, conservando supresión y evidencia incierta;
    nunca declarar purga completa por un registro pendiente o solo por un UUID.

43. **Ruling:** la observación `4488285573` de la nueva review de Copilot
    `5794829768` se corrige dentro del mismo aviso de R40. Un manifiesto de sesión
    válido con marcador pendiente malformado conserva sesión, marcador y audio y
    produce un candidato de advertencia no reintentable, con mensaje acotado y sin
    reproducir el contenido inválido. El fallo se captura solo en la validación
    local del marcador, preservando ownership y rechazo de rutas inseguras; los
    vecinos válidos siguen su replay y nunca se invoca al proveedor. No se inventa
    un padre/token para reparar el marcador. Tests RED independientes, foco de
    recovery/compatibilidad, wheel nuevo y ambos smokes locales preceden a la
    publicación. La suite completa sobre la fuente corregida se verifica en CI
    Windows offscreen del head exacto antes del merge; el full local 5 queda
    histórico de c3cdf08. Se mantienen cobertura y los cuatro gates, sin repetir
    otro full local del mismo head además del full obligatorio de CI. **Cost if
    wrong:** ajustar la clasificación de errores/advertencia y su cobertura,
    manteniendo evidencia incierta y el botón de proveedor deshabilitado.

44. **Ruling:** la observación `4488473222` de Copilot `5795057762` se corrige
    preservando R33/R40/R43. Si el catálogo no permite resolver ownership de un
    manifiesto legado válido con ID ausente u opaco, discovery devuelve solo su
    advertencia de biblioteca no reintentable, con texto fijo acotado. No inspecciona
    audio, materializa, inventa UUID/padre, modifica fuente o catálogo corrupto,
    ni llama al proveedor. El fallo de resolución de catálogo se distingue del
    lock de un dueño real activo y de un rechazo de ruta; esos guards siguen
    impidiendo inspección/mutación. Se prueban corrupción SQLite real, identidad
    legada y controles sanos/owner activo con RED independiente y review del diff.
    La verificación completa mantiene la ruta R43: focos y wheel/smokes locales,
    suite completa Windows en el head exacto y Copilot nuevo recibido/respondido
    antes del merge. **Cost if wrong:** ajustar clasificación/advertencia y sus
    lectores, conservando evidencia incierta y bloqueo de toda acción sin ownership.

45. **Ruling:** se corrige la observación `4488791517` de Copilot `5795454802`
    sobre el PR de contratos #22. Los cursores de `search` atan las claves R39 a
    una generación lógica reproducible del corpus, calculada en el mismo snapshot
    de lectura que la página y con el guard R42 coherente. Incluye todo el corpus
    que afecta BM25, aunque una fila no coincida, un filtro la excluya o ya esté
    suprimida pero siga en FTS, y los
    metadatos/relaciones que afectan visibilidad; no solo los hits de la consulta.
    El default es un digest de metadatos existentes, identidades de revisiones
    inmutables, títulos y supresión validada, solo donde prueban equivalencia con
    el corpus FTS real; mantenimiento del índice no cambia el rank sin invalidar
    ese token. Orden/encoding canónicos y transacción de lectura explícita hasta
    terminar de obtener la página, sin migración ni caché persistente.
    No se compara `PRAGMA data_version` entre conexiones distintas. Si cambió la
    generación, se rechaza el cursor antes de usar su rank con `InvalidInput` y
    razón estructurada `corpus_changed`; la UI reinicia la consulta desde la
    primera página mediante sus requests existentes, sin anexar una página vieja.
    El listado `MeetingQuery` conserva su keyset fecha/ID y su contrato original
    frente a inserciones: no se invalida por esta regla de búsqueda. Se prueban
    mutaciones desde otra conexión, incluidas inserciones no coincidentes, y la
    continuidad entre conexiones con corpus estable. No cambian criterios del
    hito, flujos públicos, retención, índice persistente, dependencias ni umbrales
    p95/heartbeat. **Cost if wrong:** ajustar fingerprint/cursor y su recuperación
    interna antes de cerrar M3, conservando resultados completos, guards de borrado
    y la paginación de listado ya definida.

46. **Ruling:** para el handoff de modelos B/M3 se fijan defaults internos del
    SPEC sin cambiar funciones de producto. `MeetingQuery.text` filtra título;
    `SearchQuery.text` consulta texto. Fechas de query son strings ISO aware,
    validadas/canonizadas a UTC por el servicio; bounds nulos conservan su sentido.
    Ambos usan limit50, cursorNone, filtros vacíos e include_partialFalse; el opt-in
    de parciales rige listado y búsqueda como ya exige el hito. `MeetingPage.items`
    contiene `MeetingSummary(meeting, audio_available=False, partial=False)`, sin
    copiar ni inventar campos de Meeting; los tests acceden a `item.meeting.id`.
    Se aceptan los demás campos propuestos en el reporte M3 `shared-dto-request.md`
    para SearchHit/SearchPage/SearchCapabilities/CitationTarget, como dataclasses
    frozen/slots, con tuples inmutables. Disponibilidad se deriva de enlaces de
    revisión/estado registrado, no de recencia ni lectura de archivos por la UI.
    Se declara también `Citation(meeting_id, revision_id, segment_id, quote=None,
    start_char=None, end_char=None)`, solo referencia; el resolver M3 B verificará
    texto/offsets y ruta desde memoria. Target no resuelve ni autoriza audio en M3 A.
    `InvalidInput` canónico se expone desde memory.service, con razón estructurada
    keyword `reason` por defecto invalid_input; B define una sola clase y M3 la
    reutiliza, en particular corpus_changed. La factory retorna LibraryConnection
    nueva por operación y el consumidor la cierra. Models se entrega temporalmente
    tras congelar B4 y observar RED M3; ningún segundo writer, tipo duplicado o
    migración para este handoff. **Cost if wrong:** adaptar campos/serialización y
    callers antes de aceptar M3, sin rebajar los contratos de consulta, citas,
    borrado o fechas desconocidas.

47. **Ruling:** la query vacía normalizada de `SearchService.search` delega a
    `list_meetings` con los mismos filtros, límite y cursor; retorna MeetingPage,
    mientras una búsqueda no vacía retorna SearchPage. Se explicita la anotación
    interna `SearchPage | MeetingPage`: no se fabrica un SearchHit/segmento para
    representar una reunión, no se ejecuta MATCH vacío ni se amplía visibilidad.
    La UI sigue despachando texto vacío al listado. Su cursor fecha/ID conserva
    continuidad y queda fuera de la generación de búsqueda R45. Default completo
    y opt-in de revisión activa parcial siguen como el SPEC, sin inventar una
    revisión para reservas. Es precisión del flujo vacío ya acordado en §3 del
    diseño, no un comando o pantalla nuevo. **Cost if wrong:** adaptar anotaciones
    y despacho de consumidores conservando los dos DTOs, filtros y aceptación.

48. **Ruling:** se completa el contrato de lectura B4 que ya requiere Biblioteca,
    sin una API alternativa en UI ni nuevas tablas. `MemoryService.get_meeting(id)`
    retorna MeetingDetail coherente de DB con sus participantes, vínculos/roles y
    asignaciones; `list_participants(meeting_id=None)` retorna tuples de Participant
    con IDs/nombres reales para el filtro, globales o asociados según argumento.
    MeetingDetail agrega al final de sus campos existentes `participants`,
    `participant_links` y `speaker_assignments`, con tuples vacíos compatibles.
    Los vínculos son MeetingParticipant(meeting_id,participant_id,role=None) y las
    asignaciones SpeakerAssignment(meeting_id,revision_id,speaker_key,participant_id),
    con participant_id nullable como la DB; no se interpreta una etiqueta como
    identidad global. B implementa las lecturas y luego integra el guard R42 antes
    de exposición; M3 no consulta SQL ni reconstruye relaciones por su cuenta.
    ApplicationController expone su MemoryService real por una propiedad read-only
    `memory_service`, preservando la raíz inyectada y R40. M3 devuelve ahora el lease
    de models tras congelar sus DTOs; B agrega el contrato y entrega un commit
    acotado, sin importar toda la búsqueda M3 en su grupo. El RED independiente
    suplementario prueba estas lecturas antes del GREEN correspondiente. No cambia
    pantalla, comando, retención, dependencias ni criterio de terminado.
    **Cost if wrong:** adaptar DTOs/adaptadores de lectura y sus callers antes de
    aceptar B/M3, conservando una sola autoridad y la supresión de datos borrados.

49. **Ruling:** se corrige B4-R1 de la review independiente, dentro del mecanismo
    persist_state ya previsto en B4. La transición durable de estado y su evento
    dejan en la misma transacción el trabajo local necesario para publicar su
    snapshot. Si falla el write posterior al commit, una reconciliación posterior
    con DB sana debe reintentarlo aun cuando la reunión ya sea terminal; luego un
    rebuild conserva estado, ID y occurred_at originales del evento, sin crear
    otro evento para simular recuperación. Se reutiliza el journal y su protocolo
    idempotente; no hay segunda recuperación, proveedor, migración ni cambio de
    comportamiento de captura. RED independiente cubre el fallo transitorio en
    stale→interrupted y los terminales afectados antes del fix y re-review acotada.
    El full congelado en curso conserva su fuente/resultado histórico, no se
    modifica código ni tests durante esa corrida. **Cost if wrong:** ajustar el
    encolado/replay de snapshots y sus warnings, manteniendo el outcome realmente
    commiteado y toda la evidencia de origen.

50. **Ruling:** se concreta el adaptador interno ya requerido por R42/R45, tras
    review independiente del contrato B5/M3. B posee
    `memory.service.catalog_read_view(library)`, context manager que recibe una
    LibraryConnection fresca sin transacción activa; el caller la abre y cierra,
    B posee el lock acotado existente y la única transacción de lectura. Adquiere
    el lock antes de BEGIN y lo conserva hasta terminar generación y fetch; no
    migra, publica, repara ni abre otra conexión. Rechaza uso anidado sin tocar una
    transacción ajena. Search reemplaza su BEGIN/commit/rollback por ese contexto,
    conservando factory/finally-close. No hay lock o BEGIN recursivo: los writers
    ya bloqueados reutilizan solo el parser interno común. El valor inmutable
    SuppressionSnapshot expone `suppressed_meeting_ids: tuple[str, ...]` ordenado
    y `fingerprint: str`; las entradas canónicas quedan internas al productor.
    Los IDs son la unión de UUIDs del registro y reuniones cuyo ingest_sources
    coincide en el par exacto origen normalizado/fingerprint, resuelto en esa
    misma vista DB. El fingerprint versionado incluye entradas canónicas y esos
    IDs resueltos, para detectar cambios de visibilidad por aliases aun con el
    registro intacto. M3 lo incorpora a la generación R45 existente, conserva el
    corpus FTS real completo y excluye IDs en SQL antes de keyset/LIMIT, manejando
    sets vacíos/grandes sin filtrado tardío. Pending y complete suprimen; ausencia
    genuina es vacía y un registro inválido/inaccesible/inseguro falla cerrado con
    LibraryError existente. Se mantiene un parser y ninguna autoridad nueva de
    purga; no cambian protocolo, privacidad, migraciones, dependencias ni p95.
    Los tests B5 y la integración real con M3 deben probar estas condiciones; esta
    decisión y su review estática no son evidencia de implementación o aceptación.
    **Cost if wrong:** ajustar el adaptador interno antes del handoff, preservando
    una única autoridad de supresión y snapshot coherente de cada página.

51. **Ruling:** se fijan los defaults internos B5 tras revisar su propuesta
    a9b785a7 y el contrato independiente, sin cambiar R42/R50 ni el DoD. En models,
    valores frozen/slots `DeletionResult(status,meeting_id=None,reason='',warnings=(),
    error_category=None)` y `ReindexReport(indexed_meetings=0,indexed_segments=0,
    warnings=())`. Status es completed/pending/rejected; categorías existentes
    invalid_input/conflict/io/None. Reason usa códigos fijos invalid_input,
    not_found, conflict, busy, hook_failed, purge_failed, io o cleanup_pending,
    nunca texto de excepción/contenido para interpretar. InvalidInput/NotFound/
    Conflict/Busy previos a aceptación mantienen errores tipados y exits2/3/4;
    un resultado rejected tiene categoría explícita. Cualquier fallo ordinario
    tras barrera durable válida, incluso de una invocación anterior, produce
    pending con UUID canónico, reason y categoría io/exit4, nunca rejected ni
    NotFound por faltar filas SQL. Solo purga completa verificada y complete
    durable permiten completed/exit0. Registro inválido falla cerrado; no prueba
    rechazo de un intento posiblemente aceptado. Muertes de proceso conservan
    intención durable para replay. Reindex cuenta filas FTS realmente insertadas
    y sus reuniones distintas después de commit; excluye suprimidas/históricas/
    partial. Sin FTS devuelve0/0 y FtsUnavailable existente; otros errores de
    storage/Busy siguen tipados, sin aparentar éxito parcial.
    `before_delete: list[Callable[[str],None]]` termina sincrónicamente la
    liberación, no solo encola una señal. Se invoca sin transacción ni lock de
    catálogo que el GUI pueda necesitar; luego se adquieren locks existentes y
    se revalidan identidad, ownership, fase e inventario antes de nueva barrera.
    Tras fallo/ACK se consulta la fase actual para cubrir aceptación concurrente.
    El adaptador Qt futuro debe hacer stop/unload/invalidate de cargas en su hilo
    y esperar ACK acotado desde el worker, sin bloquear el hilo Qt ni tocar player
    desde el worker; su timeout concreto se fija al implementar ese adaptador.
    `_derived_row_purgers: list[Callable[[MemoryRepository,str],None]]` es registro
    privado de código confiable: corre en orden al inicio de la transacción SQL
    de cleanup final, antes de perder relaciones y retirar core/FTS. Usa esa misma
    conexión, solo SQL, sin commit/BEGIN/rollback/otra conexión/I/O/proveedor;
    fallo revierte juntos core/derivados y deja pending/replay idempotente.
    El registro privado es `.deletions/<uuid-canónico>.json` con solo
    schema_version1, meeting_id, origins de pares origin_path/origin_fingerprint
    y phase pending/complete. Inventario queda en pending_operations/proof A,
    nunca inferido del UUID/registro. El temp conocido conserva el rol del writer
    existente `.<uuid>.json.<token-mkstemp>.stage`: regular seguro, metadata-only,
    no se lee como barrera ni cambia visibilidad o autoridad antes del replace.
    Solo su writer limpia el temp propio probado; stale se retiene/reporta.
    Entradas finales corruptas/unsafe/inaccesibles o desconocidas fallan cerrado,
    sin purga inferida ni fallback vacío. Se valida versión/tipos/UUID del nombre
    y contenido, pares/fase y encoding canónico. La equivalencia real de páginas
    con búsqueda M3 se verifica en su rama integrada con la fuente B5 exacta;
    B prueba productor/SQL/guard, sin duplicar/vendorear búsqueda. Ambos registran
    ese resultado como interoperabilidad separada de sus CI/artefactos, antes de
    aceptar B5/grupos. Estas decisiones y su review son estáticas, no funcionalidad
    B5/M3/M4 aprobada. **Cost if wrong:** adaptar los contratos y sus callers antes
    del handoff, preservando fase durable, locks, privacidad y todos los gates.

52. **Ruling:** el adapter de ownership nativo B5 usa autoridad explícita de la
    composición existente, sin registro durable nuevo de raíces. La review de los
    callpaths96e8aed muestra que begin_capture/begin_processing retienen el lease
    OS canónico `.owners/<ID>.lock` antes de modificar SQL; protege el mismo ID
    aun con una raíz por-request desconocida para otro proceso. La apertura nativa
    obtiene UUID nuevo antes de reservar catálogo. Se cierra el tail real donde
    controller libera catálogo antes del cleanup nativo: retener catálogo hasta
    concluir cleanup nativo u ordenar primero el close nativo existente, respetando
    handles inyectados, idempotencia de owned_job y deadlines actuales. No se
    inventa un productor soportado que fuerce UUID viejo con solo un lock nativo.
    `MemoryService(data_dir,*,sessions_root:Path|None=None)` conserva las lecturas
    sin contexto; la composición pasa la raíz configurada real y el método privado
    `_register_sessions_root(root)` retiene raíces explícitas por proceso. Registrar
    StartRequest.output_dir antes de lanzar el worker sobre el MISMO servicio
    inyectado, sin reemplazar su data_dir. GUI/composición y RecoveryService que
    ya conocen la raíz la transmiten antes de cualquier delete/cleanup; CLI delete
    y reconciliación destructiva usan get_settings().TRANSCRIPTIONS_DIR dentro del
    settings_operation existente. El core no carga settings/.env por su cuenta.
    Sin contexto explícito, el chequeo destructivo falla cerrado con LibraryError
    recuperable existente/io4, no Busy que finja dueño probado; reads y reparación
    no destructiva continúan. Si ya hay barrera válida, falta de contexto deja
    pending/hidden según R51, nunca rechazo o rollback ficticio de la aceptación.
    Raíces absolutas lexicales se deduplican; validar raíz, `.capture_owners`, ID y
    rol de lock al usarlos y revalidar después del ACK R51. Usar probes/leases OS
    acotados existentes: después del ACK libre de locks R51 y la revalidación,
    adquirir/retener los aplicables y el canónico desde antes de hacer durable la
    barrera hasta terminar cleanup. El preflight previo al ACK no es aceptación;
    un dueño que aparezca durante ese ACK se detecta antes de nueva barrera.
    No crear raíces ni borrar archivos externos para descubrir dueños;
    ausencia de un path declarado no es prueba global de inactividad. Ningún
    ingest_source, receipt, manifest o paquete concede autoridad para inspeccionar
    otra raíz. No cambia retención, ubicación de datos, tráfico, procesos o UX.
    RED suplementario por autor distinto precede el delta: default explícito y
    custom, freshCLI/StartRequest/inyección, orden real de cleanup, lease canónico
    con raíz desconocida/fallo SQL, contexto ausente/unsafe, revalidación tras ACK
    y retención de leases durante cleanup. Se prueba en worktree separado del
    GREEN actual; fixtures/callers reciben contexto sintético explícito conforme
    al contrato, sin relajar assertions ni reclasificar el primer RED100. La review
    estática no verifica el adapter. **Cost if wrong:** ajustar composición y
    lifetime de leases antes de aceptar B5/M3; una autoridad durable más amplia
    sería otra decisión de §3, fuera de esta implementación mínima.

53. **Ruling:** la fachada reindex pendiente de M3 delega al único mantenimiento
    B5 mediante `SearchService(connection_factory, *, reindexer:
    Callable[[], ReindexReport] | None = None)` y `reindex() -> ReindexReport`.
    Es el adapter interno que SPEC/PLAN dejaron por fijar, no otro indexador ni
    control nuevo de producto. El constructor conserva los callers de lectura y
    almacena el callback sin ejecutarlo. Reindex llama exactamente una vez al
    callback ligado a la instancia MemoryService real inyectada, retorna el MISMO
    reporte R51 y propaga sus errores canónicos sin envolver/reintentar/recontar.
    No usa factory, snapshot, conexión, lock, probe o migración propios, tampoco
    antes de delegar. Sin callback, solo esa operación falla con LibraryError
    existente; list/search/capabilities continúan disponibles. No confundir falta
    de mantenimiento con FTS ausente, inferir raíz de una conexión ni fabricar
    otro MemoryService. La composición real está en ApplicationUiAdapter de
    `ui/contract.py`: conserva el backend query explícito y, cuando la memoria
    inyectada soporta mantenimiento mediante capacidad opcional tipada separada,
    liga el método de ESA misma instancia junto a su data_dir existente. No agregar
    mantenimiento obligatorio a los protocolos de lectura ni exigirlo a fakes o
    backends solo-lectura. El nombre privado del protocolo es decisión del autor.
    RED independiente y archivo separado preceden implementación de la fachada:
    ausencia actual del método, delegación única/identidad/errores/sin recursos,
    composición real customroot y control solo-lectura. El suplemento guardado
    congelado no se modifica durante su corrida. Equivalencia real B5 antes/
    después/no-op, partial/fallback y generación R45 siguen siendo sus pruebas
    propias, sin cache o writer nuevo de invalidación. Review estática independiente
    READY en `search-reindex-facade-contract-review.md`; no es aceptación de código,
    B5/R52/M3 ni cambio de DoD. No cambia dependencias, tráfico, settings, privacidad
    o UX. **Cost if wrong:** corregir el adapter antes de aceptar M3, conservando
    una sola autoridad de escritura y los callers de lectura existentes.

54. **Ruling:** R52 no revoca la autoridad de staging propio que A ya estableció
    en R23/R30 ni cambia su retención. Manteniendo la misma `.memory.lock` que
    serializa toda preparación/publicación/reconcile, un orphan pre-journal bajo
    `<data_dir>/.staging/<operation_uuid>` conserva la limpieza de su registro
    `.publication.json` y copias descartables del protocolo mediante los guards A.
    Debe ser un path/UUID/rol válido y no estar protegido por una operación prepared;
    el plan propio versión1, operation_id coincidente e inventario admitido se
    validan junto con TODOS los hijos/roles/paths antes de unlink. Unknowns, links,
    subdirectorios, plan inválido o referencia de journal inconsistente se retienen/
    reportan. Un plan ausente no autoriza borrar contenido; el housekeeping de un
    directorio vacío conserva los guards/comportamiento A y no es este caso.
    Un nombre UUID o una lista de hashes solos no dan autoridad.
    Los hashes son inventario de copia, no prueba criptográfica de commit/ownership;
    no se inventa re-hash de una copia que pudo interrumpirse. Esta rama interna
    sin journal no requiere meeting_id ni contexto nativo porque solo descarta
    staging privado no comprometido: no toca fuente original, captura, destino/
    revisión comprometidos, estado, backups o memoria de otra operación. No se
    equipara operation_id con meeting_id ni se deducen raíces de origen/manifest.
    Paths con journal/identidad y cleanup meeting-owned/native conservan R52 y sus
    leases; no están exentos por esta aclaración. Errores de unlink se reportan con
    sus restos, sin fingir una transacción multi-file. El análisis independiente
    `r52-owned-staging-contract-analysis.md` verificó lock/plan/roles y el intervalo
    real entre plan y journal en96e8aed/edf7d48. El caso A before-stage mantiene
    exit73 y TODAS sus assertions, incluida ausencia final de staging; la revisión
    estática no es su corrida. El fix requiere primero ese RED real sobre el
    candidato R52, luego GREEN y review independiente acotada, sin omitir el caso
    ni tocar la definición de terminado. **Cost if wrong:** corregir ese límite
    conservando la exclusión de publicación y retención de roles desconocidos;
    ninguna ampliación a fuentes nativas o datos comprometidos queda autorizada.

55. **Ruling:** el perfil real de M3 identifica la generación completa y sus
    serializaciones por fila como coste dominante; se admite agrupar su encoding
    canónico en lotes internos fijos de256 filas. Se conservan TODOS los SELECT,
    campos, órdenes, documentos FTS reales, esquema, elegibilidad, relaciones,
    evidencia activa completa/parcial y fingerprint R50, en la misma instantánea
    hasta obtener la página. No hay caché, corpus reducido, segundo índice,
    conexión adicional, dependencia ni relajación de500ms/50ms. Cada lote JSON
    conserva los valores exactos y lleva longitud; cada fuente tiene terminador
    inequívoco. El dominio privado `here-search-corpus-v2/batch256` explicita el
    cambio de framing. Un cursor de búsqueda anterior se rechaza por el camino
    existente `InvalidInput(reason="corpus_changed")` antes de usar su rank; el
    keyset de listado y los campos opacos del cursor no cambian. La memoria queda
    acotada en cantidad de filas por lote, no en bytes: no se trunca texto ni se
    promete un límite ante valores individuales enormes. Es decisión interna,
    no aceptación de rendimiento: requiere controles públicos de cambios del
    corpus más allá del primer lote, regresión, review independiente y nueva
    medición real con todas las muestras. El p95 anterior1303,482595ms sigue
    fallado y la UI Busy sigue incompleta. **Cost if wrong:** ajustar framing o
    tamaño del lote y repetir sus controles/mediciones, manteniendo cobertura
    completa del corpus, invalidación segura y los presupuestos originales.

56. **Ruling:** publicar la preparación documental de M3 B no inicia su ejecución.
    Se aclaran las dos frases del draft que confundían el PR de preparación con
    el dispatch. Antes del GO siguen siendo obligatorios el A congelado/revisado
    con PR abierto, los heads/firmas y handoffs reales aceptados, los contratos
    documentados y cualquier PR adicional si cambian. Se conserva el rebase tras
    merge A; no se agrega un requisito de merge previo para empezar B. Ningún
    criterio, bloque de tarea, cierre, presupuesto o gate de código/aceptación/
    entrega se modifica. La publicación anticipada solo evita que el trabajo de
    documentación espere innecesariamente; un contrato pendiente no se presenta
    como productor aceptado. **Cost if wrong:** ajustar el documento y fijar sus
    bindings antes del dispatch, sin iniciar implementación con supuestos abiertos.

57. **Ruling:** la limpieza automática de pytest eliminó el catálogo temporal205
    después de sus corridas, no sus logs/muestras/bindings. Para el diagnóstico
    residual M3 se admite una única reposición sintética nombrada, en un TEMP
    dedicado fuera de `pytest-of-savar`, usando exactamente el generador/helper
    aceptado, sin copia ni cambio de carga. Se documentan fuente/helper,1000
    reuniones/100000 segmentos/98901 documentos FTS,220 registros/221 IDs, alias,
    fingerprint real y manifest/DB antes/después. No se afirma igualdad binaria
    con el input desaparecido. La materialización necesita ventana exclusiva y
    queda fuera de intervalos; las consultas siguen leyendo guard/generación/
    corpus completos, sin caché de resultados o digest. El fixture se preserva
    durante los diagnósticos para no repetir trabajo por retención de pytest.
    Warmups/control/instrumentación aportan diagnóstico, nunca un nuevo p95 ni
    aceptación;500ms/50ms y todos los fallos previos permanecen. El observer UI
    conserva su fixture original independiente. **Cost if wrong:** corregir el
    launcher y repetir solo el diagnóstico invalidado con nueva procedencia,
    conservando resultados y sin modificar producto, privacidad ni presupuestos.

58. **Ruling:** la traza real R55 confirma contención propia entre las lecturas de
    participantes, listado y búsqueda de la misma Biblioteca: la consulta vigente
    termina Busy/Retry visible sin resultados. Se corrige su coordinación interna
    de dispatch, conservando el último request/generation, descarte de callbacks
    obsoletos, GUI no bloqueada, cierre y drain real de workers. No se amplía la
    espera del lock, se debilita el guard ni se ocultan Busy externos/errores de
    requests vigentes; Retry conserva su función. No hay pantalla, flujo público,
    dependencia, proceso o setting nuevo. El RED público ya existente y la traza
    justifican el fix; tests UI, ocho queries reales, review independiente y nueva
    medición deben verificarlo. Sus tiempos instrumentados y gaps parciales no
    aprueban50ms ni500ms. El UI GREEN trabaja en su worktree propio sin integrar
    durante los bindings del diagnóstico query; cualquier integración espera su
    release o rebind explícito. **Cost if wrong:** ajustar dispatch/cancelación
    interna y repetir sus controles, manteniendo errores reales, ownership y los
    presupuestos originales.

59. **Ruling:** W3 y sus dos controles C5 se corrigen conservando ambos contratos.
    Se fija el seam interno `MemoryService.recovery_read_view(directory,
    declared_identity)`, context manager que devuelve la identidad resuelta real
    (`str | None`), sin inventar padre/revisión ni otorgar autoridad sobre roots.
    Usa el único parser B y una sola `.memory.lock`: valida primero todo registro
    y todos los UUID directos pending/complete. Con cero pares de origen, aliases
    vacíos están probados; una identidad conocida no depende de SQL innecesario.
    Con cualquier par, conserva la resolución coherente de aliases SQL o falla
    cerrado antes de audio/exposición. Un UUID de metadata o productor nativo
    no exime de aliases. None/opacos conservan la resolución legado existente,
    su ambigüedad/corrupción metadata-only y el control genuino sin catálogo ni
    barreras; nunca se interpreta registro inválido como vacío.
    El consumidor conserva los scopes de ownership existentes, revalida después
    de adquirirlos y compara identidad resuelta/owner retenido antes de inspección.
    El guard final mantiene la exclusión y, si necesaria, su vista SQL durante
    audio/reconstrucción/construcción del candidato, incluso si create=False no
    adquirió un owner-file ausente. No escapa un booleano desprotegido. Resolución
    preliminar no autoriza audio. Se factoriza un primitivo privado ya locked,
    sin nested public read view, segundo lock/BEGIN, parser o MemoryService.
    Discovery sin catálogo no instancia MemoryService solo para consultar el
    guard: su constructor normal inicializa SQL. Se conserva ese constructor y
    se comparte un único primitivo de módulo `recovery_read_view(data_dir,
    directory, declared_identity)`, con data_dir explícito y sin inicialización/
    migración SQL innecesaria; el método de la instancia es una delegación al
    mismo primitivo. Recovery usa la instancia ya inyectada cuando existe o ese
    primitivo con su root de composición actual, nunca otra instancia por defecto.
    La resolución/inspección read-only no introduce un SQLite nuevo; los writers
    conservan su inicialización y semántica de padre/revisión reales.
    Read scope no envuelve publish_memory/reconcile/provider ni otro writer;
    su handoff usa leases reales retenidas y revalidación del writer existente.
    Además catalog_read_view traduce fallos de SU setup, pero propaga intactos
    ValueError/OSError/errores de dominio del caller después del yield, conservando
    rollback/release. Service sigue con el GREEN principal; Recovery consume el
    API congelado en su WT/archivo propio. Tests RED independientes deben cubrir
    la matriz y lifetime, además de W3/C5 reales; no cambian expectativas.
    **Cost if wrong:** ajustar seam/lifetime y sus callers antes del merge,
    preservando supresión completa, errores reales y los guards de ownership.

60. **Ruling:** W2 conserva el plan privado v1 de tres campos y sus assertions;
    no agrega meeting_id, schema ni registro/inventario durable alternativo.
    Con SQL utilizable, todo stage asociado a la reunión se valida por journal,
    paths/plan/roles y R52 antes de purgar: se conserva ese journal o transfiere
    su inventario validado al delete journal existente hasta terminar. Denegación,
    unknown o inconsistencia conserva autoridad y pending/hidden.
    En recuperación ya aceptada pending sin autoridad SQL utilizable para probar
    el alcance, housekeeping R54 de copias privadas realmente no referenciadas
    ocurre bajo la misma lock ANTES de completar. No necesita inventar asociación
    stage→meeting para descartar copias que R54 ya autoriza. Si quedan restos que
    no pueden excluirse con evidencia del alcance pendiente, se preservan/reportan
    y esa recuperación no afirma complete; no se adjudican como owned ni se los
    borra para resolver la duda. Se usa estado observable, no una supuesta historia
    de pérdida de DB. No es rechazo global nuevo antes de aceptación ni regresión
    automática de tombstones ya complete; SQL fiable que prueba un stage ajeno
    conserva esa distinción. El costo conservador ante material inidentificable
    es pending/diagnóstico, sin garantía inventada de finalización selectiva.
    Todo cleanup B reutilizado mantiene preflight de TODOS los hijos/roles/paths
    y la dependencia W1: WAV antes de session.json y prueba de publicación al final.
    No basta mover un iterdir/unlink que pueda destruir primero su propia prueba;
    prueba ya perdida no se reconstruye desde UUID/sufijo/hash u origen externo.
    Tests intactos de SQL-loss/unknown/replay y controles A/W1 deben llegar a verde.
    **Cost if wrong:** ajustar precedencia/límite de pending y repetir controles,
    reteniendo incertidumbre y bytes desconocidos, sin ampliar autoridad de borrado.

61. **2026-11-06 — M3 A puede eliminar wrappers de filas en generación sin
    cambiar el token v2 ni sus inputs.** El RED de rendimiento sigue siendo el
    benchmark público real fallido; los controles nuevos de equivalencia no se
    presentan como RED si ya pasan. Solo los cursores de `_generation` pueden usar
    `row_factory=None` y codificar directamente los tuples de `fetchmany(256)`.
    La conexión canónica conserva `sqlite3.Row` para páginas/detalle y los demás
    lectores. No se cambia SQL, orden, cobertura completa de FTS/schema/evidencia,
    snapshot, supresión, framing v2, encoder ni tratamiento de valores/errores.
    Se exige igualdad de bytes/digest con v2 previo, límites de batches, errores
    y aislamiento de la factoría; no se promete mejora medida ni alcanzar 500 ms.
    No hay cache, SQL packing, UDF, dependencia o índice nuevo. Instrumentación
    con proxies necesita setters transparentes antes de otra corrida diagnóstica;
    no se agregan detecciones de proxies o bypasses al producto. Fuente y controles
    independientes en worktrees propios; runtime solo con ventana exclusiva.
    **Costo si falla:** retirar este cambio de representación o corregirlo y
    repetir equivalencia/regresiones; conservar todos los inputs y el presupuesto.

62. **2026-11-06 — El replay de recuperación transfiere exclusión al writer antes
    de tocar evidencia o reescribir el marker.** Un intent válido None/opaco puede
    sobrevivir sin mapping; un claim no-op no prueba un lease. Se fija
    `MemoryService.recovery_publication(directory, declared_identity,
    *, expected_identity) -> ContextManager[None]` como scope interno writer del
    MISMO servicio/root, después de salir del read guard. Antes de cualquier
    validación de sello/material o escritura del publisher, obtiene una sola
    `.memory.lock`, relee metadata/intent mínimos y revalida registro, aliases,
    identidad y padres/reservas reales con el parser/resolver existentes. Compara
    con la identidad cuyas leases reales retuvo el consumidor; un nuevo target
    o dueño no cubierto se rechaza tipado para revalidar, sin efectos previos.
    La comparación no es autoridad de ownership. Si sigue realmente unmapped,
    conserva la exclusión hasta terminar publicación y cleanup del marker;
    no inventa UUID/padre ni hace prepare_retry automático para este replay.
    El publisher conserva sus checks/rechazos de padre, reserva, hashes e import.
    Sus operaciones memory reutilizan un primitivo privado ya locked, acotado a
    este scope/instancia: no segundo parser/lock/conexión/BEGIN ni repo/SQL expuesto
    al consumidor. Ninguna transacción READ queda abierta durante FS/writer;
    las transacciones SQL breves existentes y leases reales aplicables se conservan,
    sin reacquirir recursivamente las ya retenidas. No es read scope alrededor de
    un writer/proveedor. El consumidor deriva intent/revision/status frescos dentro
    del scope, usando el publisher existente; processing.py conserva su lease
    cerrado salvo necesidad concreta demostrada y asignada por root. No se agrega
    warning deshabilitante, nueva política de ownership ni otra DoD. Productor
    service y consumidor recovery tienen escritores distintos; RED independiente
    de las intercalaciones mapping/owner/delete precede a GREEN y sus reviews.
    Los 40 pases/review del reader R59 siguen válidos solo para ese scope previo.
    **Costo si falla:** conservar intent y bytes, corregir el handoff y repetir
    sus controles; nunca aceptar un rechazo SQL tardío como exclusión previa.

63. **2026-11-06 — Generación puede reutilizar un encoder local y omitir chequeos
    de ciclos imposibles en el dominio SQLite canónico.** Se permite un
    JSONEncoder por operación, con los mismos parámetros de formato/error, y
    `check_circular=False` solo para batches de tuples del cursor nativo R61:
    open_library no habilita conversores detect_types, conserva text_factory str
    y no hay serializer default personalizado. Las celdas nativas son escalares
    None/int/float/str/bytes; no pueden referir al batch o a sus filas. No se
    extiende esta prueba a fábricas/conversores que produzcan contenedores.
    El encoder retiene configuración, nunca resultados/corpus/digests, y no se
    comparte entre operaciones. Se conservan SQL, fuentes completas, guard/snapshot,
    orden/batch256, bytes/framing v2, errores de BLOB/no finitos y memoria acotada
    por filas. Review independiente verifica esa premisa y los controles reales
    contra el oráculo v2; el RED de presupuesto vigente es p95 848,67978 ms fallido.
    No se promete ahorro, C encoder reutilizado ni alcanzar 500 ms. No nuevo codec,
    SQL packing/JSON/UDF, cache, índice, dependencia o menor corpus. Runtime y nueva
    medición requieren sus ventanas concretas; no se repite fuente sin cambios.
    **Costo si falla:** conservar chequeo de ciclos/corregir reutilización y repetir
    equivalencia/regresiones, sin relajar inputs, errores ni presupuesto.

64. **2026-11-13 — El usuario indicó que no se solicite review a Copilot.**
    La indicación reemplaza el requisito de solicitar y recibir review de Copilot
    de los rulings 17 y 20 para los PR pendientes. Se conserva la revisión
    independiente, la evidencia en el PR, CI de Windows verde sobre el head
    final, el merge protegido de §7 y el registro en DELIVERY. Las reviews de
    Copilot ya recibidas conservan su historial y sus respuestas.
    **Costo si falla:** si el usuario restablece ese requisito, pedir review sobre
    el head vigente de cada PR que siga abierto antes de mergear.

65. **2026-11-13 — Defaults internos del export portable v1.** La fachada recibe
    la instancia compuesta de `MemoryService`. El callback de progreso recibe
    bytes acumulados de payload y la cancelación se consulta con un callable
    sin argumentos. Cancelar antes de publicar levanta `ExportCancelled`, una
    categoría local de `LibraryError`, y ejecuta la limpieza del temporal propio.
    `manifest.json` lista `files` con `path`, `size` y `sha256` en hex minúsculo.
    `meeting.json` contiene `audio_assets` y cada `revision.json` sus `audio_links`
    con nombre fuente seguro. El audio omitido conserva metadatos y enlaces,
    usa estado `missing` y ruta portable nula. El modo inicial usa ZIP_STORED
    para mantener los límites de ratio del importador. Los defaults se comparten
    con el importador y quedan sujetos a los tests de round-trip. Claims y
    respuestas esperan el handoff de M4 B.
    **Costo si falla:** ajustar el contrato privado y sus fixtures antes de
    publicar formato 1, conservando identidad, hashes y aceptación.

66. **2026-11-13 — Prototipo SQLite nativo acotado para el p95 de M3 A.** El
    usuario autorizó un prototipo de diagnóstico en worktree separado, con
    corpus sintético y el mismo recorrido público, guard, proyecciones completas,
    oráculos y presupuesto estricto de menos de 500 ms. Los insumos de compilación
    quedan en el scratch del worktree con versiones y hashes registrados. La
    autorización cubre la medición. Incorporar una dependencia compilada al
    producto requiere una decisión posterior. El resultado queda como evidencia
    de diagnóstico y no modifica la definición de terminado ni el criterio.
    **Costo si falla:** descartar el prototipo, conservar el candidato funcional y
    mantener abierto el criterio de rendimiento.

67. **2026-11-13 — Lectura acotada de metadatos ZIP de portabilidad v1.**
    La inspección comprueba los encabezados del directorio central en el mismo
    archivo abierto y admite hasta 32 MiB de directorio y 8 MiB de manifiesto.
    El formato exportado usa nombres de rol canónicos con UUIDs y números, una
    entrada compacta por archivo y sin comentarios de payload. Incluso con
    10.000 roles, sus metadatos quedan por debajo de esos topes. El manifiesto
    comprimido admite 1,125 MiB extra para la expansión normal de DEFLATE.
    Se revisan como máximo 64 campos extra por entrada antes de llamar a
    `zipfile`, incluyendo la identidad de cualquier alias Unicode. Se rechaza
    relleno excesivo antes de cargarlo. Se preservan ZIP64 y los límites de
    10.000 entradas, 20 GiB declarados y ratio 100:1, sin extraer archivos al
    inspeccionar. Los checks de tamaños y SHA-256 de payload esperan staging.
    **Costo si falla:** ajustar el presupuesto de metadatos sobre archivos
    válidos y repetir pruebas hostiles, sin aflojar límites de payload.

68. **2026-11-13 — Límite simétrico para el JSON de paquetes portables.** El
    usuario autorizó 32 MiB acumulados para los documentos JSON de cada paquete,
    aplicado antes de publicar una exportación y antes de cargar payloads en la
    importación. Se conserva el límite total de 20 GiB y el de 8 MiB del
    manifiesto. El usuario puede dividir selecciones grandes en varios paquetes.
    La implementación y las pruebas de borde quedan pendientes en esta pausa.
    **Costo si falla:** medir el uso de memoria y ajustar la lectura por lotes
    bajo una nueva decisión de alcance, conservando la simetría del formato.

69. **2026-11-20 — Reanudación y modelo de ejecución.** El usuario reanuda
    M3–M5 desde la pausa y elige GPT‑6.2 Sol para los chats y subagentes activos.
    La orden se aplica a los modelos que ejecutan el trabajo de ingeniería. El
    modelo de producto de M4 se decide en su propio hito según ruling 7.
    **Costo si falla:** reactivar el rol correspondiente con el modelo indicado
    desde su rama y sus recibos, sin duplicar el trabajo ya entregado.

70. **2026-11-20 — Candidato Windows para reproducción WAV de M3 B.** Se prueba
    el plugin Media Foundation de Qt Multimedia 6.11.2 que trae el wheel fijado
    de PySide6. El paquete registra el módulo, la DLL y el plugin en su inventario
    y adjunta los avisos de Qt Multimedia, `dr_libs` y TLSF. La revisión estática
    verificó la procedencia de los binarios y de los avisos. El workflow debe
    verificar los archivos producidos y el smoke posterior del instalador. La
    carga del backend y el seek se verifican con audio sintético reproducido en
    el ejecutable congelado. La selección es provisional hasta esas corridas.
    Windows 11 N requiere Media Feature Pack para este backend.
    [Microsoft Support](https://support.microsoft.com/en-us/windows/experience/platform-variants/media-feature-pack-for-windows-n)
    **Costo si falla:**
    revisar el backend de Qt y sus avisos antes del gate de distribución y
    repetir el build y el seek con el candidato que corresponda.

71. **2026-11-20 — Alcance del heartbeat de M3 A.** La instrumentación del
    arranque registró ocho `VACUUM` de reconciliación y cambios de fase de
    tombstones antes del primer tick. El SPEC mide los gaps durante una
    consulta. El arnés usa la inyección `recovery_service` que ya existe para
    aislar ese trabajo de arranque. Mantiene el adaptador de consultas, el
    catálogo, la vista de supresión, workers y render reales. Exige las mismas
    ocho consultas y el límite de 50 ms, con verificación de cuentas y huellas
    antes del arranque, al medir y después del drenaje. El fallo anterior se
    conserva como diagnóstico de arranque. **Costo si falla:** corregir el
    arnés y repetir la corrida con el mismo catálogo y los mismos límites.

72. **Ruling:** si el `audio.wav` implícito y una ruta declarada en
    `capture_sources` comparan igual como `Path` de Windows, el reintento
    exige además identidad física del archivo con `samefile`, después del
    guard del rol. Se conserva la autoridad de captura v1 para alias
    legítimos del mismo archivo.
    **Cost if wrong:** habría que revisar la compatibilidad de alias y
    repetir los controles de archivos distintos y del mismo archivo.

73. **Ruling:** la sonda aislada de reproducción usa el reloj QPC en
    unidades de 100 ns del mismo `GetBuffer`. Entre paquetes compara el
    avance del reloj con los frames y tolera hasta 1 ms inclusive.
    Ante discontinuidad verifica ambas orillas. También verifica el flag
    `TimestampError` del paquete y los 200 ms de silencio. El criterio
    de seek sigue en 250 ms y la sonda no persiste PCM.
    **Cost if wrong:** corregir la comprobación temporal, recalibrar y
    repetir la observación de audio antes de certificar nivel 3.

74. **Ruling:** el reporte parcial de importación conserva en orden los
    resultados confirmados. Si el COMMIT es incierto, informa el UUID
    afectado por separado y conserva su staging. Un fallo de cleanup
    genera una advertencia de lote. El resultado de error conserva el
    código 4. Qt muestra cada resultado en la posición del manifiesto
    y refresca la biblioteca solo tras un commit confirmado.
    **Cost if wrong:** habría que corregir los reportes de CLI y Qt y
    repetir los controles de rollback, COMMIT incierto y cleanup.

75. **2026-11-27 — Extensión SQLite compilada para M3 A.** El usuario
    autoriza incorporar la extensión y su toolchain de Windows al producto
    y pide continuar hasta cerrar M5. Ruling 66 conserva el alcance histórico
    de los prototipos. El candidato de producto mantiene los bytes, los
    cursores v2 y la compatibilidad legada, la vista y supresión R50, el
    ranking y la ruta canónica ante entradas fuera del dominio nativo.
    El binario se construye con insumos fijados y verificables, con procedencia
    y avisos en la distribución. La aceptación exige equivalencia, p95 de
    búsqueda <500 ms, heartbeat <50 ms, revisión independiente y CI Windows
    con el head exacto antes del merge protegido. Los demás gates de M3–M5,
    ruling 64 y la omisión por ruling 5 conservan su alcance.
    **Cost if wrong:** corregir o retirar el acelerador y repetir los controles
    y gates sobre el candidato resultante, conservando los resultados previos.

76. **2026-11-27 — Acelerar el encoding de ACTIVE dentro de R75.** El
    5+40 sin instrumentación de `4ba043e` dio 530,14 ms p95 y falló. La
    medición 2+8 separada en el mismo head registró 246,94 ms de mediana
    para ACTIVE, 116,78 ms para FTS nativo y 2,78 ms para cargar la DLL.
    Se prioriza el encoding de filas ACTIVE en la extensión ya autorizada.
    Python conserva la consulta y el ORDER BY canónicos, batch256, framing
    y SHA; SQLite entrega bytes JSON idénticos para TEXT/INTEGER/NULL.
    Todo valor fuera del dominio reinicia la sección canónica dentro
    de la misma vista R50, conservando el orden de errores. Sin cambios de
    esquema, formato, supresión, ranking, presupuestos o toolchain. La
    medición instrumentada es nivel 2 diagnóstico. Solo un 5+40 público
    nuevo y un heartbeat nuevo del candidato pueden satisfacer los gates.
    **Cost if wrong:** corregir o retirar esta ruta y repetir equivalencia,
    regresiones y los gates del candidato con recibos nuevos.

77. **2026-11-27 — Checkout exacto para los gates Windows.** En un evento de
    pull request, CI y el build de Windows usan el SHA del head publicado
    como ref de checkout. Push y despacho manual usan el SHA del evento.
    Antes de verificar, el orquestador comprueba que el head incluye el
    estado de `origin/main`. La revisión, la evidencia de CI y la
    procedencia del paquete se vinculan al head que pasa a
    `--match-head-commit`. Se conservan los jobs y los requisitos de §7.
    **Cost if wrong:** corregir la referencia y repetir los gates en el
    head revisado.

78. **2026-11-27 — Evidencia del seek de M3 B.** El criterio 13 conserva el
    ensayo sobre WAV real y el umbral de 250 ms. La medición de nivel 3
    corresponde al paquete Windows de `912f63f` y su mayor error absoluto
    más incertidumbre fue 36,244753 ms. El paquete integrado `063d974`
    conserva el resolver de citas, la UI, el reproductor y el único
    backend Media Foundation. El preflight R50 se verificó por separado
    con la suite exacta. La comparación de nivel 2 verificó rutas y
    hashes idénticos de 155 componentes de reproducción y 154 entradas
    de la biblioteca estándar congelada. La revisión independiente
    confirmó que estos alcances satisfacen el criterio y el gate de
    paquete exacto. El intento de repetir la medición quedó sin lectura
    al bloquearse el escritorio. La instalación limpia de M5 sigue su
    protocolo propio.
    **Cost if wrong:** repetir las cuatro marcas sobre el binario que
    cambie la cadena de reproducción y actualizar la evidencia.

79. **2026-11-27 — Lectura de evidencia de M4 A.** Memoria ofrece a
    inteligencia una operación R50 de recuperación con selección explícita
    y OR literal, separada del cursor v2 de Biblioteca. El ranking usa BM25
    global para completas y considera candidatos por rondas entre reuniones.
    La ventana de metadatos es hasta cuatro veces el total más un marcador
    de truncamiento. Vecinos y coincidencias comparten el presupuesto,
    con lectura acotada de texto y conteo de caracteres Unicode aun con NUL.
    El resumen explícito continúa por ordinal en una sola revisión. Una
    vista R50 nueva revalida las citas antes de publicar. Se conservan los
    presupuestos y requisitos del hito.
    **Cost if wrong:** ajustar el contrato interno y repetir recuperación,
    cobertura y revalidación sobre el corpus de aceptación.

80. **2026-11-30 — Modelo de inteligencia de M4 A.** El valor por defecto
    de `INTELLIGENCE_MODEL` es `gpt-6-luna`. Tiene Responses y Structured
    Outputs. El adaptador configura esfuerzo `none` para este modelo y
    mantiene el límite de salida del presupuesto. El modo local sigue
    predeterminado. OpenAI recomienda Luna como reemplazo de GPT-4.1 mini,
    cuyo retiro anunció para el 14 de enero de 2027.
    [Modelo](https://developers.openai.com/api/docs/models/gpt-6-luna)
    [Calendario de retiros](https://developers.openai.com/api/docs/deprecations)
    Corregir esta elección requeriría repetir el foco de transporte
    simulado y el smoke opt-in sobre un modelo compatible.

81. **2026-11-30 — Campos opcionales de extracción en M4 A.** **Ruling:** en
    modo proveedor, se conserva el dueño o plazo opcional solo si su texto
    literal está ligado a la misma cláusula de acción. Si el literal solo
    aparece en otro contexto citado, el campo queda nulo. Si el literal no
    está en las fuentes citadas, se mantiene el rechazo. En modo local,
    una fecha en una cláusula relativa que describe el objeto de la
    acción deja el plazo nulo. **Cost if wrong:** ajustar las reglas de
    asociación y sus pruebas para recuperar los campos omitidos con
    respaldo literal.

82. **2026-11-30 — Abstenciones transitorias en M4 B.** **Ruling:** por
    decisión explícita del usuario del 2026-11-30, `insufficient_evidence`
    se muestra en la consulta activa. La abstención queda fuera de la
    persistencia de respuestas, preguntas y dependencias, del historial y
    de la reutilización desde caché. El contrato público de `Answer` se
    conserva. Los resultados `ok` mantienen su ciclo de vida persistente.
    **Cost if wrong:** definir la retención y visibilidad históricas de las
    abstenciones y adaptar persistencia, invalidación y pruebas de M4 B.

83. **2026-11-30 — Equivalencia de caché en M4 B.** **Ruling:** a partir de
    la revisión de `m4_product_contract_review_sol` sobre `6c45607`, un
    acierto de caché exige que coincidan la identidad derivada de la
    solicitud y la configuración, la secuencia ordenada de bloques
    `(meeting_id, revision_id, segment_id, content_hash)` recuperados
    bajo la vista protegida actual y la cobertura que se muestra en la
    respuesta. La clave o el predicado de acierto puede comprobar esta
    equivalencia. Dos reuniones activas distintas pueden compartir el
    mismo hash de transcripción, por lo que los hashes por sí solos
    son insuficientes. Las tuplas de origen distintas se conservan de
    forma persistente para invalidación y purga. Se mantienen el alcance
    y la retención vigentes, incluidas las abstenciones de ruling 82.
    **Cost if wrong:** ajustar la identidad o la comprobación de caché
    y repetir las pruebas de reutilización, invalidación y purga.

84. **2026-11-30 — Uso informado por el proveedor en M4 B.** **Ruling:** los
    campos de uso existentes guardan los contadores oficiales del SDK
    correspondientes al único intento que produjo la respuesta aceptada,
    incluida la reparación cuando produjo esa respuesta. Los contadores
    describen ese intento. La operación completa y su facturación quedan
    fuera de su alcance. Cada valor ausente queda nulo y se conserva el
    cero informado. El costo queda nulo salvo que el proveedor informe
    el costo real. Se excluyen las estimaciones de costo y los payloads
    crudos. Se conservan la experiencia, retención y reglas de los rulings
    82 y 83. El contrato técnico está detallado en `fed104f`.
    **Cost if wrong:** ajustar la proyección y sus pruebas, y revisar la
    atribución de los contadores persistidos.

85. **2026-11-30 — Inventario persistente de fuentes en M4 B.** **Ruling:**
    dentro de las tres tablas previstas, `answers` guarda el inventario
    como JSON canónico, tipado y validado en una columna `TEXT`. Contiene
    tuplas distintas `(meeting_id, revision_id, content_hash)`, incluidas
    las fuentes de contexto sin cita visible. La respuesta y el inventario
    se guardan de forma atómica. El repositorio recorre el inventario con
    el iterador JSON de SQLite para la purga R51, incluidas las referencias
    sin cita. Las primitivas JSON de SQLite 3.53.1 se confirmaron en
    memoria con valores sintéticos. Se conserva la ubicación de
    almacenamiento, la retención y los rulings 82, 83 y 84.
    **Cost if wrong:** migrar la representación del inventario y repetir
    las pruebas de purga e invalidación.

86. **2026-11-30 — Ubicación de preferencias de Windows en M5 A.**
    **Ruling:** por decisión explícita del usuario del 2026-11-30, se usa
    un único archivo de preferencias por usuario en
    `%LOCALAPPDATA%\here\settings.json`. Guarda la raíz activa de la
    biblioteca y permanece en esa ubicación cuando la biblioteca se
    traslada. Se conserva la migración atómica y verificada de la raíz de
    datos. Las credenciales siguen en su fuente `.env` separada y el
    traslado excluye su copia. Esta decisión resuelve el descubrimiento
    del archivo de preferencias y conserva la precedencia de entorno y
    los overrides vigentes. El alcance es la preparación de preferencias.
    La implementación ejecutable de M5 A espera el cierre de M4.
    **Cost if wrong:** adaptar la migración y la recuperación de la raíz
    activa, y repetir las pruebas de arranque.

87. **2026-11-30 — Continuidad de la fuente dotenv al mover la biblioteca.**
    **Ruling:** por decisión explícita del usuario del 2026-11-30, mover
    la biblioteca desde Ajustes conserva la fuente `.env` que Here
    usaba antes del traslado. Un `HERE_ENV_FILE` explícito mantiene
    su precedencia. El arranque conserva la precedencia y la búsqueda
    de respaldo de dotenv vigentes. La nueva raíz de la biblioteca
    queda fuera de esa resolución y el traslado excluye la copia de
    credenciales.
    **Cost if wrong:** recuperar la continuidad de la configuración
    del proveedor y repetir las pruebas de migración y reinicio.

88. **2026-11-30 — Borrado de reuniones después de un traslado en M5 A.**
    **Ruling:** decisión explícita del usuario del 2026-11-30: «Sí, borrar
    en ambas ubicaciones administradas (recomendado). Here aplica el
    borrado de esa reunión a la raíz activa y a la copia anterior cuya
    pertenencia pueda verificar.» El origen queda intacto hasta que el
    usuario selecciona una reunión y confirma su borrado en Ajustes. El
    borrado reutiliza las autoridades existentes para probar que la copia
    anterior pertenece al traslado. Quedan fuera las copias ajenas, el
    borrado de una raíz entera y los archivos `.env`. Mientras quede sin
    limpiar una copia administrada registrada, el borrado global queda
    sin certificar y la generación anterior queda fuera de la
    reactivación automática.
    **Cost if wrong:** corregir la autoridad sobre la copia anterior y
    repetir las pruebas de borrado, recuperación y traslado.

89. **2026-11-30 — Pregunta original en respuestas portables de M5 B.**
    **Ruling:** decisión explícita del usuario del 2026-11-30: «Incluir la
    pregunta original. El texto viaja junto con la respuesta y sus citas
    cuando todas las fuentes están incluidas.» Solo se exporta una
    respuesta visible y elegible si el paquete incluye todas sus
    dependencias R85, incluidas las que carecen de cita visible.
    `omitted` contiene únicamente IDs de respuestas elegibles cuyas
    dependencias están incompletas para la selección. Las respuestas
    suprimidas quedan fuera del paquete y de `omitted`, incluido su ID.
    La importación conserva la pregunta, la respuesta y sus citas como
    registro consultable, sin habilitar reutilización de caché conforme
    a R83 ni efectos automáticos. Se excluyen material crudo del
    proveedor y secretos.
    **Cost if wrong:** ajustar el formato y las pruebas de exportación e
    importación, incluidas las de dependencias y supresión.

90. **2026-11-30 — Coordinación del log local de M5 A.**
    **Ruling:** la escritura, rotación y poda del log, así como su lectura
    para diagnóstico, usan un `FileLease` compartido por raíz de datos.
    Si el log no se puede escribir, la operación del usuario sigue. Al
    cambiar de raíz se desvincula el sink anterior, incluso si el destino
    no admite escritura. Si la lease está ocupada temporalmente, se
    descarta solo el evento en contención. Un sink válido vuelve a operar
    cuando se libera la lease. La salida intencional de la CLI y sus
    mensajes seguros se emiten por sus streams correspondientes, fuera
    del log. Siguen vigentes la retención de la biblioteca y los criterios
    de aceptación.
    **Cost if wrong:** revisar la coordinación entre procesos y repetir las
    pruebas de contención, rotación, cambio de raíz, diagnóstico y salida CLI.

91. **2026-11-30 — Borrado tras una cadena de traslados en M5 A.**
    **Ruling:** decisión explícita del usuario del 2026-11-30: «Borrar en
    todas las copias administradas verificadas (recomendado). Here conserva
    la cadena de traslados y elimina la reunión seleccionada en C, B y A al
    confirmar.» Complementa R88. Se verifica la pertenencia de cada raíz
    y del material de la reunión antes de modificar una copia retenida.
    El traslado conserva las copias. Si queda una copia registrada por
    verificar o limpiar, se informa como pendiente y la reunión sigue
    suprimida en la raíz activa.
    **Cost if wrong:** corregir el registro de la cadena, la verificación de
    pertenencia y el reintento de borrado entre raíces.

92. **2026-11-30 — Recuperación de respuestas portables tras perder el catálogo.**
    **Ruling:** las preguntas y respuestas portables se conservan en el
    catálogo existente. Si se pierde por completo el catálogo local, la
    reconstrucción usa los recibos de reuniones. Una respuesta portable
    vuelve a publicarse solo si el usuario reimporta explícitamente el ZIP
    y Here verifica el inventario R85 completo, incluidas las dependencias
    sin cita visible, y todas las citas. Se conserva el replay de
    supresión R42 y la purga R51 para impedir la reaparición de respuestas
    eliminadas. Las respuestas importadas siguen fuera de la caché R83.
    Se usan el almacenamiento y el flujo de importación vigentes.
    **Cost if wrong:** revisar la reconstrucción y el reintento de
    importación, y repetir los controles de dependencias R85, supresión
    tras perder el catálogo y exclusión de caché.

93. **2026-11-30 — Alcance de «Borrar mis datos» después de un traslado.**
    **Ruling:** decisión explícita del usuario: «La biblioteca activa y todas
    sus copias administradas verificadas». «Borrar mis datos» requiere una
    acción explícita con confirmación. Con o sin traslados, se conservan
    las credenciales y los archivos ajenos. Antes de intervenir se verifica
    la pertenencia de cada ubicación y de su material administrado. Las
    ubicaciones desconocidas y las rutas externas quedan fuera del alcance.
    La desinstalación conserva los datos. R88 y R91 siguen rigiendo la acción
    de borrado de una reunión seleccionada.
    **Cost if wrong:** corregir la verificación de pertenencia y repetir
    los controles de borrado, desinstalación y preservación de datos ajenos.

94. **2026-11-30 — Fuente dotenv en el primer arranque instalado tras un traslado en desarrollo.**
    **Ruling:** por decisión explícita del usuario, si al trasladar la
    biblioteca en desarrollo la única fuente dotenv implícita era la del
    repositorio, el primer arranque instalado o frozen usa el archivo
    `.env` de usuario. Si ese archivo falta, la credencial queda ausente.
    El arranque instalado lee el archivo del repositorio únicamente si
    el usuario lo selecciona explícitamente. `HERE_ENV_FILE` conserva
    su prioridad. Un traslado normal conserva la fuente implícita de
    usuario que corresponda según R87.
    **Cost if wrong:** corregir la selección de dotenv en el límite entre
    desarrollo e instalación y repetir los controles de primer arranque
    y de continuidad de la fuente de usuario.

95. **2026-11-30 — Material original al eliminar una reunión.**
    **Ruling:** por decisión explícita del usuario, al confirmar «Eliminar
    reunión» se borran también el audio y la transcripción originales de
    la grabación creada por Here en `sessions`, cuando se verifica su
    pertenencia. El alcance incluye la biblioteca activa y todas las copias
    administradas verificadas. Si falta prueba de pertenencia de una copia
    de la grabación propia, esa copia se informa como pendiente. El
    material importado y el ajeno se conservan. Se aplican R42, R50, R51,
    R52, R88 y R91. R93 rige la acción separada «Borrar mis datos».
    **Cost if wrong:** corregir la prueba de pertenencia y repetir los
    controles de borrado y preservación de originales en cada raíz.

96. **2026-11-30 — Referencias dotenv históricas sin prueba de procedencia.**
    **Ruling:** por decisión explícita del usuario, si `settings.json`
    conserva una referencia de desarrollo histórica que guarda solo la
    ruta del `.env`, sin prueba de procedencia, el arranque instalado usa
    el `.env` de usuario. `HERE_ENV_FILE` permite elegir explícitamente
    la ruta anterior. El arranque conserva los datos de `settings.json`
    sin inspeccionar la biblioteca antigua ni escribir una migración.
    R87 y R94 siguen vigentes para fuentes con procedencia comprobada.
    **Cost if wrong:** corregir la selección de fuente para referencias
    históricas y repetir los controles de arranque y preservación de
    preferencias.

97. **2026-11-30 — Custodia de originales nativos tras contención y recuperación.**
    **Ruling:** decisión técnica del orquestador al aplicar R95. La marca
    local de la lease identifica un original potencial. Si falta prueba
    de custodia, la copia se informa como pendiente. El registro auditado
    de la creación fresca puede reintentarse bajo la lease viva y con
    la misma identidad de directorio. El borrado requiere el inventario,
    la publicación, la prueba de pertenencia y el consentimiento ya
    acordados. La custodia portable queda fuera de esta decisión.
    **Cost if wrong:** corregir la vinculación entre creación, lease e
    identidad del directorio y repetir los controles de contención,
    recuperación y borrado pendiente de R95.

98. **2026-11-30 — Reintento acotado del reemplazo de ajustes en Windows.**
    **Ruling:** decisión técnica delegada del orquestador. Ante acceso
    denegado o una infracción de compartición o bloqueo de Windows
    (códigos 5, 32 o 33), mantener la lease de escritura y los mismos
    bytes preparados, revalidar ambas rutas y reintentar el reemplazo
    atómico dentro de la ventana de contención de 250 ms de FileLease.
    Antes de cada intento de publicación de un traslado se vuelve a
    comprobar si se solicitó Cancelar. Si se solicitó antes del reemplazo,
    se conserva la biblioteca anterior.
    Si persiste el fallo, informarlo y conservar intactos los ajustes
    anteriores. Se conserva la política de datos vigente.
    **Cost if wrong:** corregir el límite y las guardas del reintento,
    y repetir los controles con lectores concurrentes y fallo persistente.

99. **2026-12-01 — Perfil sintético para la salida del instalable en reposo.**
    **Ruling:** iniciar el smoke de la GUI instalada con ajustes R86
    inicializados y sintéticos bajo un LOCALAPPDATA aislado, con bandeja
    e inicio de sesión desactivados. Así se prueba el cierre de la ventana
    en reposo sin la intervención del diálogo modal de primer uso.
    El primer inicio tiene pruebas propias y conserva su aceptación en
    una instalación limpia de M5 C. La política de producto se conserva.
    **Cost if wrong:** corregir la preparación del perfil y repetir el
    smoke del instalador y los controles de primer inicio afectados.

100. **2026-12-01 — Reproducción portable tras reconstruir un catálogo trasladado.**
     **Ruling:** tras una pérdida de catálogo R92, el directorio activo debe
     coincidir con el destino verificado del traslado. Si cambia la identidad
     del archivo SQLite y falta el journal de publicación portable anterior,
     la reproducción de solo lectura requiere el grupo completo sellado, la
     fuente restaurada exacta en el catálogo, el recibo del enlace de audio y
     el historial verificado de traslado para esa reunión. El WAV se abre en
     la raíz activa. El origen anterior queda fuera de las operaciones de
     archivos y las reglas de custodia y borrado R95/R97 conservan su autoridad.
     **Cost if wrong:** ajustar la verificación de procedencia y repetir los
     controles de citas, reconstrucción R92 y custodia mixta.

101. **2026-12-01 — Bucle de eventos en el fixture de inicio minimizado.**
     **Ruling:** la prueba de inicio minimizado sustituye la fábrica de
     QApplication (`gui.application_instance`) para que `exec()` devuelva
     un código centinela que la prueba verifica. El fixture usa el escritorio
     y los widgets reales y conserva los cuatro escenarios de arranque.
     Se conserva el smoke de salida de la aplicación instalada de R99.
     **Cost if wrong:** reimplementar el control del bucle en la prueba y
     repetir el foco, CI y la verificación del payload.

102. **2026-12-01 — Activación de citas en el fixture Qt de historial portable.**
     **Ruling:** en la prueba Qt offscreen de historial portable, desplazar
     el botón de cita habilitado hasta que sea visible, comprobar su foco
     y que su centro queda dentro del viewport, y activarlo con Espacio.
     La prueba verifica el callback con la cita exacta y conserva las
     comprobaciones del historial, el borrador y la respuesta guardada.
     **Cost if wrong:** ajustar la activación del fixture y repetir el
     foco ordenado a ambas escalas y el CI de Windows.

103. **2026-12-01 — Versión y recibo del wheel en el workflow de Windows.**
     **Ruling:** resolver con uv fijado una única versión Windows
     `x.y.z` desde `pyproject.toml` en el checkout del workflow. Usar
     ese valor para el nombre del instalador, el nombre del artefacto
     y la versión esperada por el smoke. Ejecutar los dos smokes del
     wheel no editable y guardar su JUnit en un recibo separado de
     los controles del bundle y del instalador.
     **Cost if wrong:** revisar la propagación de versión y reconstruir
     los artefactos exactos.

104. **2026-12-01 — Alcance restrictivo persistente del borrado integral.**
     **Ruling:** el recibo R42 admite el campo aditivo
     `cleanup_scope: whole_library` para el borrado integral confirmado
     de R93. Mantener esa restricción al reintentar, reconciliar y
     reconstruir el catálogo. El recibo conserva la supresión. Las
     operaciones sobre archivos requieren prueba de pertenencia y se
     limitan al inventario administrado verificado de cada raíz.
     Preservar originales importados, material ajeno, ubicaciones
     externas y temporales de exportación fuera del alcance de R93.
     El borrado seleccionado mantiene su recibo y su alcance.
     **Cost if wrong:** corregir el recibo y los límites de recuperación,
     y repetir los canarios de borrado, reintento y preservación.

105. **2026-12-01 — Autorización de perfil aislado para el upgrade.**
     **Ruling:** preparar la autorización explícita de la cuenta
     desechable en `upgrade-inputs.json` en su directorio aislado
     de evidencia. Verificar el SID, perfil y Known Folders efectivos,
     el hash exacto del instalador 1.0.0 y las rutas admitidas. Revalidar
     antes de los relanzamientos. Se conserva el proceso de aceptación
     de usuario estándar sin aprovisionamiento adicional en HKLM.
     **Cost if wrong:** repetir el preflight y la prueba exacta de upgrade.

106. **2026-12-01 — Margen de tiempo para Windows CI de C.**
     **Ruling:** fijar el máximo del job de Windows CI en 30 minutos
     con `b2ac5b7`. La suite del relevo #39 tomó 1126,62 s y el job
     completo 19 min 26 s. Los focos agregados de C exceden el margen
     restante de 34 s. Se conservan comando, matriz, casos, umbrales
     funcionales y condiciones de merge.
     **Cost if wrong:** revisar el tiempo del job y repetir los gates del
     head exacto.

107. **2026-12-01 — Reapertura de recibos completos y registros locales de exportación.**
     **Ruling:** al reabrir un recibo ordinario de borrado ya completo,
     conservar el resultado del barrido de backups hecho al completarlo.
     El replay evita un nuevo barrido por nombre. En R93, bajo exclusión
     de raíz y con custodia local verificada, retirar el registro válido
     de `.exports` vinculado a una reunión cuyo borrado integral ya se
     completó. Preservar el temporal externo y su ubicación. Si hay
     contención, dejar la limpieza pendiente para reintentar.
     **Cost if wrong:** corregir los límites de replay y custodia y
     repetir los canarios de reapertura, traslado y reintento.

108. **2026-12-01 — Entorno del helper de audio y credenciales R19.**
     **Ruling:** construir un entorno explícito para `OwnedHelper`
     que excluya `OPENAI_API_KEY` y `HERE_PROVIDER_SMOKE_KEY` sin
     distinguir mayúsculas de minúsculas. Conservar el entorno del
     proceso padre y el funcionamiento de captura, dispositivos y señal.
     **Cost if wrong:** corregir la construcción del entorno y repetir
     los focos de los tres modos y los smokes exactos de R19.

**GUI-1 · 2026-12-19 · Rediseño de escritorio**

**Ruling:** el usuario pidió rehacer la interfaz de selección, la marca
y los estados de carga y grabación. Esto reemplaza la restricción visual
de R8. Se conservan la semántica de cancelación y el alcance de M5 C.
**Cost if wrong:** revisar la presentación y repetir las pruebas de
selección, accesibilidad y estados del indicador.

**GUI-2 · 2026-12-19 · Halo**

**Ruling:** el usuario eligió el prototipo Halo para el indicador de
GUI-1 y pidió reacción al audio, color, transparencia e «Iniciar» en lugar
de «Nueva grabación». Se limita la transparencia al 85 % para mantener
visible el indicador. Con el 12 % inicial se omite el campo nuevo para
que los lectores anteriores puedan abrir los ajustes.
**Cost if wrong:** revisar la legibilidad y la compatibilidad de los
ajustes al volver a una versión anterior.

**GUI-3 · 2026-12-19 · Biblioteca**

**Ruling:** el usuario pidió mover las sesiones recuperables a Biblioteca
y reorganizar la lista, las acciones y la lectura sin cambiar el estilo.
Captura conserva el reintento inmediato de la sesión actual. Copiar usa
la revisión visible. Markdown, Extraer y Preguntar requieren la versión actual.
**Cost if wrong:** ajustar la navegación y repetir las pruebas de selección,
recuperación e historial.

**Preview de Here · 2026-12-19**

**Ruling** · Por pedido del usuario, implementar las funciones en frentes
separados con chats de producto, reunirlas en `codex/here-preview` para
instalar y probar en Windows y dejar los PR #45, #46 y #47 abiertos contra
`main`, sin mergear. Esta instrucción reemplaza el merge autónomo del
ruling 16 para estos PR.

**Cost if wrong** · Si cambia un frente, habrá que reconciliar la integración
y volver a probar el instalador y la migración del catálogo.

109. **2026-12-19 — Integración en main sin publicar 1.0.0.**
     **Ruling** · El usuario pidió integrar todos los PR abiertos, incluido
     el #40. Esta autorización reemplaza la pausa de merge de la Preview.
     Mantener 0.5.0 para pruebas, sin etiqueta ni publicación. La evidencia
     del candidato anterior queda ligada a su revisión. La publicación
     requiere otro candidato y la aceptación en Windows limpio.
     **Cost if wrong** · Repetir revisión, pruebas y empaquetado del
     candidato si cambian los archivos de producto.

110. **2026-12-19 — Eliminar desde Biblioteca.**
     **Ruling** · Limitar **Eliminar** a la reunión abierta, con **Cancelar**
     como opción predeterminada. Aplicar el borrado seleccionado de
     R88/R91/R95 a los originales administrados verificados. Conservar
     los externos y ofrecer reintento en Ajustes si la limpieza queda
     pendiente. El borrado integral de R93 conserva su propia confirmación.
     **Cost if wrong** · Revisar selección, confirmación y reintento y
     repetir los controles de preservación y borrado.

111. **2026-12-19 — Pruebas rápidas de Halo en Here Dev.**
     **Ruling** · A pedido del usuario, probar los cambios desde el
     código con acceso directo, perfil y biblioteca de desarrollo.
     Permitir leer la credencial local sin copiarla. Los permisos se
     eligen en Dev. Mostrar solo eventos técnicos de Halo con campos
     permitidos. Esperar el feedback y la indicación de completar la
     versión antes de integrar o reemplazar la instalación.
     **Cost if wrong** · Revisar aislamiento, visibilidad del diagnóstico
     y activación antes de continuar las pruebas con audio real.

112. **2026-12-19 — Asistencia con un clic en Captura.**
     **Ruling** · El usuario pidió activar y desactivar la asistencia
     directamente y separar los ajustes. Conservar la selección por
     proyecto y los permisos existentes. Mostrar una tilde violeta y un
     engranaje por grupo. Si el modo elegido carece de texto en vivo,
     explicar cómo obtenerlo y conservar el modo.
     **Cost if wrong** · Ajustar los controles y volver a verificar la
     selección por proyecto y los cambios durante una grabación.

113. **2026-12-19 — Arranque de Tiempo real con dos fuentes.**
     **Ruling** · Durante la conexión y hasta que baje la acumulación
     inicial, admitir hasta 4096 bloques respetando el tope de 16 MiB.
     Volver al límite de 256 al alcanzar 128 bloques o menos. Registrar
     la pérdida de audio en vivo por separado de la cancelación voluntaria.
     Conservar el procesamiento alternativo existente y los permisos.
     **Cost if wrong** · Volver a medir el atraso al conectar y ajustar
     los límites sin bloquear la captura ni perder audio del archivo.

114. **2026-12-19 — Cápsula a la derecha de Halo en Here Dev.**
     **Ruling** · El usuario eligió Cápsula y pidió mantener activo el
     indicador. Reservar espacio a su derecha, mostrar los pulgares para
     valorar y permitir abrir la fuente cuando haya una cita. Si cambia
     la respuesta durante un clic, exigir otro clic para actuar sobre ella.
     **Cost if wrong** · Revisar la posición, la duración y la interacción
     con mensajes consecutivos antes de integrar.

115. **2026-12-19 — Valoración a pedido en Cápsula.**
     **Ruling** · El usuario pidió mostrar los pulgares solo al hacer
     clic en el mensaje. Otro clic en el texto con los pulgares visibles
     cierra la respuesta. Votar oculta los pulgares y permite seguir leyendo.
     **Cost if wrong** · Revisar los gestos de valoración y cierre sin
     desplazar el texto ni la fuente.

116. **2026-12-19 — Enlaces y listas dentro de Cápsula.**
     **Ruling** · El usuario eligió abrir las fuentes desde palabras
     subrayadas. Si falta una etiqueta útil, mostrar **Saber más**.
     Mantener una única URL HTTPS validada contra las fuentes de la
     búsqueda. Conservar los renglones y la numeración de las listas.
     **Cost if wrong** · Revisar las zonas de clic al ajustar el texto
     y la separación entre elementos de una lista.

117. **2026-12-20 — Posición de Halo y lectura por proyecto.**
     **Ruling** · Reemplazar la reserva de espacio a la derecha de R114.
     Mantener Halo en su lugar y abrir Cápsula hacia el centro de la
     pantalla, con los pulgares en el extremo exterior. Permitir de 1 a
     60 tarjetas en los últimos 60 minutos por proyecto, una duración base
     de 3 a 30 segundos y tiempo extra opcional para mensajes largos.
     **Cost if wrong** · Revisar el anclaje, la compatibilidad de los
     límites guardados y el tiempo al cambiar de pantalla.

118. **2026-12-20 — Halo, memoria del proyecto y títulos en Here Dev.**
     **Ruling** · Dar más presencia al borde y a las ondas de Halo.
     Consultar acuerdos y comparar precios localmente. Priorizar los
     temas del inicio al sugerir títulos. Admitir varias partes de texto
     en un mensaje web con una única URL citada y validada. Registrar
     los motivos de rechazo sin incluir el contenido.
     **Cost if wrong** · Revisar el movimiento, los criterios de selección
     local y la ubicación de las citas al unir las partes.

119. **2026-12-20 — Fuentes de Clima en Here Dev.**
     **Ruling** · Pedir una sola búsqueda de una página pública de
     pronóstico por hora y una cita HTTPS. Mantener la verificación de
     la fuente y distinguir los rechazos sin guardar el contenido.
     El usuario autorizó tres consultas de prueba con una ciudad sintética.
     Las tres se realizaron. No hay autorización para repetirlas.
     **Cost if wrong** · Revisar la consigna y los motivos de rechazo
     con respuestas simuladas.

120. **2026-12-20 — Dudas indirectas y respuestas breves en Here Dev.**
     **Ruling** · Con permiso web y la categoría activa, consultar sin
     urgencia conceptos públicos conocidos y distancias entre ciudades
     uruguayas reconocidas. Admitir correcciones de las ciudades. Si la
     frase queda incompleta, esperar hasta cinco segundos por el siguiente
     fragmento. Evitar consultas repetidas y silenciar los fallos
     pasivos de esas categorías. Quitar ofrecimientos finales sin perder
     condiciones, listas ni citas.
     **Cost if wrong** · Acotar los indicios y el recorte con casos simulados.

121. **2026-12-20 — Cierre de mensajes y asistencia desde el aro.**
     **Ruling** · Cerrar la respuesta con **×**. Tras **Destacar momento**,
     ofrecer **Detener asistencia** o **Activar asistencia**
     y **Ajustes de asistencia**. Compartir la preferencia del proyecto
     con Captura sin alterar la grabación, la pausa ni los permisos.
     **Activar asistencia** también permite salir de **Silenciar**.
     **Cost if wrong** · Revisar la sincronización con Captura y la pausa.

122. **2026-12-20 — Tiempo de lectura en Here Dev.**
     **Ruling** · Reemplazar solo los ajustes de duración de R117 por
     **Corto**, **Medio** y **Largo** por proyecto. Ajustar el tiempo
     automáticamente según la extensión del mensaje.
     **Cost if wrong** · Revisar la migración y la lectura de listas.

123. **2026-12-20 — Respuestas breves de Halo.**
     **Ruling** · Resumir el clima en una línea de hasta 140 caracteres
     y 30 palabras. Descartar las filas del pronóstico diario y evitar
     devolver la propia pregunta cuando falta una respuesta.
     **Cost if wrong** · Revisar los resúmenes que mencionan un día
     y las listas que sí responden a la consulta.

124. **2026-12-20 — Pendientes de la reunión.**
     **Ruling** · Consultar las tareas abiertas en memoria local. Si
     faltan datos, con Asistencia, IA, tareas y permiso específico
     de contexto, enviar hasta ocho frases relevantes de esta reunión
     al consultar pendientes, sin web. El permiso empieza desactivado.
     Descartar respuestas desactualizadas y distinguir un fallo de
     una lista vacía.
     **Cost if wrong** · Revisar el alcance del permiso y el descarte
     de tareas resueltas y datos de reuniones anteriores.

125. **2026-12-20 — Evaluación de Halo con datos sintéticos.**
     **Ruling** · Bajo R19, limitar esta prueba a cuatro consultas
     autorizadas, dos respuestas y dos evaluaciones. Calibrar al juez
     con ejemplos conocidos y comprobar localmente nombres, días y
     números. Registrar por separado el resultado real y la repetición.
     **Cost if wrong** · Un falso positivo puede ocultar una asignación
     inventada. Repetir la corrida real requiere otra autorización.

126. **2026-12-20 — Fuentes web de Halo en Here Dev.**
     **Ruling** · Conservar el enlace de una cita directa válida.
     Si falta la cita, permitir **Fuentes** solo para consultas de
     clima y gastronomía de bajo riesgo. Ofrecer hasta ocho páginas
     HTTPS consultadas para elegir. Rechazar respuestas web sin fuentes
     válidas o con citas inválidas.
     **Cost if wrong** · El filtro de riesgo es heurístico. Una página
     consultada puede no respaldar el dato mostrado.

127. **2026-12-20 — Guardar y cerrar en Ajustes.**
     **Ruling** · Mantener **Guardar y cerrar** y **Cancelar** juntos
     al pie. Cerrar al guardar con éxito o si no hay cambios. Cancelar
     descarta las preferencias en edición. Las operaciones confirmadas
     por separado mantienen su efecto.
     **Cost if wrong** · Revisar el reintento y la preferencia de bandeja.

128. **2026-12-20 — Acciones sobre la selección en Biblioteca.**
     **Ruling** · Ampliar R110 al menú contextual de la lista. Confirmar
     una vez la selección, con **Cancelar** predeterminado, y aplicar
     la protección del borrado existente por ID. Conservar los externos.
     Ofrecer ZIP con audio opcional o Markdown en orden visible, juntos
     o numerados. Preparar todos los documentos antes de publicar, sin
     sobrescribir archivos. Si falta texto, cancelar la exportación
     Markdown. Si se interrumpe la publicación, informar cuántos quedaron.
     **Cost if wrong** · Revisar los IDs confirmados, las colisiones
     de destino y los resultados parciales.

129. **2026-12-20 — Pendientes, lluvia y respuestas breves de Halo.**
     **Ruling** · En Here Dev, reconocer preguntas sobre pendientes
     aunque tengan repeticiones. Mantener los permisos de contexto y
     los límites por hora. Para lluvia, consultar la ciudad configurada
     y el período pedido. La nubosidad sola no confirma lluvia. Acortar
     los datos puntuales tras validar las fuentes y conservar las listas.
     **Cost if wrong** · Una frase ambigua puede activar un aviso o
     llevar a mostrar el pronóstico de otro período.

130. **2026-12-20 — Pendientes del proyecto en Here Dev.**
     **Ruling** · Al preguntar en singular o plural, reunir las tareas
     de la grabación, las reuniones compartibles del proyecto activo
     y el archivo de contexto vinculado. Identificar las fuentes previas
     y mantenerlas locales. Los avisos automáticos muestran la lista actual.
     **Cost if wrong** · Una coincidencia ambigua puede ocultar una tarea.

131. **2026-12-20 — Memoria en vivo y revisión al guardar.**
     **Ruling** · En Here Dev, aplicar primero reglas locales. Solo con
     permiso adicional por proyecto, consultar a la IA por frases
     relevantes ya confirmadas que las reglas no interpretaron. Cada
     consulta consume el cupo horario. Al guardar, revisar localmente
     la transcripción activa completa y conservar referencias al texto
     sin modificar la fuente.
     **Cost if wrong** · La IA puede interpretar mal una frase y generar
     un cargo. La opción viene desactivada.

132. **2026-12-20 — Clasificación de preguntas en Here Dev.**
     **Ruling** · Con **Preguntas** y **OpenAI para preguntas y sugerencias**
     activos, clasificar solo la pregunta final apta de hasta 220 caracteres.
     Recuperar la memoria en el equipo. La web exige permiso, categoría
     activa, fuentes y una segunda consulta del cupo para la misma tarjeta.
     **Cost if wrong** · Una clasificación errónea puede consumir dos
     consultas y dejar la pregunta sin respuesta.

## Ledger histórico (append-only)

Todo lo que sigue es historia de la entrega de M1: objetivos de cada momento, rulings
de entonces, checkpoints de evidencia, reviews y merges. No se edita; se agrega al
final. El estado vigente está en `STATUS.md` y en los rulings de arriba.

## Current authorized objective

> Superseded on 2026-11-04 by the rulings above. Kept as history.

On 2026-10-03 the user narrowed execution to **finish M1, then stop**. M2-M5 remain
future plans; their implementation is outside this run. The user also requested
Windows-only development and validation. Automatic CI and release gates use Windows;
the previous Ubuntu workflow is retained separately for explicit manual dispatch and
will not be run here. Earlier Ubuntu results below remain historical observations.
Prioritize the remaining desktop fixes, Windows distribution and necessary M1
acceptance; no later-milestone work or optional validation expands this scope.

The user subsequently instructed that Copilot review `5402608228` is the last.
No further Copilot review requests will be made, including for distribution.
Remaining delivery uses independent peer review and actual Windows source/package
CI, with replies to all already-received findings. This explicitly supersedes the
original recurring Copilot-request gate below.

The user's latest explicit instruction on 2026-10-03 omits both the two-hour
capture/pause/recovery/resource run and long generated-audio transcription with
timestamps/diarization. These cases are excluded from this delivery, not passed.
Complete the remaining Windows distribution, actual runtime/installation checks,
notices/checksums, reviewed PRs and evidence audit; then close M1 under this revised
scope and stop. Existing short hardware/fault/provider observations retain their
actual provenance. M2-M5 remain outside this run.

## Product authority and architecture

`docs/MASTER_PLAN.md` defines the five milestones. `docs/MILESTONE_1_PLAN.md` and
`docs/LIVE_LOGO_PLAN.md` govern capture and the overlay. Retain one application owner,
PySide6 Widgets, a shared application controller, Windows 11 support, explicit
cancellation semantics and local user-owned audio. Derived knowledge must always link
to its supporting meeting and original segment; missing timestamps or speakers stay
missing. No cloud synchronization, accounts, unsolicited transmission or automatic
audio deletion is introduced.

Ruling: allow a short-lived isolated hardware helper where the backend cannot safely
bound opening, reading or cancellation. The desktop spec permits that isolation;
the GUI, overlay and shared controller remain one application, with no persistent
service. A timeout cannot release audio resources until the helper actually closes.
This is a deliberate refinement of the original single-Python-process design, needed
to recover from a stalled driver without destroying a resource-owning thread. Cost
if wrong: bounded IPC complexity and runtime overhead, to verify in desktop/bundle tests.

For structured memory use transactional SQLite with foreign keys and versioned
migrations, retaining portable recoverable session artifacts. Browsing and local search
must work without an API key. Remote intelligence must be an explicit user command,
with source validation and a labeled offline extractive path. The detailed specifications
and individual execution plans are added here before their implementation.

## Delivery sequence

1. M1 capture reliability: preserve partial capture on failures, bounded live queues,
   structured timestamps/speakers at the artifact boundary; then default devices,
   diagnostics, restart recovery, stop-save-exit, per-user paths; then Windows installer
   and an honest acceptance matrix. Split into independently reviewable PRs.
2. M2 structured memory: durable identities, transcript revisions, segments,
   participants, atomic catalog updates and recovery reconciliation; lifecycle and
   deletion integrity; migration of existing artifact sessions.
3. M3 navigation: GUI and CLI meeting list/detail/filter/search, contextual results
   and original-audio playback at recorded timestamps. Missing timing never implies
   a fabricated seek position.
4. M4 intelligence: retrieve across selected meetings, answer and extract decisions,
   tasks and blockers with validated evidence references, explicit uncertainty and
   preserved generation provenance.
5. M5 daily product: configuration, data control, export/import, reliable startup and
   logs, installer/uninstaller, explicit update checks and practical interoperability.

Planned PR groups preserve task commits and independent task reviews: M1 capture,
desktop recovery and distribution/acceptance; M2 immutable catalog (tasks 1–3),
lifecycle/erasure (4–5) and shared persistence (6–7); M3 search/actions (1–2) and
library/CLI/evidence (3–6); M4 grounded core (1–5) and product flows/evidence (6–8);
M5 settings/runtime (1–2), portability/privacy (3–5) and updates/product acceptance
(6–8). These are delivery boundaries, not completed milestones or published releases.

The first group, M1 capture reliability, merged as [PR #12](https://github.com/srodriguez-lefebre/here/pull/12)
on 2026-10-03 07:52:15 UTC, merge `ca07aed8f6d5abf43c85e03ca0107d60096c3e03`.
The desktop/recovery group merged as [PR #13](https://github.com/srodriguez-lefebre/here/pull/13)
at 2026-10-03T20:41:23Z, merge `7ed78afc551c09729ebd886c27089b9c989bbafe`. Its final source is
`843279c` and reviewed PR head is `cb4fa9d`:
746 Windows tests with
0 skips, plus wheel/source builds passed.
Ubuntu remains a separate manual-only workflow and was not run for this delivery.
Copilot review `5402608228` and all earlier inline/body findings
were evaluated and answered; independent review accepted the corrected source.
Configured administrator merge permission was used with an exact-head guard.
Historical task/checkpoint observations below retain their original source heads.

The next branch is `codex/m1-windows-distribution`. Ruling: split distribution into
the remaining M1 delivery PR: actual frozen runtime, installer, notices,
clean installation proof and the revised-scope closure audit. The user explicitly
omitted the two-hour capture/resource run and long generated-audio transcription;
neither is executed or claimed as passing. Desktop delivery alone does not close M1.
After the remaining reviewed delivery merges and evidence is recorded, close M1
under this revised scope and stop. M2-M5 remain future work outside this run.

Distribution local delivery at clean incorporated-source build `1740b2d` now passed:
locked noneditable 0.2.0 wheel, windowed GUI/console CLI, bounded no-key/off-repo Qt
and helper smoke, complete native/notice inventory, and actual stable per-user
installer Start launch, active replacement refusal, reinstall/uninstall and preserved
synthetic data. See [`M1_DISTRIBUTION_EVIDENCE.json`](M1_DISTRIBUTION_EVIDENCE.json)
for hashes and exact runtime/source limits. Distribution peer review, actual clean
Windows source/package CI and guarded merge remain; local proof does not close those
gates or certify repeated installed hardware/fault tests. After those gates pass,
record the actual merge, close M1 under the revised scope and stop.

Desktop Task 1 is independently approved at `d366711`: per-user configuration,
optional credentials, writer-owned WAV/journal checkpoints, stable capture UUID and
local recovery, shared CLI pending publication and interruptible catch-up. One
important independent finding was fixed before approval: file transcription now
publishes recoverable pending metadata before provider work. The final source-head
suite passed 524 tests with six existing Windows symlink-privilege skips (34.02 s);
new real junction/hardlink and subprocess-kill cases ran. No desktop Copilot review,
hardware-long, installer or whole-M1 completion is claimed here.

Desktop Task 2 is independently approved at `76d317a`: immutable actual opened devices,
asynchronous diagnostics/recovery, atomic preparation stop, completion-gated stop/save
exit and bounded hardware helpers. Actual Windows Job Object parent-death and stalled
backend/IPC-pressure regressions ran. Final source-head suite: 558 passed, six existing
symlink-privilege skips in 53.72 s; changed-file lint/format and diff checks passed.
The current synchronous provider transport remains cooperative and can wait through
its SDK timeout/retries; Qt retains ownership without blocking its event loop.

A bounded native Qt Windows check at that same source head passed without provider
calls: no-key startup, local interrupted discovery, key preflight preserving the journal,
actual default-device names, three-second microphone no-signal and authored-tone
loopback signal diagnostics, ordinary active close/hide and repeated Salir from pause.
An intentional local transcription failure left discoverable audio; exit followed
durable persistence and actual cleanup (0.372 s for this local fixture only).
Qt heartbeat maximum observed gap was 49.6 ms across 688 samples. Probe-owned raw
audio was removed after worker/reservation cleanup. Real frozen helper launch,
installation, long recording and real-provider long acceptance remain open.
Safe observations: [`M1_DESKTOP_EVIDENCE.json`](M1_DESKTOP_EVIDENCE.json).

Whole-branch review found two recovery integration defects: a missing normalized WAV
hid valid raw-backed sessions, and a missing-key retry removed the selector choices.
Commit `490b77c` fixes both and strengthens the preparation-stop test. Five failing
regressions became eleven passing; the final committed-head suite passed 569 tests
with six existing symlink-privilege skips (56.92 s). Scoped independent review accepts
the whole-branch source gate. A separate native Qt authored-WAV probe at `490b77c`
confirmed fresh raw-backed recovery, retained choices after missing-key error and one
explicit same-window retry after editing the effective env file, reconstructing 240
frames with UUID, human ID, selected filename and raw bytes preserved. No hardware
or provider was used for this correction probe. External Copilot and head CI gates
still precede merge; installer and full-M1 acceptance remain separate.

The legacy private CLI helper deferred in PR #12 review `5399598693` is consolidated
with SessionProcessor in desktop Task 1; its actual tiny-WAV normalization-failure,
preserved-local-source and later-retry regression passes. The original deferral below
records the historical first-PR disposition, rather than an outstanding source defect.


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

## Review and merge gates

- Each implementation task follows meaningful red/green tests and self-review.
- A fresh independent reviewer checks task requirements and code quality.
- Each PR has multiple cohesive commits where appropriate and is validated on its head.
- Push and create the PR, attach it to this chat, request `@copilot` with GitHub CLI.
- Wait for Copilot review of the current head; reply to every inline observation with
  its disposition, evidence and fix commit or reasoned rejection. Fix real defects.
- Re-request review after substantive fixes; merge only after successful checks and
  no unresolved material findings. Never treat review silence as approval.
- Use merge commits to preserve the requested commit groups. Update this ledger with
  PR, head, review and validation evidence before proceeding.
- Main ruleset `14750729` requires an approving/code-owner review and explicitly
  permits repository administrators to merge. The delegated owner account has ADMIN
  permission. Use that configured exception, without changing rules, only after the
  gates above pass and with `--match-head-commit`. Copilot's COMMENTED reviews and
  independent agent reviews are recorded as such; neither is a human APPROVED review.

## Acceptance and evidence

Baseline: main `2bdb6ef`, 163 passing tests on the original workspace. Work occurs in
`C:/Users/savar/.codex/worktrees/five-milestones/here`, not the user's main checkout.
The local Windows default devices enumerate at 44.1 kHz microphone and 48 kHz loopback.
Enumeration does not certify captured signal, long meetings or a clean installation.

Define a long meeting as at least two hours. Automated virtual-duration tests measure
bounded resource behavior and completeness, but do not replace a two-hour hardware
run. Keep manual/hardware/provider/clean-install evidence explicit and leave acceptance
open wherever it has not actually been observed.

## Progress

- 2026-10-03: user delegation recorded; isolated managed worktree created.
- GitHub admin/push access and Copilot reviewer availability confirmed.
- Read-only capture audit and product architecture delegated to independent agents.
- Ruling: use the explicit autonomous delegation instead of repeated design approvals;
  preserve written specs and plans for review. Cost if wrong: reversible implementation
  rework, visible in committed decisions and PRs.
- Ruling: retain historical local docs ignored; version only the authoritative plans
  and new `docs/development/` evidence. Cost if wrong: older documents need explicit
  inclusion later; no private local scratch is accidentally published.
- Ruling: preserve supplied audio and facts; do not certify unobserved hardware tests.
  Cost if wrong: release acceptance takes longer, while code can continue advancing.
- M1 capture implementation: commits `c20ac3b` and `081ef94`; synthetic full suite
  reached 194 passing tests. Real synthetic TTS/provider smoke preserved four timed,
  scoped utterances. Wheel built and installed non-editably into isolated Python 3.13;
  GUI imports, Qt offscreen initialization and actual CLI help passed off-repository.
- Independent capture review reproduced two P1 defects: catch-up silence was omitted
  from the live timeline, and destructive cancellation during failure cleanup could
  still persist discarded audio. Both accepted for correction before PR creation.
- Ruling: serialize capture cancellation against the recovery-persistence cutover.
  Accepted capture cancellation deletes its partial sources; cancellation after the
  atomic processing cutover preserves audio and reports recoverable cancellation.
  Cost if wrong: recovery-state implementation rework; discarded private material
  must never survive an accepted destructive cancellation.
- Independent desktop-plan review adopted seven amendments covering actual WAV header
  checkpoints, atomic publication, preparation exit, diagnostic ownership, path
  validation, ready-time device provenance and credential precedence.
- Release decision: planned M1 Windows delivery is `v0.2.0`; the complete five-milestone
  product targets `v0.3.0`. These are targets until built, reviewed and published.
  Existing official release is tag `MVP`, display name `v0.1.0`, published 2026-04-11,
  without runtime assets. Treat that non-version tag as a legacy release, not a
  trusted comparable installer update. Reuse the actual M1 artifact for M5 upgrade tests.
- Review corrections in `7602c18`: every catch-up silence block follows disk order into
  live capture; shared atomic cutover prevents accepted destructive cancellation from
  persisting audio, and late processing cancellation retains matching metadata.
  Six regression cases and affected suites passed (55); full committed-head suite:
  200 passed in 16.86 seconds. Independent re-review precedes PR creation.
- First M1 subset PR: https://github.com/srodriguez-lefebre/here/pull/12. Independent
  task and whole-branch reviews accepted the implementation. GitHub recorded the
  requested Copilot review; review `5399146085` inspected head `c3dc790` and identified
  two accepted defects (comments `4171819200`, `4171819228`). Commit `4860095` fixes
  successful-result cleanup after late cancellation and valid nested timestamp alias
  fallback. Ten cases reproduced nine failures before correction; 57 focused tests
  and the full suite of 211 passed. Both observations were replied to and resolved.
- Initial CI exposed an existing UTC string-comparison assumption and a missing EGL
  runtime on Ubuntu. Commit `545174e` adds deterministic UTC/non-UTC checks using aware
  datetime equality and installs libegl1. Windows and Ubuntu jobs both passed on that
  head (run `37099618688`). Later review-fix CI runs `37102433292` (`6f1f88d`) and
  `37103530702` (`240858e`) also passed. The latter ran 266 tests on each platform,
  including the symlink case omitted locally, and built wheel/source distributions.
- Further Copilot observations were accepted and replied to: oversized timestamp
  integers (`5399210060`) fixed in `6ac6a0f`; stale segment evidence (`5399274184`)
  fixed in `e48f9ee`; cleanup ordering tightened in `6f1f88d` and explained in the
  reply to review `5399321887`. Pair-publication failure (`5399348275`, inline
  `4171988549`) fixed in `240858e`, independently accepted, replied to and resolved.
- Review `5399404470` of `240858e`, received 2026-10-03 06:39:41 UTC, identified
  unsafe recovery output entries (inline `4172034351`) and reversed timing pairs.
  Commit `a9cb09a` rejects pre-existing redirects, hardlinks and nonregular managed
  entries before retry reads/provider calls and stages text, normalized WAV and source
  copies before replacement. Commit `7ed996a` keeps segment text/speaker but sets both
  contradictory time bounds to null before offsets, including directly typed segments.
  The stale-ledger observation is addressed by this event register.
- Corrective-code checkpoint `7ed996a`: full offscreen suite **385 passed, 6 skipped
  in 10.62 s**. All skips need local Windows symlink privileges; real hardlink and
  junction cases passed. Focused security suite: 129 passed/6 skipped; focused timing
  suite: 168 passed/1 skipped. Ruff, format and diff checks passed. This local result
  does not substitute for hosted CI of the final PR head.
- Final capture corrections: `ac46ff8` validates every referenced WAV geometry before
  retry normalization/provider work and derives provenance duration from the header;
  `3162a74` coerces direct typed bounds before order checks, preserving valid companion
  values and source text. Review `5399510672` findings were replied to and resolved;
  independent scoped review accepted requirements and quality. Final code suite:
  463 passed/6 local symlink-privilege skips in 12.98 s. Hosted CI `37107198007`
  at exact `3162a74` passed 469 Windows tests without skips and 467 Ubuntu tests with
  two Windows-only junction skips; both distributions built on both systems.
- Copilot review `5399598693` inspected exact `3162a74` and confirmed those two fixes.
  Its body also identifies a retained private CLI helper's normalization-failure
  record without local raw references. The complete source call graph shows only test
  callers of `_save_transcription`; current recording commands use the shared
  controller/SessionProcessor, whose failure persistence already owns local sources.
  Ruling: consolidate this pre-existing helper in desktop Task 1, with a real tiny-WAV
  failure-to-local-retry regression, alongside early CLI managed-session preflight;
  it does not block the delivered production capture subset. Cost if wrong: external
  callers of this private helper need their original temporary audio until that PR.
  The observation is accepted and publicly answered in comment `5966927016`, not
  declared fixed or silently discarded. M1 stays open until consolidation is verified.
- All six inline threads were replied to/resolved and every review-body observation
  dispositioned before merge. PR #12 merged using the configured administrator
  permission and exact-head guard at `3162a74`, preserving its commit history in
  `ca07aed`. This is a COMMENTED Copilot review plus independent agent reviews, not a
  human APPROVED review. Full immutable evidence is in
  [`M1_CAPTURE_EVIDENCE.json`](M1_CAPTURE_EVIDENCE.json); short native observations are
  in [`M1_NATIVE_EVIDENCE.json`](M1_NATIVE_EVIDENCE.json), with original code provenance.

Desktop Task 1 also closes the parked catch-up control and CLI early-read boundaries
and preserves capture UUID as additive `meeting_id` for M2. These amendments are in
the desktop spec/plan. Journals, optional credentials and desktop controls are now
implemented and independently reviewed on this branch, with their own observations;
they were not facts implied by the first capture merge.

This register records immutable observed checkpoints. The live
[PR review/check/merge record](https://github.com/srodriguez-lefebre/here/pull/12)
is the authority for subsequent review dispositions, final-head CI and merge status;
earlier passing runs never waive a later-head gate. Desktop PR #13 is now merged
as `7ed78af`; its final review findings were adjudicated and replied to. The remaining
distribution PR incorporates that merge and has a clean-source Windows build,
actual local installer lifecycle proof and a final suite of 743 passed with six
local symlink-privilege skips at `e5520c6`. Independent distribution review,
current-head Windows source/package CI and its guarded merge complete the revised
M1 delivery. The two long acceptance runs are omitted by explicit user instruction;
M2–M5 are future plans outside this run. No further Copilot request is authorized.

## 2026-11-05 — M2 A task 1 local checkpoint

Ruling 20 authorizes the current nine-group M2–M5 execution and supersedes the
historical stop statements above. Task 1 source `9a80060` implements frozen catalog
DTOs, all twelve initial tables, numbered/checksummed transactional migrations,
managed SQLite API backups, operation-owned connections and an explicit transaction
repository. This checkpoint is implemented and automatically verified locally;
the M2 group is not merged or complete.

Evidence runs recorded in `ACCEPTANCE.md`: `M2A-T1-RED-20261105` (27 feature
failures; root confirmation 27 failures in 3.32s), initial focus 26 passed/1 skip
in 2.30s, and initial full suite 768 passed/9 skipped in 174.94s. Independent review
requested one P2 correction: migration/repository reads leaked OperationalError
under a real second-connection EXCLUSIVE lock in supported rollback journaling.
`M2A-T1-LOCK-RED-20261105` reproduced all eight boundaries (8 failed/9 deselected
in 2.51s; full focus 8 failed/26 passed/1 skipped in 18.45s).
`M2A-T1-LOCK-GREEN-20261105` passed 34 tests with one local symlink-privilege skip
in 4.70s after translation through the existing typed Busy boundary. Scoped
independent re-review accepted the correction and reported no remaining actionable
task 1 findings. The reviewer did not rerun the author's suites.

Final named run `M2A-T1-FINAL-20261105`: **778 passed, 7 skipped in 173.68s** on
Windows, CPython 3.13.15 and PySide6/Qt 6.11.2, with offscreen Qt, a synthetic
provider key and temporary roots/DBs. `HERE_WHEEL_PYTHON` selected an isolated
noneditable-wheel environment; both wheel smokes passed. Seven remaining skips
are six existing symlink-privilege cases and the new memory database symlink case.
Changed-file Ruff and format checks passed; isolated mypy passed with missing
imports ignored, while normal mypy retains the known flat-layout import limitation.
Local logs/review reports are under `.superpowers/sdd/M2_CATALOG_PLAN/` in the group
worktree; no private audio, user library, `.env` or real provider was accessed.

Task 2 has a local focused GREEN run (310 passed/1 skip in 24.60s), with its complete
suite still running; task 3 writes RED in a separate worktree. No process-kill file
publication, producer/catalog integration, FTS or lifecycle acceptance is claimed
by task 1. M2 criteria 8/14 have partial local evidence; criterion 15 requires
current-head hosted Windows CI. Hardware/provider/clean-install certification and
M2 closure are not claimed; the two-hour row remains omitted, not passed.

## 2026-11-05 — PR #20 ruling 19 documentation merge

PR [#20](https://github.com/srodriguez-lefebre/here/pull/20) merged at
2026-11-05T20:24:29Z with merge commit
`763a891fa7c0bed54a3158040094b6f083b88f32`, guarded by exact reviewed head
`2f25a0d9738e22d315b79b23a16ea3c8f3c324d3` using the admin merge-commit path.
The initial independent preparation review accepted the documentation; a distinct
reviewer accepted the follow-up M5 release-plan correction.

Copilot inline `4485511464` identified stale credential requests in
`M5_RELEASE_PLAN.md`; correction `2f25a0d` requests only the clean machine and uses
the already authorized `HERE_PROVIDER_SMOKE_KEY` for opt-in synthetic provider
smokes. Reply `4485574698` records the disposition and the thread is resolved.
Current-head Copilot review `5791519593` is **COMMENTED**, with no active issues;
it is not represented as APPROVED. Exact-head Windows CI `42102225168` passed
(2m36s) and Windows package workflow `42102224714` passed (3m34s). Root confirmed
all four review/CI gates before merge. Integrating this documentation merge into
the M2 branch does not constitute a provider run or M2 feature acceptance.

## 2026-11-05 — M2 A task 2 local checkpoint

Task source `037fc036ef43467136bcf7b8e95c6f8395d1aa5e` was integrated as
`1cdaadb`. Independent reviewer `catalog_review` accepted SPEC compliance and code
quality with no findings on that exact task head. The reviewer inspected source
and submitted evidence rather than rerunning the suites. This checkpoint is
implemented and automatically verified locally; group A and M2 remain open.

All five completion paths preserve source segments and `raw_transcript.txt`
independently of optional display cleanup. Text-only responses gain an untimed,
speakerless evidence segment; source order and request/chunk speaker scope remain.
Nullable additive timing provenance retains historical compatibility, valid
one-sided measurements and absent bounds without fabricated time. CLI publication
now delegates to `SessionProcessor.transcribe_audio_path`; input ownership,
pending manifests, failure causes and conservative replaced-audio cleanup remain.
Managed raw entry preflight and metadata-last I/O rollback preserve prior raw
bytes or remove a fresh unpublished raw file after a handled metadata failure.

Named runs in `ACCEPTANCE.md` and `M2_CATALOG_EVIDENCE.json`:

- `M2A-T2-RED-20261105`: 82 failed/153 passed/1 skipped in 21.18s.
- `M2A-T2-RAW-RED-20261105`: 2 failed/112 deselected in 2.12s before the raw
  rollback correction; both regressions pass in the final focus.
- `M2A-T2-FOCUS-20261105`: 310 passed/1 symlink skip in 24.60s, including real
  synthetic-WAV seek across a virtual five-minute wall pause.
- `M2A-T2-FIRST-FULL-20261105`: 8 failed/775 passed/8 skipped in 171.12s. Existing
  fault wrappers rejected additive `raw_text`; narrow forwarding changes preserved
  all original assertions and process-kill phases.
- `M2A-T2-CAPTURE-RECOVERY-20261105`: all 68 passed in 25.64s, including the real
  killed-subprocess and synthetic crash boundaries exposed by that first full run.
- `M2A-T2-FINAL-20261105`: **783 passed, 8 skipped in 160.71s**, Windows CPython
  3.13.15, offscreen Qt and synthetic provider key. Six skips require symlink
  privilege; two noneditable-wheel smokes lack `HERE_WHEEL_PYTHON` in this run.

All 13 touched files pass Ruff and formatting; diff checks pass. Mypy comparison
on seven production files is baseline 60/current 58 diagnostics, no new messages;
existing import/stub/Any/SDK issues remain. No private data, `.env`, hardware or real
provider was accessed. This task's handled-I/O rollback is not a filesystem
transaction against process termination/concurrent writers; catalog immutable
publication and reconciliation still belong to task 3. No current-head hosted CI,
provider/hardware/installer certification or M2 closure is claimed.

Task 3 service/artifact/controller RED remains 31 failed/18 passed in 2.50s,
confirmed by root in 4.25s. CLI RED is being completed after task 2 released its
shared files; no task 3 GREEN is claimed at this checkpoint.

Follow-up task 1 typing evidence: a temporary canonical `here/` package containing
unchanged copies of the four memory source files and the existing output path
validator passed `mypy --follow-imports=silent --no-incremental -p here.memory`
with `MYPYPATH` selecting that temporary root: **Success: no issues found in
4 source files**, without `--ignore-missing-imports`. Log:
`task-1-mypy-layout-checked.log`. Root removed only the verified owned temporary
directory afterward; no dependency or production layout changed. The ordinary
global flat-layout mypy baseline remains unclean.

Task 3 subsequently completed combined CLI/service/artifact/controller RED:
39 failed/18 passed in 7.33s (`task-3-complete-root-red.log`). A distinct agent is
implementing GREEN; no passing result or task 3 completion is claimed yet.

## 2026-11-05 — M2 A task 3 protocol and scoped evidence (pending final)

Candidate source remains in `m2-ingestion` on base `1cdaadb`, uncommitted at this
checkpoint. The protocol follows rulings 23–30: actual capture/processing owner
locks, local ingest/status markers, visible nonfatal warning, explicit source roles,
post-commit `catalog.json` receipts, append-only state snapshots, trusted legacy
retry lineage and registered-stage cleanup. The three maintenance CLI commands
share the local service and JSON exit codes 0/2/3/4. No final task/group completion,
stable final full-suite pass or independent task/group approval is claimed.

The source reserves and registers staging before copies, prepares the DB journal,
renames to immutable revision material, commits entities/evidence/FTS/activation,
then writes a completion receipt/state snapshot and marks the operation complete.
Rebuild uses managed committed receipts only; lost DB/journal plus missing receipt
leaves uncertain material retained with warnings. Imported source remains unchanged;
aware dates normalize to UTC and naive historical dates remain unspecified. Failed
provider retry updates only state and preserves the previous complete revision,
including when a local status marker must be replayed after Busy. Opening the app
never repeats provider work. The library warning remains separate from actual
capture/provider errors and is cleared by new work or clean publication.

Observed RED scopes include original 31 failures/18 passes (2.50s; root 4.25s),
eight CLI failures (5.94s), root combined 39/18 (7.33s), seven missing ownership
features (1.44s), wrong WAL for mapped remote storage (one failure, 2.00s), rebuild/
failed-file gaps (two Green failures, 6.41s), contained synthetic credential read
attempts stopped by traps (two author failures, 2.58s; implementer 3.37s), warning
UI field (three failures, 5.65s), provider-work ownership/state-only replay (four
author failures, 9.78s; implementer 9.26s), legacy retry duplicate UUID (one, 7.58s),
UTC offset storage (two, 2.46s), and unknown-stage file deletion (one, 2.43s).
No trap permitted an actual private credential read. The last preservation
amendment still needs final checks. Receipt privacy and audio/revision association
are concrete independent-review focus; required guarantees are not inferred from
staging or path containment alone.

Scoped GREEN results at distinct source states: 49 service/artifact/controller
cases in 28.07s, 50 CLI/processing in 36.99s, eight ownership/storage in 22.78s,
34 rebuild/service/artifacts/ownership in 53.42s, 27 warning UI/controller in 9.61s,
70 privacy/preflight/recovery in 86.61s, 48 combined memory in 51.99s, 85 processing/
ownership/recovery/CLI/controller in 79.17s, five legacy/processing in 14.10s and
two UTC in 1.83s. They cannot be summed or presented as the stable final suite.
The single old external-file identity expectation was adjusted by the independent
test author to canonical pending UUID preservation; existing-session identity
remained exact, and all three compatibility variants passed in 10.99s.

The first full diagnostic had changing source and overlapping focus/mypy work:
34 failed/822 passed/9 skipped in 363.35s. It exposed 14 early catalog-init/preflight
failures, later corrected without weakening assertions, the obsolete new-ID
expectation above, and capture opening/journal faults. Later isolated diagnostics
gave 21 failed/12 passed in 75.37s; stable quiet Green gave 17 failed/16 passed in
87.56s. A fully source-isolated prior baseline also failed 15/33 cases (18 passed,
87.08s), so those failures are not all attributed to task 3. A preliminary one-case
comparison passed at 7.41s/7.68s but its child still used the Green installation;
it is not represented as fully isolated source proof.

Independent diagnostics observed H1 in one normal fake launch: its original 1.5s
lease expired during bootstrap imports before request/device work. H2 reproduced
the Windows sharing mechanism on a disposable journal, with a held reader causing
WinError 5 and the unchanged writer succeeding after close; the original failing
case's exact overlap remains unproven. Ruling 29 authorized only test bootstrap
acknowledgement and checkpoint-based progress observation, keeping product
opening/read/close/watchdog limits, stalls and actual child reaping unchanged.
Author focus passed four cases/29 deselected in 19.71s; full isolated passed all
33 in 126.10s, each run alone. `capture_diagnostics` accepted SPEC/quality of fixture
SHA256 `665181979ffd5b0d354c473de9a6e1f12fbc3209f42561e1af5f99b0dad67ca1`
without rerunning suites. That review does not approve task 3.

Pre-amendment static evidence: Ruff/format on 24 files passed. Raw flat-layout mypy
had 232 errors/43 files; canonical-layout baseline/current had 79/79 diagnostics
over 62/64 modules with no new touched-file messages. Registered-stage preservation
was added afterward and requires fresh checks. Final stable source result/head,
independent task/whole-branch review, hosted Windows CI and received/responded
Copilot remain gates. M2 B needs its contract-adjusted documentation PR before
implementation; version 0.3.0 is only for closing B/M2. Two-hour acceptance stays
omitted, never passed. No hardware/provider/installer certification is claimed.

## 2026-11-05 — Task 3 frozen candidate, suite result and seven open findings

The candidate is now committed **only in `m2-ingestion`**: synthetic capture fixture
`efb73a92ea89bc53318ce1a811eaf61129a76fbf` and task source
`6c422f0b8671d2f736645abb6835d351783cbcc7`. All 27 file hashes match the independent
review manifest `task-3-candidate-files.json`; docs independently compared them
read-only. These commits establish immutable FIX_BASE, not task acceptance or
integration into the root catalog branch.

After the earlier checkpoint, registered cleanup and receipt/pending/state privacy
guards were verified. Stable memory/UI/controller/processing focus: 122 passed in
108.36s. Additional concrete privacy RED: three failures in 5.00s and one unknown
state-name access in 3.08s; traps stopped before reading any synthetic credential.
Shared role validation now precedes hash/read/delete, undeclared WAV inventory does
not confer ownership, and generated state validation precedes state reads.
Immediate post-fix focus passed 46 in 66.62s (earlier related focus 31/34.78s).
Earlier missing-guard observations describe superseded source and are not a finding
against this frozen candidate. Final candidate Ruff/format/diff pass on 27 files;
canonical mypy remains baseline/current 79/79, no new touched-file diagnostics.

The first stable full, `M2A-T3-STABLE-FULL1-20261105`, reported **6 failed,
877 passed, 9 skipped in 486.12s**. All six failures were the existing postcommit
audio-cleanup fault test's read/missing_metadata/invalid_json × completed/failed
parameters: its global metadata-read injection also counted the new independent
catalog consumer. The RED author scoped the injection/count only to the real
cleanup delegate while retaining exact-one, real JSON corruption, outcome, original
cause and all path/audio-byte assertions. Author ten-case focus passed in 16.76s;
Green transferred rerun passed ten in 17.10s. No product code or deadline changed
for this correction. First log/XML remain intact.

The second stable full, `M2A-T3-CANDIDATE-FULL-20261105`, ran alone against frozen
source and reported **883 passed, 9 skipped in 598.56s**. Its XML has 892 cases,
zero failures/errors and nine skips; first full XML has 892 cases/six failures/
zero errors/nine skips. Logs and XML are separately retained under
`.superpowers/task3-full-final.*` and `task3-full-final-2.*` in Green. Pytest wall
summary and internal JUnit durations are distinguished in `ACCEPTANCE.md`.
Seven skips need symlink privilege (including task 1's memory case); two wheel
smokes lack a noneditable environment. This is local automatic verification of
covered behavior, not hosted CI, a wheel pass or hardware/provider certification.

Independent static review by `ingestion_review` requests SPEC and quality changes:

- F1 P1: explicit immutable revision/audio relationship, including reused A→B→A.
- F2 P2: preserve imported legacy None identity in existing-session CLI trans.
- F3 P2: identical explicit retry must complete durable state/revision.
- F4 P2: report committed publication success after housekeeping failure.
- F5 P2: require actual owner before producer/provider or recovery mutation.
- F6 P2: malformed marker envelope/types must not abort valid siblings.
- F7 P2: typed input/conflict/I/O categories must preserve CLI 2/3/4.

All seven remain open. The reviewer ran no tests and the passing suite does not
resolve these static paths. F5 includes second-instance discovery→materialize→
persistence/cleanup reachability before owner exclusion; discovery alone does not
change durable catalog status, and no actual audio loss is observed or claimed.
Round-1 RED/fixes/re-review and a corrected stable suite remain required, followed
by whole-group review and the exact-head GitHub gates. Ruling 31 above authorizes
the pending migration 2/receipt v2/show/rebuild relationship fix without changing
migration 1 or inferring ambiguous old evidence. It is not implemented yet.

Evidence levels remain separate: candidate code exists with a passing suite;
automatic verification is local and scoped to its covered cases; no new real
hardware/provider/clean-install certification. Task 3, group A and M2 are not
accepted or closed. Version remains 0.2.0; 0.3.0 belongs to B/M2 closure. Preparation
of B's adjusted SPEC/PLAN stays a separate documentation PR gate, not authorization
to implement B or bypass the seven findings.

## 2026-11-05 — Task 3 round-1 integration, NB1 and five integrated failures

Root integrated the fixture/candidate/fixes as `1277e19`, `3370483`, `3a83482`
and `1f1bc88513840b84c388a61d9c077907cf2fba2e`. This matches Green's reviewed
`c28472b5bd651f4d7f7fe2f40449f5a23e325f67` after fixes `16263c4` + `c28472b`:
src tree `780529d42936c979740443c51f1022fd2bb99a5e` and tests tree
`d226358ec038837dba6e40790c77eac74e74b538` are identical. Read-only Git comparison
also finds no source/config/scripts/workflow differences. Integration is not
acceptance or merge of group A. Earlier candidate-only statements above retain
their original checkpoint scope.

Forty new independent RED cases passed together in 69.70s after fixes. Ruff and
format checks on 20 touched files passed; resolved mypy remains baseline/current
79/79 with no new diagnostic messages. Independent scoped static re-review
`task-3-fix-1-review-report.md` marks the original F1–F7 **ADDRESSED**, including
migration 2/explicit revision-audio links/receipt v2, trusted legacy identity,
identical explicit retry, postcommit outcomes, actual ownership, marker validation
and typed CLI errors. Migration 1 remains unchanged.

The re-review still requests changes for **Important NB1/P2**. A real controller
retry invokes publication again after the real SessionProcessor has committed:
its stale parent recreates the origin marker and returns warning/conflict. Actual
postcommit-before-origin-marker-removal replay is also not recognized as the
already committed publication. The fix must preserve one new immutable revision
per fresh explicit retry while making that publication's replay idempotent using
durable proof. Arbitrary stale-parent acceptance, unchanged for a fresh identical
retry, and deleting uncertain intent are not acceptable shortcuts. Round-2 RED in
`tests/test_memory_publication_replay.py` is being prepared/executed by its author;
no result has been delivered at this checkpoint. The review accepts neither task
3 nor the group.

`M2A-INTEGRATED-FULL1-20261105` closed at **5 failed, 920 passed, 7 skipped in
553.39s**. Root log/XML are `.superpowers/m2a-integrated-final-1.txt`/`.xml`:
932 cases, five failures, zero errors, seven symlink-privilege skips; internal XML
time is 552.876s. Both noneditable-wheel smokes passed. Pending diagnosis/fix,
without omitting or relaxing assertions:

- Three capture-recovery snapshots include newly introduced owner-lock files:
  `test_failed_manifest_copies_with_same_uuid_are_both_discoverable` and both
  canonical-interrupted/canonical-failed variants of
  `test_retry_copied_session_preserves_independent_capture`.
- `test_trans_command_completes_failed_session_audio` fails with an sf.info stub
  lacking subtype (command exit 1 instead of 0).
- `test_legacy_audio_only_session_still_retries` is blocked by missing session.json
  during legacy identity resolution.

Fresh CPython 3.13.15 wheel and sdist builds succeeded. The off-repo `-I` probe of
the isolated noneditable wheel verified all 65 installed Python files byte-identical
to source, schema 2 including revision_audio_assets, FTS5, empty foreign_key_check
and integrity_check=ok. `.superpowers/m2a-wheel-catalog-probe.json` records hashes:
wheel `bb7a49a9f5b5c6a6b25f48f39b036badc489bee3870c69b0024af8f0d61dd7bd`,
sdist `8ebd3a3a44d48df68d94dcb8748adf8af52dfde334465bc2bcecfa0d95513358`.
No hardware/provider was used. This is automatic local distribution/catalog proof,
not installer or real-device certification and not a passing integrated suite.

Evidence levels: round-1 code is integrated but task completion remains unaccepted;
automatic checks provide scoped passes plus the explicit five-failure full result;
no new real certification exists. Next: NB1 and all five failures, focused checks,
re-review, stable full and whole-group review, then current-head PR/Copilot/Windows
CI/guarded merge. No M2 A/M2 closure or 0.3.0 bump.

Ruling 35 records the user's revised orchestration order: only after A is merged
and required contract-doc PRs are completed does root create separate project
chats for complete M2 B and M3 A groups. Discovered project:
`local-e307e59e09194b354122137b16ef6d77`, host `local`, Git enabled, original root
`C:/Users/savar/Documents/proyects/here`. Actual chat IDs, branches, worktrees,
executors and merged-A base SHA are all pending; none was created. Four B/M3 A
SPEC/PLAN files have been prepared in `m2-segments` with no PR yet (reports
`lifecycle-plan-preparation-report.md`, `m3-plan-preparation-report.md`). Root owns
contracts, file leases, integration and merges; each future brief states actual
base/ownership/dependencies/limits/DoD before RED/GREEN/review/docs execution.
M5 B may advance after M2 B with claims pending until M4 B; all other dependencies,
privacy/quality/acceptance/merge gates remain intact. Sensitive suites keep exclusive
windows. No previous work is restarted or duplicated.

## 2026-11-06 — Task 3 rounds 2/3 integrated, full 2 green, group review pending

Root `8087e252112fd2e6de1efeff1d0f3f531d4be77d` matches Green
`4a3cb7ced77a73046098e20cb34aeb00af0e6f61` after round-2 `944e358` and round-3
`4a3cb7c`; src tree `948efa342c9569ca751cffb4718d82f3dd872de6`, tests tree
`30c62e6f7e9e0a818e125a6c7762db91335b47f1`. Read-only docs-author Git verification
confirms matching trees and empty source/config/scripts/workflow diff.

Rulings 36/37 are implemented. Marker 2 includes a fresh publication UUID and
source_kind. Operation payload and receipt 3 retain exact token/expected parent/
normalized origin/measured fingerprint/committed revision/source-kind proof;
rebuild restores proven complete operations. Receipt 2 remains accepted without
invented proof; DB schema stays 2. The real processor's private manifest-bound
result is consumed once by the controller, while durable replay independently
covers real postcommit child crashes with existing/rebuilt DB and equal/changed
evidence. Fresh explicit identical retries still produce a new revision. Valid
WAV-only legacy retry reserves canonical UUID/lease before mutation/provider,
with NULL origin revision and zero historical transcript revisions; durable
source_kind preserves NULL capture dates across retry/rebuild. No process,
protocol, device/test deadline, dependency or version change was made.

Independent scoped round-2 review marks NB1 and the named integration regressions
ADDRESSED. Final covering focus: 61 passed in 68.06s; existing controller/processing/
UI: 69 passed in 23.02s. Metadata-only inspection does not create new lock files;
journal mutation upgrades ownership without dropping current leases. The CLI
fixture author supplied real PCM16 instead of invalid bytes/incomplete sf.info;
original outcome assertions remain and production validation was not weakened.
An intermediate replay focus reported 16 passed/1 failed in 315.60s, a 30-second
child timeout before commit proof/replay. Identical unchanged case passed alone
in 5.02s and in final combined focus (call 2.72s). Mechanism remains unproven; no
timeout/assertion change or root-cause claim is made. Logs remain retained.

Round-2 review introduced NB2: missing-metadata capture identity had to be validated
before deriving the journal probe path. Independent author RED: two failures/one
opaque-existing-manifest control pass in 2.45s. Round-3 scoped review
`task-3-fix-3-review-report.md` marks NB2 ADDRESSED, no new Critical/Important
breakage in that diff; covering runs 3 passed/2.40s and 27 passed/20.86s.
Existing manifests retain optional/opaque identity. Ruff/format clean on ten and
two files respectively; resolved comparative mypy baseline/current 79/79 with no
new diagnostic messages, no globally clean claim. Reviewers inspected supplied
logs/source and ran no tests.

`M2A-INTEGRATED-FULL2-8087e25`, started alone at 2026-11-06T00:01:58Z, completed
**940 passed, 7 skipped in 325.09s**, zero failures. Root log/XML:
`.superpowers/m2a-integrated-final-2.txt`/`.xml`. Independent read-only XML confirms
947 cases, zero failures/errors, seven symlink-privilege skips, internal 325.029s;
both fresh noneditable wheel CLI/GUI smokes passed. Earlier full 1f1bc88's five
failures/920 passes/seven skips/553.39s remain historical evidence above; all five
have later focused coverage and addressed scoped review. No assertion was omitted
or relaxed to count this run as passing.

Fresh CPython 3.13.15 wheel/sdist and off-repo `-I` noneditable probe of the exact
8087e25 source verify 65 Python files byte-identical, DB schema 2, FTS5, empty FK
check and integrity_check=ok. Probe
`.superpowers/m2a-wheel-catalog-probe-8087e25.json`, artifacts
`.superpowers/m2a-final-dist-8087e25`; wheel SHA256
`4f37ca61d50df87e588ecdd1c2e9221690fd3aa9472dc33081c4116600147ad8`, sdist SHA256
`b5110b1dd0c78c485e52a738e147f21a5a64e6dfaa5aaf515ae68b8d10de5271`.
Prior probes remain historical with their own hashes. This is local automatic
verification, not real hardware/provider/clean-install certification.

Whole-group review by `catalog_group_review` is still in progress on
763a891..8087e25 with three provisional Important findings: completed metadata can
commit before the first pending marker, leaving a kill without startup replay and
an interrupted row; non-object receipt JSON can reach `.get` and abort valid rebuild
siblings; accepted cancellation after capture-failure publication leaves cancelled
UI/manifest but failed catalog, conflict and a stuck marker. The complete source
report `group-review-report.md` records GR1/GR2/GR3 Important/P2 OPEN and source
verdict changes requested. Its global assessment remains provisional pending the
committed docs supplement. No final all-source/docs acceptance or fixes are claimed.
Scoped NB1/NB2 acceptance and a green full do not accept Task 3/group A/M2. Await
final findings, RED/GREEN/re-review and verification after any source correction,
then current-head PR/Copilot received/responded/Windows CI/guarded merge gates.
There is no M2 A PR or hosted group CI approval yet.

Rulings 20–37 remain unchanged. R35 ordering is preserved: finish/merge A and
required contract-doc PRs before root creates separate complete-group project chats
M2 B and M3 A. Future chat IDs/branches/worktrees/executors/merged-A base remain
pending; none created. Root alone orchestrates leases/contracts/integration/merges,
with serialized migrations/pyproject/version and exclusive sensitive suites.
Prepared four B/M3 A docs in m2-segments were not changed by this writer. Version
remains 0.2.0; 0.3.0 only at B/M2 closure; final 1.0.0 goal and real acceptance
requirements remain intact.

## 2026-11-06 — Combined GR1–GR3 wave integrated, full 3 in progress

Root `7bfd0cbf477a42aacc44b83b3d2da1e438801756` integrates Green
`ec55b9564d3af01247d3367675a340a361f6b6ef`. Read-only docs-author Git inspection
confirms matching source tree `2b4036f7deb905efb0a8836f378d267a066564b4` and tests
tree `a4310416bd10dc922b49e010d8495a98bfdfd585`; root reports empty source/tests/
config/scripts/workflow diff. Exactly six production files and three independently
authored new regression files; no dependency, schema migration, version, process,
protocol, deadline or product-flow change. Worker tracked files are clean; existing
untracked uv-setup.log was preserved. This is integration, not acceptance or merge.

The single whole-group source/docs review is final changes requested on
763a891..8087e25 plus committed docs supplement e00dd08: GR1–GR3 Important/P2,
GD1/GD2 Minor/P3. Minor checkpoint corrections are committed in 7be93af. There is
one scoped independent re-review of the combined wave and documentation, not a
second whole-group review or restart of NB1/NB2. Provisional source inspection
considers GR1–GR3 ADDRESSED with no new actionable breakage; final source/docs
verdict awaits committed documentation and actual full 3 evidence. Keep GR1–GR3
OPEN until that final independent verdict. Hosted gates remain pending.

R38 implemented: all final producer paths call the output writer's internal
before_metadata_commit callback after subordinate artifacts and before the actual
final session.json replace. Marker3 retains token, expected parent, original
optional ID, source kind and intent, adding exact role-validated hashes including
the actual staged prospective manifest bytes. A pending/unmatched final outcome
retains source/marker bytes with visible uncertainty through the existing
RecoveryCandidate.error_summary; it cannot adopt the old result or invoke the
provider. Markers1/2 remain readable without invented seal/proof; receipts 2/3 and
DBschema 2 stay unchanged. Real controller capture-failure publication is privately
deferred through the existing cancellation cutover so one accepted cancelled
outcome is sealed before first catalog ingest. Canonical and None-source-ID shapes
retain one identity/partial revision, original capture error and audio. Direct
persist_capture_failure and injected processors keep their contract. Receipt
object/nested container/hash validation isolates malformed meeting trees with an
identified warning while valid siblings/repeat discovery/maintenance JSON work.

Independent RED original 12 cases:11 failures/1 passing interrupted-attempt control,
four sequential retained logs totaling 27.48s. Initial GREEN 12 passed/21.67s. Affected
21-file focus 404 passed/1 symlink-privilege skip/159.03s precedes only the narrow
pending-v3 warning correction. The 13th additional pre-final-replace control was
authored without baseline execution; actual run against the first candidate gave
1 failure/5 deselected/3.93s, exactly absent visible uncertainty warning while old
R1/interrupted state/source bytes/marker were preserved. After the narrow correction,
final group plus recovery focus 26 passed/34.46s (all 13 group cases plus malformed
marker, legacy-discovery ownership and NB2 controls). These overlapping runs are
not summed as one suite. Raw logs .superpowers/group-fix-*.txt and implementation
report group-fix-implementation-report.md are retained. Docs read final summaries,
source diff and report; docs executed no tests/imports/build/mypy.

Nine-file Ruff/format checks pass. Canonical mypy against8087e25: baseline/current
79 errors in 20 files/65 source files; new touched-file diagnostic messages {}.
This is comparative no-regression evidence, not globally clean typing. Formatting
normalized mixed processor-call newlines only; assertions were not changed.

Fresh CPython3.13.15 wheel/sdist build and off-repo -I noneditable probe passed on
exact 7bfd0cb at 2026-11-06T00:43:49.472905Z. Probe
.superpowers/m2a-wheel-catalog-probe-7bfd0cb.json confirms 65 byte-identical Python
files/schema 2/FTS5; root reports empty FKcheck/integrity_check=ok. Artifact directory
.superpowers/m2a-final-dist-7bfd0cb; wheel SHA256
e2f9c3ff09a5d5b41fcec9c35c1fab149294e9901f276e042bd2ce0bd12b0827,
sdist499d9249202451e95dafb3718dd78f2004bc825659f5810659f401a5707e92ee.
No provider/hardware used. Both wheel-smoke outcomes await full 3 result.

Full 3 started alone at 2026-11-06T00:44:04.5472024Z, source 7bfd0cb, fresh wheel;
logs/XML .superpowers/m2a-integrated-final-3.*. Final result: **8 failed, 945 passed,
7 skipped in 364.23s**. Docs independently parsed XML: 960 cases/8 failures/0 errors/
7 skips/internal 362.276s. Both wheel CLI/GUI cases pass with no failure/skip nodes
(3.593s/2.747s). All eight traces show TypeError for additive before_metadata_commit
in two old test_capture_recovery publication wrappers, real-child publish and
simulated publish_at. The independent RED author owns the narrow optional-keyword
forwarding correction on codex/m2-capture-fixture; every assertion and real/simulated
crash cutpoint stays intact. Its 13-case focus (6 real/7 simulated), test-only commit,
root integration and corrected full 4 are pending; no product source fix diagnosed.
Current source/wheel/probe 7bfd remain exact if only tests change. Historical full2
at 8087e25 remains valid 940 passes/7skips/325.09s with both wheel smokes passing for
its own source; full1's five failures/920 passes/7 skips and prior diagnostics/timeout
remain preserved. No passing aggregate is claimed for the new source.
Evidence levels: implementation integrated with final focused GREEN; automatic
local synthetic focus/static/wheel evidence, failed full 3 and corrected full 4/hosted CI
pending; no new hardware/provider/clean-install certification. Task 3/group A/M2
remain unaccepted; version 0.2.0, 0.3.0 only at B/M2 closure. Two-hour acceptance
remains omitted by ruling 5. No new ruling or DoD change. R35 still requires A
merge plus required contract-doc PR merges before root creates project chats B/M3 A;
IDs/branches/worktrees/executors/real merged-A base stay pending, none created.
Prior future docs/fixtures remain untouched. Copilot received/responded on current
head, exact-head Windows CI, guarded admin merge and ledger remain required.

## 2026-11-06 — Current integrated full 4 green; final scoped docs verdict pending

Execution head ef70f78cfc9c8f2910e77b2b2818ce2e6b4d71ae integrates the TEST-ONLY
fixture correction c3a3ccbcf2928502cbf0d0881fdfee3d7f86d84a. It changes only two
publication-wrapper signatures/delegations in tests/test_capture_recovery.py to
accept/forward optional before_metadata_commit. All 114 assertions are identical
by author AST comparison; all real/simulated crash cutpoints and deadlines remain.
Docs independently read the committed 24-line diff and report and final focus log:
13 passed in 24.82s, covering six real kills/seven simulated crashes. File SHA256
5E542C069A811CC3F209B55815EC52B5D953ED5F977699AF18D7C86B9582E134. Report/log:
.superpowers/sdd/M2_CATALOG_PLAN/capture-fixture-forwarding-report.md and
capture-fixture-forwarding-focus.txt. No product source changed.

Product source tree remains 2b4036f7deb905efb0a8836f378d267a066564b4 from 7bfd0cb;
tests tree is now 30c88848b3cf42c9ce4443328e3c8e0100e2af44. Root verifies no
source/config/scripts/workflow diff. The existing fresh 65-file noneditable wheel
and probe of 7bfd0cb therefore remain exact; no redundant build or new artifact
hash is claimed. Full 3's eight failures/945 passes/seven skips remain preserved
above with their actual TypeError diagnosis, not relabeled as passed.

M2A-INTEGRATED-FULL4-ef70f78 ran alone from 2026-11-06T00:54:42.9822634Z with
QT_QPA_PLATFORM=offscreen, synthetic OPENAI_API_KEY and the same fresh noneditable
wheel environment. Root exit 0; actual result **953 passed, 7 skipped in 358.94s**.
Logs/XML .superpowers/m2a-integrated-final-4.txt/.xml. Docs independently read final
summary and parsed XML: 960 cases, zero failures/errors, seven symlink-privilege
skips, internal 358.621s. Both wheel smoke cases pass without failure/skip nodes:
CLI 3.018s, GUI 2.634s. This is a passing current integrated full on unchanged product
source plus the corrected test fixtures, not a new hardware/provider/installer
certification or hosted CI result. All historical failed suites, old full2's
940/7/325.09s and the unexplained unchanged child timeout retain their own scope.

R38 is implemented and locally automatically verified. The same independent
reviewer provisionally considers GR1–GR3/GD1/GD2 addressed and the narrow fixture
accepted; the final source/docs verdict awaits this committed documentation
supplement. GR1–GR3 formal status remains OPEN until that final independent
assessment. No second whole-source review, new ruling, DoD change, task/group/M2
acceptance or version bump. Version 0.2.0, two-hour omission under ruling 5 and final
1.0.0 acceptance requirements remain unchanged. PR/current-head Copilot received/
responded, exact-head Windows CI and guarded admin merge are pending. R35 still
requires A merge plus necessary contract-doc PR merges before project chats B/M3 A;
no chats or future-front execution have started, and future IDs/base remain pending.

## 2026-11-06 — Final independent technical verdict and routine ledger cleanup

Same scoped reviewer APPROVED source7bfd0cb, fixtureef70f78 and committed docs
8845877d75342d1c0f65f1a6674155c7439ab4ce in group-fix-review-report.md:
GR1/GR2/GR3/GD1/GD2 ADDRESSED, no remaining Critical/Important finding or new
source defect. Task3 is implemented, locally automatically verified and technically
accepted. Full4 evidence and every historical failed run remain unchanged.
GD3 Minor/P3's three stale current phrases (JSON source state, STATUS released
lease/completed full4, SPEC aggregate verification) are corrected in this normal
verdict update. No additional review/runtime is requested. Docs lease released.
Root may open the M2 A PR; Copilot received/responded, exact-head Windows CI,
guarded merge and ledger remain pending. Group A/M2 are not closed or certified;
version0.2.0 and R35 future-chat/contract-doc gates remain unchanged. No new ruling.

## 2026-11-06 — PR #21 Copilot correction wave 1 integrated; full5 passed

Copilot review5794475912 COMMENTED on published3394149 at01:21:05Z confirmed
C1 rollback (inline4488007346), C2 shared default catalog (4488007374) and C3
blocked completed replay warning (4488007407). R40 corrections are integrated in
c3cdf085c03718ca6a9d5db87ea0de28fa9652b0 from61fb8e2815887c19a1d6dc64572e5f469ec5cee9;
source b465d3198840f96d5d15a85eeb45e4312e4c4dec, tests293bc5038bae501dee07631704899e5f385e9025,
identical to worker. Three source files/three new independent tests, no other product
contract/version/schema/dependency/deadline change. Existing R41/R42 next-contract
planning rulings remain intact; neither is implemented by this correction.

Ordinary precommit Exception restores previous evidence before propagating;
BaseException/process termination unchanged, failed rollback retains backup/cause.
Default SessionProcessor shares the controller's actual MemoryService/custom root;
explicit processors retain contract. Rejected completed local replay becomes an
existing completed/can_retryFalse recovery warning before retry-audio probes;
metadata/marker/prior revision remain, no provider retry or new UI flow. Successful
replay/no-marker controls unchanged. Independent scoped verdict C1-C3 is pending.

Independent RED8 cases:5 failed/3 controls passed, sequential26.91s. GREEN8 passed
9.77s; affected15-file focus325 passed/1 symlink skip/141.36s. Ruff/format6 pass;
canonical mypy339/current79 errors/20 files/65 sources, no new diagnostics{}. Report
copilot-1-implementation-report.md and RED report/logs retained in local ledger.
Docs read exact raw bot comments, actual source diff/reports/probe; no runtime.

Fresh c3cdf08 wheel/sdist/probe at2026-11-06T01:47:42.753122Z:65 source files equal,
noneditable/schema2/FTS5; FK/integrity root-reported. Wheel SHA256
acbc092001eda20bcf980bf9d74d2c53c01698322641e9f8a9d313c34efec051; sdist
f7d80d8612aa6e2de13662324c16f670baa5022a2ad4dfcd976df1e6847b33ab.
Full5 started alone2026-11-06T01:47:43.289345Z, .superpowers/m2a-integrated-final-5.*:
**961 passed,7 symlink skips,0 failures in371.80s**, root exit0. Docs independently
read final log/parsed XML:968 cases/0 failures/0 errors/7 skips/internal371.710s.
Both wheel CLI3.747s/GUI2.978s pass with no failure/skip nodes. Current source-only
scoped inspection provisionally marks C1-C3 addressed/no new defects; final
technical verdict awaits committed docs supplement and actual full5 evidence. Prior independent approval/full4 and hosted Windows339 remain
historical. CI42142394863 on339 passed958/2wheel skips/250.79s; package42142395026
passed, proving339 only. Published PR head is still339, not localc3cdf08.

Root still must receive final current scoped acceptance, reply each inline, request
and receive Copilot on corrected head and get exact-head Windows CI before guarded
merge. No A/M2 close/certification/version change or future-chat creation. Two-hour
acceptance remains omitted by ruling5. R35 ordering and all historical failed
full1/full3/diagnostics/timeout plus full2/full4 scope remain unchanged.

Final Copilot-wave1 independent verdict: APPROVED, source/tests c3cdf08 plus
committed documentation f06b33b. C1/C2/C3 all ADDRESSED; no Critical/Important or
new actionable source defect. Reviewer directly verified full5 961/7/371.80s,
968 XML cases/zero failures/errors and both wheel smokes, with scope limits in
copilot-1-review-report.md. CD1 stale full5 heading/publication wording corrected
in this normal ledger update. Source/tests unchanged; no further runtime/review
requested. Root may publish, reply separately to inline4488007346/7374/7407 with
c3cdf08, and request/receive Copilot on the actual corrected head. Windows CI on
that head and guarded merge remain pending; no group/milestone closure or real
certification is inferred from this technical acceptance.

## 2026-11-06 — Copilot C4 integrated; exact-head complete Windows suite pending

Review5794829768 COMMENTED on published D23 at02:09:04Z resolves C1–C3 and adds
C4/4488285573. R43 was committed in3cf8726 before code. Source56af5253a8eec498c594bd6f1e1e456ad69f9453
integrates0a28842e9ac0a9f670a5e800077bf0fce8ae9e6d: src a17ec107c212d62e1984bb1cede094b579db5137,
tests c6a29f96af9ffc1e0c488ca73a430ef9a99b86b6, identical to worker. Only recovery.py
and one new independent test change. Marker-data ValueError is caught locally,
UnsafeSessionPath re-raised; fixed bounded non-echoing nonretryable warning retains
valid identity/status before WAV probes. No fallback proof, byte changes or provider.

Actual RED6 failures/2 controls in6.69s; GREEN8/8.18s; affected124/90.52s, zero
skips; Ruff/format2 clean, canonical mypyD23/current79/79 with no new diagnostics.
Fresh noneditable probe56af525 at2026-11-06T02:26:03.485121Z verifies65 equal source
files/schema2/FTS5, root-reported FK/integrity. Wheel SHA256
cdc99d7b0b76bdce2d8c606edb7adabcd335984be4fc0bce000690648a5bc37a; sdist
df30e3ffc9aa4e33d4b5b995f982d1c52097541ff1633b0035ee00074d686eb3.
Distribution file4 passed7.44s, XML4/0F0E0S/internal7.314s; installed wheel
CLI3.928/GUI2.748 pass, mutex0.005/path0.570 pass. Docs read source diff/reports/
probe and parsed actual XML; no runtime. Logs .superpowers/m2a-copilot-2-wheel-smokes.*.

Final independent scoped verdict pending committed docs. R43 requires the complete
Windows suite and package CI on the corrected exact head before merge; no duplicate
localfull6 and no waived full-suite gate. Full5CDF and CI_D23 are historical only:
D23 tests42147566672 passed966/2wheel skips/331.02s, package42147566683 passed.
Published PR21 stillD23; C4 unanswered/unpublished. C1–C3 replies4488243766/
4488243915/4488244052 resolved. Root must replyC4 with reachable correction SHA,
request/receive new Copilot, obtain exact-head complete-suite/package CI green,
then guarded merge. No group/M2 close, certification, version bump or future chats.
R39–R43 and all historical failures/timeouts retain their scope; no new ruling here.

C4 final independent verdict: APPROVED for source56af525 and committed six-doc
supplement58176ce; C4 ADDRESSED, no Critical/Important or new actionable source
defect. Reviewer checked actual focus reports, fresh65-file byte-equal wheel/probe
and distribution log/XML4 passed/7.44s, including both installed-wheel entries.
CD2 carried-forward CDF/current-pending note is marked historical in the normal
verdict update. No further local runtime/review requested. R43 still requires the
COMPLETE Windows suite/package on the actual corrected published head before
merge, plus newly received/responded Copilot. No localfull6, group/milestone close
or real certification is asserted by this scoped technical approval.

## 2026-11-06 — Copilot C5 integrated; current full-suite hosted gate pending

Review5795057762 COMMENTED on5b515e8844cc0d135461517dd55e907b65845c4d at
02:42:41Z confirms C4 resolved and adds C5/inline4488473222. C4 reply4488439090
and threadPRRT_kwDORsQx4M60We91 are resolved. Complete Windows CI5b42151367541
passes974/two wheel-environment skips/349.23s and package42151367491 passes;
these results prove5b only and remain historical for the new C5 correction.

R44 was committed4375247 before implementation. Rootc59ae331ebf124400ef3e476e5f0fcc029e83999
integratese8bd181f12fcfc25b8d66365689823552fa4e50b: src5c66169c0a93a8f0606a011bd9570bbdd9137903,
testsfb958d021eaf7d149c00a3a1be174e36fbef2a1c, identical to worker. Only recovery.py
and one new independently authored test change. Actual retry_parent LibraryError
or ambiguous-origin ValueError becomes a private signal; discovery keeps already
validated legacy metadata visible with its real identity/status/duration and a
fixed bounded nonretryable warning. It inspects no marker/error/audio/native
material for that warning and changes no source/catalog bytes. Actual owner-busy
and unsafe-path guards remain strict; stale materialize fails closed. No invented
UUID/parent/proof, provider call, repair, schema/dependency/version/deadline change.

Independent RED: initial five cases2 failed/3 controls passed10.98s, then one real
ambiguous-origin case1 failed2.95s on the same frozen5b baseline. Six distinct cases,
three RED/three PASS across two sequential runs (13.93s summed), not one six-case
run. The first five-case prefix stayed byte-identical. Final test SHA256
F7308104984F667919810A10F4575C01AE9B7F4D0B554A6D34468643CBD45696.
GREEN6 pass4.24s; affected17-file focus169 pass114.05s, zero failures/skips.
Ruff/format2 clean; canonical mypy5b/current79 errors/20 files/65 sources in both,
new touched messages{}. Reportscopilot-3-red-report.md/copilot-3-implementation-report.md
and raw logs remain in the local ledger. RED/GREEN files/runtime released.

Fresh wheel/sdist and noneditable probe c59ae33 at2026-11-06T03:08:14.816511Z:
65 Python files byte-equal, schema2/FTS5; FK/integrity passed as reported by root.
Wheel SHA2562c49dd9d896ce4b46d932bddc2f58cfb09380c7a22fe6d0d6a1f2e2f2c096de5;
sdist952b4706e290bc8e9134e61def5dadc09b341edf311ca136c46923ba8b7ee9a4.
Distribution file4 pass7.51s, XML4/0F0E0S/internal7.456s: installed CLI3.996s,
GUI2.757s, mutex0.007s and inherited-path0.559s. Docs read actual probe/stdout and
parsed XML, without runtime. Logs .superpowers/m2a-copilot-3-wheel-smokes.log/.xml.

Implementation and covered automatic local verification exist; final scoped
independent source/docs verdict is pending this committed supplement. R43/R44
require the COMPLETE exact-head Windows suite and package CI before merge; no
duplicate localfull7 or waiver. Published PR21 remains5b; C5 is not yet replied or
published, and new received/responded Copilot/current-head CI/guarded merge remain
pending. Full5CDF and every failed historical run retain their actual scope.
No group/M2 closure, real hardware/provider/clean-install certification, new ruling
or version bump. Two-hour acceptance is omitted by ruling5. R35 still requires A
merge plus required contract-doc PR merges before the two project chats; none
created, future IDs/branches/worktrees/responsibles remain pending.

C5 final scoped independent verdict: APPROVED for sourcec59ae33 and committed
six-document supplement3fdbd05; C5 ADDRESSED, no new actionable Critical,
Important or Minor finding. Reviewer directly inspected the source/test correction,
six committed docs, actual probe and distribution stdout/XML:65 byte-identical
installed files,4 passed/7.51s including both wheel entries, zero failures/errors/
skips. Report: `copilot-3-review-report.md`. No extra review/local full requested.
This routine verdict ledger changes no source/tests or acceptance definition.
Root must still publish/reply C5, receive new Copilot and complete exact-head
Windows suite/package success before guarded merge. No group/milestone closure
or real certification follows from technical approval alone.

## 2026-11-06 — M2 A closed and PR #21 merged with every gate

The catalog group is implemented and automatically verified, then merged; M2 as a
milestone remains OPEN pending group B/lifecycle/deletion and its closure criteria.
No new hardware/provider/clean-install certification or version bump:0.2.0 remains
current. Two-hour acceptance remains **omitida por ruling 5**, never passed.

The CLAUDE §7 procedure was completed in this exact order:

1. Non-draft PR [#21](https://github.com/srodriguez-lefebre/here/pull/21) targeted
   main with task/whole-group evidence and independent source/docs review in its
   description. Final scoped C5 approval covers sourcec59ae33 and committed docs
   3fdbd05 in `copilot-3-review-report.md`; earlier accepted findings remain scoped
   history, with no open technical finding.
2. Copilot requested on published head8a498e207812592ff84a0acc5ba4e9f392e02373 at
   2026-11-06T03:15:54Z and received as actual bot review5795325438 COMMENTED at
   03:20:34Z on that exact head: no open issues, C5 resolved, zero new inline
   observations. C1/C2/C3 replies4488243766/4488243915/4488244052; C4 reply4488439090;
   C5 reply4488660276 at03:15:37Z references reachable correctionc59ae33. All five
   threads are resolved; C5 threadPRRT_kwDORsQx4M60W6_- is included. Each substantive
   correction received a new review; no silence bypass was used. The bot's review
   text predated final test completion and did not replace the subsequent CI gate.
3. Exact-head Windows checks passed: complete test run
   [42155415514](https://github.com/srodriguez-lefebre/here/actions/runs/42155415514),
   **980 passed/2 skipped in307.46s**, completed03:21:08Z; package/installer run
   [42155415501](https://github.com/srodriguez-lefebre/here/actions/runs/42155415501),
   success completed03:18:48Z. Both head_sha values equal8a498e2. The two skips
   are installed-wheel acceptance cases without HERE_WHEEL_PYTHON, not passing
   cases; separate fresh exact-source distribution4/7.51s covers both installed
   entries. Copilot checkrun42155492338 also succeeded.
4. Root executed `gh pr merge 21 --merge --admin --match-head-commit
   8a498e207812592ff84a0acc5ba4e9f392e02373` only after those guards. GitHub merged
   at2026-11-06T03:22:06Z with merge commit
   **53712c5beedafc2d40e2abf10c13362a1c3c9f78**. Local Git verifies parents763a891
   and8a498e2; this is a merge commit preserving the group history, not a squash.
5. This DELIVERY entry records PR, exact reviewed head, bot review, per-observation
   dispositions, Windows runs and merge. No gate or acceptance definition changed.

Final sourcec59ae331ebf124400ef3e476e5f0fcc029e83999 and merged head have identical
src tree5c66169c0a93a8f0606a011bd9570bbdd9137903 and tests tree
fb958d021eaf7d149c00a3a1be174e36fbef2a1c. Named acceptance run:
M2A-CI-FINAL-8a498e2-20261106. Actual complete log retained in
`.superpowers/m2a-ci-42155415514.log`; docs read its actual980/2/307.46 summary and
skip reasons, final raw bot review/checks/thread JSON and the final independent
report. Docs executed no tests/build/mypy/GitHub actions and makes no new run claim.
R43/R44's complete CI route is now satisfied for A; no duplicate localfull7 ran.
Fresh wheel probe/distribution evidence remains sourcec59ae33, not a second CI run.
All historical failed suites/diagnostics/timeouts and source-specific passes remain.

Next action is a documentation maintenance PR from actual A merge53712c5 on
`codex/m2b-m3a-contracts`, same primary orchestration worktree. It adjusts the
existing M2B/M3A SPEC/PLAN contracts and M3 schedule before either implementation.
PR number/final review/merge still pending at this checkpoint. R35's two user-visible
project chats have not been created; their branch/worktree/executor/contract-base
IDs stay pending. Root remains sole orchestrator/contract/lease/integration/merge
owner; later M5B starts only after M2B and leaves claims integration until M4B.

## 2026-11-06 — Contract PR #22, BM25 continuation correction

Prepared-contract review PC1–PC3 finalized APPROVED on1fd228f, after A-closure
commitd8ebe3b. PR #22 opened non-draft with that independent result and evidence;
Copilot requested on exact1fd at03:36:31Z. Review5795454802 COMMENTED03:41:49Z
opens inline4488791517: corpus-wide BM25 changes can invalidate a saved-rank
cursor even after a nonmatching insert. Official SQLite BM25/data_version docs
confirm the rank inputs and connection-local version limitation.

R45 corrects the planned search contract: canonical complete-corpus generation,
one explicit read transaction plus coherent suppression, typed stale-cursor
rejection before old-rank use and restart through existing request handling.
Date/ID listing keeps its original insertion behavior. This changes no product
implementation, schema, retention, public flow or milestone acceptance clause.
Static checks retain all13/12 original SPEC clauses, prepared acceptance sections,
12/14 unchecked step lines and the full M3 numbered criteria section. The added
mutation tests are planned, not executed search evidence. Scoped independent
review of this committed correction remains pending.

Historical exact1fd CI passed980/two wheel skips/294.91s in42157559503 and package
42157559427 passed; root retained/read `.superpowers/contracts-ci-42157559503.log`.
These are not the corrected-head gates. Reply4488791517 with the reachable fix,
request/receive new Copilot and get complete exact-head Windows tests/package
green before guarded merge. No future chat or implementation has started.

## 2026-11-06 — Contract PR #22 merged; separate fronts initialized

The scoped independent R45 review APPROVED96f76db, inline4488791517 ADDRESSED.
Root published96f, replied4488851997 at03:53:51Z with that fixing commit and
resolved threadPRRT_kwDORsQx4M60XqLK. New Copilot requested03:54:08Z on exact
96f; review5795547739 COMMENTED03:57:00Z confirms no open issues and R45 resolved,
with zero new inline observations. Complete Windows tests42159238848 passed980/
two installed-wheel environment skips/304.66s; package42159238847 passed on96f.
Raw log `.superpowers/contracts-ci-42159238848.log`, checks/reviews/comments/threads
JSON retained alongside it. Previous1fd CI remains historical. No search code or
search-runtime acceptance is inferred from this documentation-only validation.

Root checked non-draft/main/exact head, received bot identity, every individual
reply/resolved thread and all exact-head checks before invoking
`gh pr merge 22 --merge --admin --match-head-commit 96f76dbbcb5ab4ba92866d9acf73c2673e140ee8`.
Actual merge:73d3cb384bd422de6899d8c7b761f3f3159ea3f1 at03:59:54Z. This completes
the required contract maintenance before dispatch; no milestone DoD was changed.

As explicitly requested, root created exactly two project chats through the app,
each with its own native worktree, from actual main73d3cb3:

- M2·B: ciclo de vida y borrado, chat01a1af04-b158-75a2-8933-98783880f3e8,
  branchcodex/m2-lifecycle, C:/Users/savar/.codex/worktrees/faab/here.
- M3·A: búsqueda y acciones, chat01a1af04-e779-7363-be61-c840651b0b18,
  branchcodex/m3-search, C:/Users/savar/.codex/worktrees/2710/here.

Root independently verified both actual branches, exact base SHA and clean Git
initialization, with accepted A53712c5 ancestry. Initialization reads only; no
future source/test/doc implementation, suite/build or provider invocation before
the full GO. STATUS records the IDs/bases/responsible executors and leases. Root
remains sole global contract/file/runtime/integration/merge orchestrator; each
chat executes its whole group with distinct RED/GREEN/review/docs subagent roles.
The first reserved host runtime window is B4 RED; M3 prepares without running
tests until a separate grant. Shared metadata/types/UI handoffs are explicit.

Real M1/0.2 upgrade baseline preparation is also retained under
`.superpowers/m5-upgrade-baseline-0.2.0/`: original run42102224714/artifact13450512413,
six supplied checksums and730 portable inventory entries verified. No installer
or binary was executed; this is fixture preparation, not upgrade certification.
Report `.superpowers/m5-upgrade-baseline-preparation-report.md` preserves actual
installer/portable hashes and provenance, separately from the artifact archive
digest. M2 remains open/version0.2.0; two hours remains omitted under ruling5.

## 2026-11-06 — M2 B task4 accepted locally; independent fronts continue

Task4 SOURCE4e1b2cead486563516b69e09fb45543ee85b53aa is implemented and
automatically verified locally with synthetic data. Distinct docs author committed
96e8aed255a442acb14bbdff5c32877ec201c628 (B SPEC/PLAN/EVIDENCE only), preserving
src4ca55bbe7e88ff59f79dee47e8740fef2253718e and
testsbf4f471a87ad84df8ac41f8da375f8fd1025f42e. Root read the actual full log/XML,
same-reviewer scoped verdict and distinct docs report before accepting this handoff.

Named run M2B-T4-R1-FULL-4e1b2ce-20261106 passed1043/skipped9/390.03s, exit0;
JUnit1052/0failures/0errors/9skips/internal389.952s. Two installed-wheel environment
skips and seven unavailable-symlink-privilege skips remain omissions. Current
comparative mypy9e10c9c→4e1b2ce is79→79 inherited diagnostics with empty normalized
file/message multiset delta, same config; this is not a type-clean baseline.
Original independent review's B4-R1 is ADDRESSED, scoped SPEC/R49 and quality
APPROVED, no new findings. R49 reuses persist_state in the state/event transaction;
postcommit repair preserves actual IDs/occurred_at/outcomes without duplicate events.

Detailed commands/hashes/history are in M2_LIFECYCLE_EVIDENCE.json. Initial RED,
R48 supplement, old full1036/9 while R1 was open, R1 RED5, real-wrapper RED2,
GREEN7, compatibility128P/1F, callers40P and the separate corrected owner1P are
retained with their exact sources. The last two results are not a fresh129-pass
run. The owner test retains the original publication identity and adds complete
state-journal/no-prepared assertions. No failed result or withdrawn unexecuted
guard draft is relabeled as a pass. Linked attribution has state2 reconstruction;
unlinked global participants remain SQL-durable only.

Root authorized M3 to consume ONLY frozen96e8aed for real title/version/FTS
integration, preserving its R46 DTOs and canonical errors; no new core writer lease
was granted. B begins task5 RED in write-only mode after task4 acceptance, retaining
all nine R42 boundaries and R50. No B5 guard/reindex/purge or M3 performance result
is implied. The UI's separate42-pass checkpoint and scoped R1–R3 review remain
synthetic local evidence; actual B4/B5 consumer integration and whole-group gates
are still pending. Root keeps global docs, runtime rotation and all merges.

Group B/M2 remain open at0.2.0. Fresh wheel/package/build smokes, exact-head Windows
CI, received/responded current-head Copilot and guarded merge remain mandatory.
No new hardware/provider/clean-install certification is claimed. Two hours remains
**omitida por ruling 5**, never passed. STATUS records actual chat/branch/worktree
IDs and the current writer/runtime leases; completed A is not restarted.

## 2026-11-06 — Coordination records PR #23 merged

PR [#23](https://github.com/srodriguez-lefebre/here/pull/23) publishes the four
coordination/evidence documents and R46–52 without product source/test/schema/config/
version changes. Independent reviewer parallel_contracts_review APPROVED final
head13f23b569b9375cb88c8a686e1ca9f31afa8dbcd; editorial M1 ADDRESSED. Its continuation
checked only the one-word Copilot correction, preserving the earlier assessment.

Initial Copilot5798303411 COMMENTED at09:37:03Z on bca7a93 identified spelling
inline4491018724. Root corrected it in13f23b5, replied4491036067 in that same thread
at09:39:21Z and verified threadPRRT_kwDORsQx4M60c8bU resolved. New review requested
on exact13f at09:39:36Z; actual bot review5798363749 COMMENTED at09:43:03Z reports
no open issues and the correction resolved. Own reply metadata is not bot review.

Exact-head Windows CI42196684370 completed successfully: actual retained log
980 passed/2 installed-wheel environment skips/277.06s, plus wheel/source build.
Windows package42196683781 also succeeded on13f. These validate the unchanged
accepted A source in this documentation PR, not unmerged B5 or M3 code. Raw checks,
reviews, individual comments, resolved threads, workflow metadata and CI log are
retained as `.superpowers/orchestration-pr23-*-13f23b5.json` and
`.superpowers/orchestration-pr23-ci-42196684370.*`.

After verifying non-draft/main/exact head, independent verdict, received bot review,
individual reply/resolved thread and both exact Windows checks, root invoked
`gh pr merge 23 --merge --admin --match-head-commit 13f23b569b9375cb88c8a686e1ca9f31afa8dbcd`.
Merge commitc4d79b2759cb857094f5fa22adf5b1ad2865f69b at2026-11-06T09:47:58Z.
This closes the records PR only. M2 B/M3 A, actual native/guarded interoperability,
milestone versions, final suites and certification remain open. No gate or DoD
changed; two hours stays **omitida por ruling 5**.

## 2026-11-06 — M3 B preparation/contracts PR #24 merged

PR [#24](https://github.com/srodriguez-lefebre/here/pull/24) publishes the prepared
M3 B SPEC/PLAN, R53–56 and source-bound coordination/acceptance records. It changes
six documentation files only. Independent reviewer parallel_contracts_review
APPROVED final head3e2f6bff768de0a36b7b6f6704f5b36a9637ae90; publication/dispatch
R1 and historical-checkpoint R2 ADDRESSED, no open findings. All11 acceptance
criteria,14 full task blocks and Closing requirements remain; no M3 B dispatch.

Copilot was requested on that exact head at2026-11-06T12:43:20Z. Actual bot review
5800249014 COMMENTED at12:45:47Z recommends approval/no open issues. There were
zero inline observations, so no reply/fix loop was necessary. Exact-head Windows
CI42219811270 succeeded:980 passed/two installed-wheel environment skips/326.90s;
Windows package42219811401 succeeded. Source5c66169c0a93a8f0606a011bd9570bbdd9137903,
testsfb958d021eaf7d149c00a3a1be174e36fbef2a1c and config7143d4d remain identical to
main/A. These checks do not validate unmerged B/M3 product changes.

Root verified non-draft/main/exact head, independent verdict, received bot review,
zero observations and both completed successful Windows runs before invoking
`gh pr merge 24 --merge --admin --match-head-commit 3e2f6bff768de0a36b7b6f6704f5b36a9637ae90`.
Merge3e76a207cf828b50b8e07cbd8136830b38fea80b at2026-11-06T12:52:24Z.
Raw reviews/comments/checks/run metadata and complete CI log are retained as
`.superpowers/m3-library-contracts-pr24-*`; the independent report is
`m3-library-contracts-pr-review-report.md` under the root SDD reports.

This closes documentation only. B whole-review W1/W2/W3, successful full, final
types/docs/native/consumer integration and product delivery remain open. M3's
valid R55 p95902.413285ms still fails500ms and UI heartbeat is incomplete.
No new hardware/provider/clean-install certification or version change;0.2.0
remains current. Two hours stays **omitida por ruling 5**, never passed. M3 B GO
still requires the actual reviewed/open-A-PR handoff and accepted contracts;
early M5 B still waits for actual M2 B merge.

## Pausa explícita — 2026-11-06

El usuario solicitó guardar el trabajo y cortar, con mensajes de commit en inglés.
Se revocaron todos los grants de fuente/runtime y se detuvieron ambos frentes.
Los cambios de código, tests y planes preparados se guardaron en commits locales
`paused: ...`; STATUS contiene ramas, worktrees y SHAs de retoma. No se ejecutaron
nuevas suites, builds, smokes o merges para este checkpoint. Los resultados previos
conservan sus scopes; el p95 848,67978 ms sigue fallido y el writer R62 pendiente.
Los logs/manifests ignorados y datos sintéticos de ejecución siguen locales;
ninguna credencial ni biblioteca privada forma parte de los commits. La pausa no
acepta WIP ni cierra otro grupo/hito. Reanudar solo por instrucción del usuario.

## 2026-11-13 — Resumed search validation and measured performance

The user resumed M2–M5 and removed Copilot review from pending PRs under ruling 64.
The two existing work chats resumed from their preserved commits. `STATUS.md`
records the restored paths and active responsibilities.

R63 validation on head `ca80f49a4427c1a047cac4c06d7d16c606560c88`, source
`64013ade05571517cdac5cc0fee43e49c58e1e30`, passed both Ruff checks,
`r63-row-controls-1` (8 passed, capture deselected), `r63-generation-controls-1`
(10 passed) and `r63-regression-1` (240 passed). Independent review approved
the functional scope and checked the 162 file bindings and retained v2 oracle.
Those runs are level 2 synthetic evidence.

`r63-query-benchmark-1` used the same head and the original synthetic fixture,
with five warmups and 40 measured calls. It failed the strict 500 ms limit
with p95 879.4833999891125 ms and median 809.5637999940664 ms. XML time was
51.261 s and SHA-256 was `94F2CEA4A1025D397B3B618D49D57B601246DB3890B7756A527E5DB6E825EBD8`.
The logs, raw samples, XML and receipts are in the M3 chat worktree's
`.superpowers/sdd/M3_SEARCH_PLAN/`. Performance acceptance remains open.
The subsequent `r63-query-phase-probe-1` diagnostic used the same source,
fixture and query, with one control and one observed call after warmup. The
observed call took 777.44 ms, including 539.90 ms in generation and 222.99 ms
at guard entry. SQLite execute and fetch in generation took 350.66 ms and JSON
encoding took 148.28 ms. The receipt binds the synthetic fixture and matching
page and cursor. This is phase evidence from a single diagnostic, with no new
percentile or product change.
There was no level 3 certification or version change. Two hours remains
**omitida por ruling 5**.

## 2026-11-13 — Recovery writer RED and portability preparation

`r62-red-1-6adcd848` on `74555617426f4f760dca64735d0b28bec5fd6424`
ran nine synthetic recovery cases. Seven failed and two stable-unmapped controls
passed. The four mapping/owner/deletion handoffs and the two missing-authority
cases observed source material or marker effects before rejection. The direct
scope case failed because `MemoryService.recovery_publication` was absent.
XML time was 8.582 s and SHA-256 was
`76C307264BBEE5DF330AC587C23CBA11E086FBD930A3A86D62A9D4B9813B15A1`.
This reproduces the defect and leaves GREEN, integration and acceptance open.

`r62-green-1-25354948` then passed the same nine cases in 7.91 s with producer
`F027EA6D`, consumer `07FEABE6` and unchanged test `99510E10`. Exit 0, XML time
7.853 s, XML SHA-256 `B1886368A502F9790A3AA95FCC44ECA54C21DB85544F3D9F56B3090C6737547F`.
This is scoped level 2 evidence. Independent review, broader regression checks
and group integration remain open.

The independent review of frozen candidate `7994ebc` requested four changes.
`r62-review-red-1-009b46ae` on test-only `c8747aa` reproduced all four in 9.15 s
(exit 1, XML 4 failures in 9.104 s): compensation with a held lease, exact
committed replay on a reused path, early effects with a discordant receipt,
and a WAV-only retry using a valid rebuilt parent. XML SHA-256 is
`3369E9A5954FB21916D87C67AE22282DA6C45F65CF7C11B8C23C212C1A728E99`.
The first nine-case GREEN remains evidence for its own cases and source.

`r62-ambiguous-red-1-3480b2d4` added a failing control on `62b1e8f` for
an ambiguous committed token (1 failure in 5.67 s). The correction frozen in
`b365fa9` passed all fourteen focused cases in `r62-green-2-51dfbfff` in
18.16 s. XML SHA-256 is
`A711922133A63C919F2C81FF5F38FDD7BE46E589299D5D2E32EC6588C8F286E0`.
The broader `r62-regressions-1-ceef8825` run had 82 passes and 13 failures
in 143.37 s. W3, R59 and R60 passed. Settings failures show an empty boolean
from the runner, and the SQLite Busy warning case needs separate verification.
This result keeps the regression gate open.

The M5 B preparation draft `e20c095cc39dc4f59fa55d04208cbffeae6b8ae8`
received an independent static re-review after correcting temp-file recovery,
group-bound import receipts, compression limits and the review gate. The eight
SPEC acceptance clauses and fourteen PLAN checkbox blocks retain their text.
The concrete B5 and Windows file-identity bindings remain for the contract PR
after the M2 B merge. Claims still require the M4 B handoff. No M5 B runtime
evidence or certification was produced.

## 2026-11-13 — M2 B integrated source and release candidate

`r62-green-3-61a5088c` passed 110 cases in 166.35 s on source `d00a1d4`.
It includes the R62 review fixes, destination collision, SQLite Busy warning,
W3/R59/R60 and publication/deletion recovery. The independent group review by
`b5_handoff_review` approved the source and verified the exact test bindings.
JUnit SHA-256 is `6595A12DA6AFCF2FC8B7619DD0908E79428BFEEF50E5F921644D6CDA8052583B`.

The first full candidate suite `b5-full2-350761adfc76-37061fb5` reported
1251 passes, 6 failures and 18 skips in 824.52 s. Five capture fixtures counted
the newly created catalog lock under their sessions tree. `7b9f532` put the
sessions and data roots in separate test directories, preserving all checks
of captured data. The sixth failure reproduced missing translation of a raw
SQLite error in `catalog_read_view`. `f626933` restored the R50 translation
with R59 exception propagation for other caller errors. The independent review
approved the delta. `b5-full2-six-failures-focus-6e5183bb` passed 19 cases.

`ec57204` formats the five affected files and annotates the deletion warning
tuple. The independent review verified unchanged assertions and warning values.
Ruff and formatting checks passed for all 27 touched Python files. Canonical
layout mypy comparison with `3e76a20` found 79 diagnostics in both trees and
zero new diagnostics in changed source. The first version of the comparator
inherited mypy's exit 1 from the known baseline despite an empty diagnostic
delta. The receipt records each command result and the comparator now exits
explicitly when that comparison passes.

`350761a` sets version 0.3.0 in the project, local lock entry, packaging and
build workflow without changing dependency pins or AppId. The development host
has an existing stable AppId installation and Start group. The hosted Windows
package job will exercise the stable installer lifecycle in its isolated runner.
The local wheel verification uses a separate noneditable installation and
synthetic roots. No level 3 certification is claimed.

The corrected full `b5-full2-ec572046c277-38b8014c` on `ec57204` passed 1257
of 1275 tests in 730.49 s, with 16 local symlink-privilege skips and two
installed-wheel skips. Exit 0, JUnit time 730.426 s, SHA-256
`66B21E06E22D965DB49010BC1760E73BED0EDCC61F94D75A74521809F009A041`.
The subsequent release commits retain source, tests, packaging and config.
This is level 2 evidence. The accepted B source contracts were handed to M3 A
for the independent R52 consumer tests.

`m2-030-wheel-a4e464a319f7-a98d6f06` built wheel and sdist on the same source
and config at `a4e464a`, then installed the wheel in a fresh noneditable
environment. Version metadata and the five memory subcommand help outputs
matched the release documentation. Four distribution checks passed in 10.46 s.
JUnit SHA-256 is `36CAC6038124FF3911E483729A6CDD067113D8803A7000EAFC062B75BA98B38A`.
Wheel SHA-256 is `83D7496075BE671F40551ADB2287D963ACD33BF701FCCE0BB9F21E8960E0339C`.
Sdist SHA-256 is `18D2276C38A22F0CC3F4C85336701F74FD5980D35074D63DD5A0619F25B8AE52`.
This is local level 2 evidence. The hosted build generates its own artifacts.


## 2026-11-13 — M2 B hosted distribution verification

Windows package run [43461764783](https://github.com/srodriguez-lefebre/here/actions/runs/43461764783)
passed against PR #25 head `55d68e2c333ccea5d1b3cd6672f66ece8908f536`.
The artifact is [here-0.3.0-windows-x64](https://github.com/srodriguez-lefebre/here/actions/runs/43461764783/artifacts/14056018512).
Its provenance records synthetic PR merge commit `1bdea0ef7208436987138aa2ead388c0ecea0ccc`,
whose tree `ccf0f524b2828ad18c86468bb1a9e63367ee3e2c` matches the PR head exactly.
The build used CPython 3.13.15 x64 and Inno Setup 6.7.0 on Windows Server 2025
10.0.26100. It retained the stable AppId and reports a clean tracked tree.

| File | SHA-256 |
|---|---|
| `here-0.3.0-windows-x64-setup.exe` | `739a8121346dcb0c63e6dd94f7b0dd879903c1699c363be536cc6e5f42a9779d` |
| `here-0.3.0-windows-x64.zip` | `d110977a67967a1283e0938debc01716e98a5a0aa0221013e027552e9b350a34` |
| `here-0.3.0-py3-none-any.whl` | `add4ce69de8a0df027f14e0bf8c52e079f781695af6b8c02ae22433a2b4a5981` |
| `build-provenance.json` | `029fa577940725e7ab428a597cf9e426d2cce8e413d6a60062fb5a5779a6d39a` |
| `bundle-inventory.json` | `67d0ae8fcf7408bee83260197965fb24ff7bd5a9d662c2575c995d3ac62d8f4e` |
| `compiler-provenance.json` | `b6332898d505c6d341c8dc07243d4a8a4c8d12709c8a55ab5dca4366e7e5b71e` |
| `SHA256SUMS.txt` | `0cdb95b465e34ee00a1406663aa9aa5723d023132d1d58dfbe38348fb0c731b4` |

All six manifest entries matched the downloaded files. The inventory lists 732
files. The portable ZIP contains `_internal/notices/THIRD_PARTY_NOTICES.md`
and the wheel notice inventory. Hosted `acceptance.json` reports success for
no-key frozen startup, Start shortcut launch, payload identity, active-update
refusal, reinstall and uninstall with the synthetic data preserved.

Level 2 automated Windows evidence. Independent Windows 11 installation and
physical audio checks remain for M5. Two hours remains **omitida por ruling 5**.

PR #25 merged at 2026-11-13T16:29:41Z as `b4b3d1beb9b05e33ae03ab8381e805aa6a23ffc8`.
Independent group and follow-up reviews are recorded in the PR body. Ruling 64
applied. Root verified both successful Windows runs bound to `55d68e2`, then ran
`gh pr merge 25 --merge --admin --match-head-commit 55d68e2c333ccea5d1b3cd6672f66ece8908f536`.
Windows CI [43461764790](https://github.com/srodriguez-lefebre/here/actions/runs/43461764790)
reported 1273 passes, two installed-wheel skips and 456.71 s. The CI wheel and
sdist built successfully. The independent fresh wheel run covered the two skips.
The merge tree is identical to the reviewed head and the package build tree.

## 2026-11-27 — M3 A search merged

[PR #28](https://github.com/srodriguez-lefebre/here/pull/28) merged into
`main` as `a1a83629cdfab64dd249f877cdd443e7f7d96b08` at 13:32
Montevideo. Independent reviewer `m5_portability_package_io_review_sol`
approved exact head `3a9cc11afe7e11c76d4bc197968d09b1b1ef9dc7`.
Copilot review was omitted under ruling 64. Both Windows checks were green
on that head before
`gh pr merge 28 --merge --admin --match-head-commit 3a9cc11afe7e11c76d4bc197968d09b1b1ef9dc7`.
The published merge commit has the reviewed head as its second parent.

Level 2. The compiled search candidate `7b04f76` passed the public 5+40
gate at 397.39594 ms p95, and delivered eight Qt queries with a 9.462 ms
maximum heartbeat interval and drained workers. Later product-file changes
only named the actual buffered-reader type. The earlier local full run
preserves its 1,699 passes, one stock trace failure and 23 skips.
The isolated stock/native correction passed 13 cases and the exact final
head passed five checks on the verified loader and synthetic search hit.
[Windows CI 46032934133](https://github.com/srodriguez-lefebre/here/actions/runs/46032934133)
ran the shared suite with 1,619 passes and 104 skips.

Level 2. [Windows package 46032934126](https://github.com/srodriguez-lefebre/here/actions/runs/46032934126)
records the same clean source commit. The 110 native controls and six
frozen GUI and CLI activation smokes passed. Independent verification
matched all six external hashes and 736 entries in the portable inventory.
The artifact wheel installed noneditably, returned one synthetic search
hit through the canonical route and passed five distribution smokes.
Receipts are in
`C:/Users/savar/.codex/evidence/here/m3-native-windows-distribution-20261127/`.

| Artifact | SHA-256 |
|---|---|
| Installer | `639cc43ecc3f5bbc5648bb86b5a4cd0cb986a1985dace9af7ae140fd7232e88c` |
| Portable ZIP | `d42dd62fc86560e1cd4d02b9dbc6eadb7750d8fc66658c3ad0db32e387ddfc89` |
| Bundle inventory | `5920e08f860efe7383afa5e59510db03197f9c1eb3126a7e7b77b88275d11723` |
| Build provenance | `2c6d8a6378886db46ee54c2b7f31e111509b7a738d2a5487ab278e54024290a8` |
| Native DLL | `2eae69fcdbfcdf42ca0709c8697fa3f434de7bde4eafc606dab175faa456e566` |
| SHA256SUMS.txt | `3fa614b5a634ce4ca73a3d3f83be604812a05a8d961f067eb3bbf274654e5835` |

The M3 B contract update binds this merge before rebasing the retained
`b36162a` candidate. The 0.4.0 release remains part of M3 B.

## 2026-11-27 — M3 B documentation handoff merged

[PR #29](https://github.com/srodriguez-lefebre/here/pull/29) bound the M3 B
spec and plan to the accepted A merge. `m5_portability_package_io_review_sol`
approved the exact documentation head `d57a43d451c652da7a474954991af7f5cef24d78`.
Ruling 64 applied. Windows [CI 46034925816](https://github.com/srodriguez-lefebre/here/actions/runs/46034925816)
passed 1,619 cases with 104 skips and [package run 46034925769](https://github.com/srodriguez-lefebre/here/actions/runs/46034925769)
passed on the same head, level 2. Root used the protected merge and verified
the resulting main commit `8d0b03d92524c78ca6983db0fc64e1048e7b2a6c`.
The rebase preserves all 34 retained M3 B commits in `063d974`.

## 2026-11-27 — M3 B integrated verification and 0.4.0 candidate

[PR #30](https://github.com/srodriguez-lefebre/here/pull/30) tracks the original
reviewed implementation head `063d974` and the following release candidate.
Level 2 local compiled-profile `m3-b-r76-full-063d974` passed 1,801 cases
with 24 skips in 708.50 s, exit zero and no residual workers. The 143 cases
covering the citation and guarded read view, library, navigation, player and CLI
playback all passed. The public corpus reached 395.381 ms p95 and eight Qt
queries had a maximum heartbeat interval of 13.2683 ms in
`m3-b-r76-product-gates-063d974`.
[Package 46036939106](https://github.com/srodriguez-lefebre/here/actions/runs/46036939106)
verified 776 inventory entries, 110 native tests and six frozen activation smokes.

Level 3 seek evidence remains `m3-b-seek-912f63f-20261127`, four markers
on Windows 11 and a maximum bound of 36.244753 ms. The independent review
and package comparison bind that playback path to the integrated product
per ruling 78. The controlled comparison is level 2 and the aborted desktop
attempt produced zero measurements. Receipts are in
`C:/Users/savar/.codex/evidence/here/m3-b-seek-063d974-20261127/`.
The 0.4.0 exact Windows jobs, protected merge and post-merge ledger entry
remain pending.

## 2026-11-27 — Verified Windows 0.4.0 artifacts

Level 2. The exact reviewed PR #30 source
`d29f83a1c7f69caa3261bb7ddab579a75d4bc4b9` produced a clean
0.4.0 wheel, installer and portable bundle. Independent verification
matched six hashes and 776 portable inventory entries. The workflow
passed 110 native SQLite controls, six frozen GUI/CLI activation
smokes, the QtMultimedia presence check, the installer, and
reinstall/data-preservation controls. Relative paths and SHA-256
matched for 156 playback runtime files, including the only packaged
Media Foundation plugin.
[Workflow 46039585947](https://github.com/srodriguez-lefebre/here/actions/runs/46039585947)
[Artifact 15219935874](https://github.com/srodriguez-lefebre/here/actions/runs/46039585947/artifacts/15219935874)

| Artifact | SHA-256 |
|---|---|
| `build-provenance.json` | `2895e6c118634dccc12a5e0449716360ae80a9f7ad86b3171f83139daae0331b` |
| `bundle-inventory.json` | `81a0a4de89adef0b9fb12811eefe29bca5d2989f7c3b0fe57005c800afa7464c` |
| `compiler-provenance.json` | `b6332898d505c6d341c8dc07243d4a8a4c8d12709c8a55ab5dca4366e7e5b71e` |
| `here-0.4.0-py3-none-any.whl` | `721e8e55e2d63e46d3e56a7e23c12d05699623a41d6178210591d962cf11f4f5` |
| `here-0.4.0-windows-x64-setup.exe` | `a8eaa4ffb948e7ee1d5cd0741214b961ca2f42dcc0bc844f6dd049cfe9a09fca` |
| `here-0.4.0-windows-x64.zip` | `db7a943c547630cf91438f5dabc4e37ac9d151a839ee2b8452c58fc6e0100a45` |
| `SHA256SUMS.txt` | `34cbbece530df5ac4a62b1515f935308de8ec510b231f594a1940694c3c34945` |

Receipts are in `package-46039585947-verified.json` and
`package-46039585947-playback-equivalence.json` under the M3 evidence directory.

## 2026-11-27 — M3 B merged and 0.4.0 closed

[PR #30](https://github.com/srodriguez-lefebre/here/pull/30) merged into
`main` as `7239ba64e03e7e3230b36b5d8d952cefbbe54e47` at 14:21 Montevideo.
Independent reviewer `m5_portability_package_io_review_sol` approved
source `d29f83a1c7f69caa3261bb7ddab579a75d4bc4b9`. Copilot was omitted
under ruling 64. Windows CI passed 1,720 cases with 105 skips and two
warnings in 633.87 seconds. The verified distribution job also passed
on the same SHA. Root ran
`gh pr merge 30 --merge --admin --match-head-commit d29f83a1c7f69caa3261bb7ddab579a75d4bc4b9`
and verified the exact reviewed second parent and equal merge tree.
[Windows CI 46039586001](https://github.com/srodriguez-lefebre/here/actions/runs/46039586001)
[Windows package 46039585947](https://github.com/srodriguez-lefebre/here/actions/runs/46039585947)

M3 is closed at 0.4.0. CI and package verification are level 2. The
four-marker real seek run remains level 3 on `912f63f` under ruling 78.
M4 A consumes the accepted search, citation and guarded read contracts.

## 2026-11-27 — M4 A contract merged

[PR #31](https://github.com/srodriguez-lefebre/here/pull/31) merged into
`main` at `5792a080544688e7d7da59056128748c28f276b7` at 14:33 Montevideo.
Independent reviewer `m5_portability_package_io_review_sol` approved exact
head `f900d1101bc2004fa66aa799e12663810d62e7da`. Copilot was omitted under
ruling 64. Both Windows gates succeeded on that head. The suite passed
1,720 tests with 105 skips and two warnings in 520.46 seconds. Level 2.
[Windows CI 46041541216](https://github.com/srodriguez-lefebre/here/actions/runs/46041541216)
[Windows package 46041541205](https://github.com/srodriguez-lefebre/here/actions/runs/46041541205)

Root used `gh pr merge 31 --merge --admin --match-head-commit f900d1101bc2004fa66aa799e12663810d62e7da`
and verified the reviewed second parent and unchanged merge tree.
The first implementation work is independent T1 RED on this base.
The separate M5 B chat continues the authorized pre-claims integration.

## 2026-11-30 — M5 B preflight verified and audio review pending

Level 2. `m5-b-r50-green-baf2000` passed five cases in 18.71 seconds on
`baf2000bd9eb99b46c3213e51208d47f3147020f`, preserving existing import
write behavior. Root fast-forwarded `codex/m5-b-post-m3-integration` to
that commit. `m5-b-audio-authority-red-67e93bb` recorded one passing
control and three expected failures in 13.16 seconds. Both receipts are
in `C:/Users/savar/.codex/evidence/here/m5-b-windows-foci-20261130/`.

A separate static review of candidate `945d54e` found a mixed-history
compatibility regression. The automated cybersecurity filter interrupted
the chat while the compatibility correction was under way. The branch
and partial local edit are retained. Audio verification and the M5 B
claims handoff remain open.

## 2026-11-30 — M4 A local evidence through T2 and T3 RED

Partial level 2. Independent static review approved T1 at
`429c88be3c34741873505a1a9f3dbd4c31189458` and T2 at
`a06ce017d9c584559b78e0bf1e935581424c7ad8`. The exact Windows foci
passed 311 and 68 cases respectively. The T1 full run failed. Its
four deadline cases passed targeted replay at the original thresholds.
The initial exact T2 full run was interrupted, and its replacement
`t2-full-resumed-02` was awaiting an exit receipt and JUnit at this
checkpoint. T3 has a causal RED on
`072fbda4aec4750687689320b92eff153fc3acf2`, with the R19 smoke skipped.
[Acceptance runs and receipts](ACCEPTANCE.md#checkpoint-local-de-m4-a--2026-11-30)

Group implementation at level 1 awaits a green full suite on the
integrated source. T3 synthetic verification, integrated review,
exact-head Windows CI and guarded merge remain pending. Level 3 awaits
the real provider smoke. Ruling 5 leaves the two-hour run omitted.

## 2026-11-30 — M4 A T2 full suite passed locally

Level 1 for exact T2 source `a06ce017d9c584559b78e0bf1e935581424c7ad8`.
The Windows replacement run `t2-full-resumed-02` exited 0 with 1,772
passed, 121 skips and two warnings in 868.14 seconds. The JUnit and
both logs match the exit receipt hashes. The focused synthetic runs
remain partial level 2 evidence. The earlier T1 full failure and
interrupted T2 run remain on record.
[Acceptance runs and receipts](ACCEPTANCE.md#checkpoint-local-de-m4-a--2026-11-30)

Independent review approved the integrated T3 candidate
`46d740be60ac964ac4c342c4ec54a531ca422de0`. Its automated verification
is still in progress. The integrated full suite, exact-head Windows CI,
real provider smoke and guarded merge remain pending. The two-hour run
remains omitted under ruling 5.

## 2026-11-30 — M4 A group review findings and M5 B mixed playback RED

Partial level 2. On `46d740be60ac964ac4c342c4ec54a531ca422de0`,
the T3 focus passed 104 tests and skipped the R19 smoke. The full run
was superseded at 10% during the group review, with exit −1 and no
JUnit. Reviewer `m4_grounded_group_review_sol` requested changes for
one P1 and two P2 findings.

For P1 the service must use a fresh R50 view before the first provider
call, before any repair call and before publication. It releases the
view during transport. This clarifies the existing privacy boundary.
Four causal tests failed on `32714be7ebb7e02a2d555f44212acac6f2bf0a34`.
The correction at `ae5151ec20d6fccb293948986fbc6de19ff31394` passed all
38 focused tests and received independent static approval. The P2 RED
at `550d219d1ae0c49673b8602643e012045880960d` yielded four expected
failures and three passing controls for the extraction defaults in
ruling 81.

The integrated full suite and review, real provider smoke, exact-head
Windows CI and guarded merge remain pending. The two-hour run remains
omitted under ruling 5.

M5 B mixed-playback RED at `37e1fa7ba8f090aa3b8ed1126184a71dc79e60af`
recorded one causal failure and one passing control. After text-only
import the new native revision's citation returned `missing`.
Claim-level and product verification remain open.
[Acceptance runs and receipts](ACCEPTANCE.md#seguimiento-de-revisión-de-m4-a-y-red-de-m5-b--2026-11-30)

## 2026-11-30 — M4 A integrated focus and exact-source review approved

Partial level 2. The synthetic Windows run `t3-final-focus-81846b4`
passed 115 tests and skipped the opt-in R19 smoke in 8.50 seconds on
`81846b4c085678a7cf18407779b701980536cc04`. JUnit and both logs match
the exit receipt hashes. `m4_grounded_group_review_sol` independently
approved that exact source with all three group findings addressed.

The exact-source full suite is running. The real provider smoke,
hosted Windows CI and guarded merge remain pending.
[Acceptance runs and receipts](ACCEPTANCE.md#seguimiento-de-revisión-de-m4-a-y-red-de-m5-b--2026-11-30)

## 2026-11-30 — M4 A integrated full suite passed locally

Level 1 for integrated source `81846b4c085678a7cf18407779b701980536cc04`.
The local Windows run `t3-final-full-81846b4` exited 0 with 1,819
passed, 122 skips and two warnings in 747.29 seconds. JUnit and both
logs match the exit receipt hashes. The synthetic focus remains
partial level 2 evidence.

Hosted Windows CI and packaging on the exact head, the real R19
provider smoke and the guarded merge remain pending.
[Acceptance runs and receipts](ACCEPTANCE.md#seguimiento-de-revisión-de-m4-a-y-red-de-m5-b--2026-11-30)

## 2026-11-30 — M4 A real provider smoke passed

Level 3 for the real Responses structured-output smoke with verified
literal evidence on `81846b4c085678a7cf18407779b701980536cc04`.
The single opt-in R19 run on 2026-11-30 UTC passed setup, call and
teardown with exit 0 using synthetic text and `gpt-6-luna`. The
provider reported 542 input tokens, 60 output tokens and 602 total.

The exact local suite supplies level 1 and the synthetic focus
supplies partial level 2. Hosted Windows CI, packaging on the exact
head and the guarded merge remain pending.
[Acceptance runs and receipt](ACCEPTANCE.md#seguimiento-de-revisión-de-m4-a-y-red-de-m5-b--2026-11-30)

## 2026-11-30 — M5 B mixed playback focused compatibility passed

Level 2 for two ordinary synthetic compatibility cases on exact source
`750e7bb1ff75dd368fb967c4a3ee1afef721c58a`. The focus covers reuse of
imported WAV and playback of a native WAV created after text-only
import. The receipt exited 0. JUnit recorded two passes in 3.592
seconds with zero failures, errors or skips. The tree matches Git and
the result agrees with stdout. The receipt supplies paths without hashes.
The other acceptance rows and claim verification remain pending.
[Acceptance runs and receipts](ACCEPTANCE.md#seguimiento-de-revisión-de-m4-a-y-red-de-m5-b--2026-11-30)

## 2026-11-30 — M4 A synthetic three-meeting provider acceptance

Level 2 for criterion 1's mocked provider path and criterion 2's source
resolution. The external synthetic run
`t3-three-meeting-provider-acceptance-retry` passed on
`81846b4c085678a7cf18407779b701980536cc04` in 3.69 seconds. One mock
POST produced citations to two of three eligible meetings. The real
`MemoryService` resolved both to exact evidence and preserved measured
zero and absent timing. The approved script, prior receipt and retry
artifacts match the retry receipt hashes. The original run exited 4
during collection after Windows path parsing.

The exact level 1 suite and level 3 R19 result remain on record.
Hosted Windows CI, packaging and guarded merge remain pending.
[Acceptance runs and receipts](ACCEPTANCE.md#seguimiento-de-revisión-de-m4-a-y-red-de-m5-b--2026-11-30)

## 2026-11-30 — M4 A grounded core merged

PR #32 merged at 16:34:55 UTC as
`a62619087e6e02d736c277b7f782772fbd4bfc07`. Independent reviewer
`m4_grounded_group_review_sol` approved exact head
`c4ce3b227dd16adf701c4a3b9f32bd25fff1a95e`. Copilot was omitted
under ruling 64. Both hosted Windows gates passed on that head.
Root ran
`gh pr merge 32 --merge --admin --match-head-commit c4ce3b227dd16adf701c4a3b9f32bd25fff1a95e`.
The reviewed head is the merge's second parent and shares its tree.
[PR #32](https://github.com/srodriguez-lefebre/here/pull/32) ·
[Windows CI 46461413383](https://github.com/srodriguez-lefebre/here/actions/runs/46461413383) ·
[Windows package 46461413282](https://github.com/srodriguez-lefebre/here/actions/runs/46461413282)

Level 1 comes from the integrated local suite recorded above. Hosted
synthetic CI and packaging supply level 2. GitHub reports upload
`15398324323` as `here-0.4.0-windows-x64` with SHA-256 digest
`4713d34f417de23c8955102c20571df426b09a5f92d45cbde3aae50771e6e2ac`
for the uploaded archive. The inner installer hash and clean-machine
acceptance are separate checks. Level 3 remains scoped to the R19 smoke
recorded in ACCEPTANCE.md. M4 B and the 0.5.0 version bump remain pending.
[Verified upload](https://github.com/srodriguez-lefebre/here/actions/runs/46461413282/artifacts/15398324323)

## 2026-11-30 — M4 B contract merged

Docs-only PR #33 merged at 16:39:40 UTC as
`298cc4b7ee88fc32573a26a87924dabbe40813cf`, the implementation base
for M4 B. Independent reviewer `m4_product_contract_review_sol`
approved exact head `cdeac7e2839217650e0d7c87c75371993bf307b7`.
Copilot was omitted under ruling 64. The two hosted Windows gates
passed on that head and supply synthetic level 2 evidence.
Root ran
`gh pr merge 33 --merge --admin --match-head-commit cdeac7e2839217650e0d7c87c75371993bf307b7`.
Git confirms that the reviewed head is the second parent. Against
the first parent, the merge changes only the M4 B specification and
plan.
[PR #33](https://github.com/srodriguez-lefebre/here/pull/33) ·
[Windows CI 46462020369](https://github.com/srodriguez-lefebre/here/actions/runs/46462020369) ·
[Windows package 46462020238](https://github.com/srodriguez-lefebre/here/actions/runs/46462020238)

GitHub reports artifact `15399217130` as `here-0.4.0-windows-x64`
with upload digest
`sha256:b26144b25624a5b19f18d928d7935eb230ab04eff252cdc0eb99abdc626db9d0`.
[Verified upload metadata](https://github.com/srodriguez-lefebre/here/actions/runs/46462020238/artifacts/15399217130)

## 2026-11-30 — M4 B T4 Windows validation

The isolated T4 validation candidate `6e102aabb4bc2a0455b2060c33f405b2dc4eb2d2`
has identical T4 source and test blobs to integrated
`7adffb3af17d4f114faebedbb189963210b10d59`. Independent reviewer
`m4_t4_review_sol` approved that exact integration.

The local Windows full suite passed 1,852 cases with 122 skips, zero
failures, zero errors and five warnings in 775.20 s (level 1). The
synthetic focus on the same candidate passed 118 cases with one
symlink-privilege skip in 153.12 s (level 2). The RED on `1148eb9`
recorded 31 causal failures and zero errors. The commit-cutover RED
on `c188d5a` recorded two causal failures.

Receipts in `C:/Users/savar/.codex/evidence/here/m4-product-20261130/`:
`t4-final-focus-6e102aa.xml`, `t4-full-6e102aa.xml`,
`t4-full-6e102aa.log`, `t4-full-6e102aa.exit.txt`,
`t4-final-red-1148eb9.xml` and `t4-cancel-cutover-red-c188d5a.xml`.
T5 and subsequent cross-group presentation changes are outside this
T4 full suite. The recorded R19 provider certification applies to M4 A.

## 2026-11-30 — M4 B T5 focused Windows validation

Independent reviewers `m4_t5_review_sol` and
`m4_product_contract_review_sol` approved integrated source
`e15b144b061ad2fa56c910fe229ac3fd1ef06daf`. On that exact head, the
transverse GREEN passed 13 cases without skips or failures in 21.04 s
wall time. The broader product focus passed 259 cases, skipped one for
symlink privilege and reported zero failures in 87.63 s wall time. Both
are synthetic level 2 evidence.

The initial transverse RED on `2d097ca` reported 13 failures, four
involving fixture issues. The repaired RED on `fd757d5` recorded two
causal failures and two passing controls.

Receipts in `C:/Users/savar/.codex/evidence/here/m4-product-20261130/`:
`t5-transverse-green-e15b144.xml`, `m4-product-focus-e15b144.xml`,
`t5-transverse-red-2d097ca.xml` and
`t5-transverse-repaired-red-fd757d5.xml`.

## 2026-11-30 — M4 B integrated Windows suite

Exact source `e15b144b061ad2fa56c910fe229ac3fd1ef06daf` passed the
local Windows x64 suite on Python 3.13.15 with Qt offscreen and a
synthetic key. Exit 0, 1,886 passed, 122 skipped, zero failures, zero
errors and five warnings in 755.92 s (level 1). Receipts in
`C:/Users/savar/.codex/evidence/here/m4-product-20261130/` are
`m4-product-full-e15b144.log`, `m4-product-full-e15b144.xml`
and `m4-product-full-e15b144.exit.txt`. Root retains the 0.5.0 version
bump, final-source R19 run, packaging and exact-head hosted checks.

## 2026-11-30 — M4 B 0.5.0 candidate and final-source R19 smoke

On `688a49cb5816faa76315d60693c972bca5e02d87`, the offline lock check
resolved 59 packages and the offline sync passed with pinned Python
3.13.15. Editable metadata confirmed `here==0.5.0` from that checkout.

Level 3 for the real Responses structured-output smoke with verified
literal evidence on that source. The 2026-11-30 UTC R19 run passed
setup, call and teardown with exit 0. It used synthetic text and
`gpt-6-luna`. The provider reported 542 input tokens, 60 output tokens
and 602 total. The smoke receipt matches the recorded SHA-256.

The local level 1 suite had 1,886 passes and 122 skips on `e15b144`.
The separate `0709cbe` type follow-up retains 104 focused passes and
117 mypy diagnostics in both baseline and candidate, with the same
diagnostic multiset. Exact-head hosted Windows CI, packaging and
guarded merge remain pending.
[Acceptance evidence](ACCEPTANCE.md#candidato-050-y-smoke-real-r19)

## 2026-11-30 — M4 B merged and M4 closed at 0.5.0

PR #34 merged at 18:00:40 UTC (15:00:40 Montevideo) as
`ad110ccf8424bce9fceca25b518ab3388c738999`. Independent reviewer
`m4_product_contract_review_sol` approved exact head
`d852d967c1ea18a9f901751b55329181a2691b29`. Copilot was omitted under
ruling 64. Root ran
`gh pr merge 34 --merge --admin --match-head-commit d852d967c1ea18a9f901751b55329181a2691b29`.
Git confirms that the reviewed head is the second parent and shares
the merge tree.
[PR #34](https://github.com/srodriguez-lefebre/here/pull/34)

Level 1 local evidence remains pinned to `e15b144`. Level 2 hosted
Windows CI on the reviewed head passed 1,902 tests with 106 skips and
two warnings in 823.38 s. `uv build` produced the 0.5.0 wheel and sdist.
The Windows package run passed and uploaded `here-0.5.0-windows-x64`
as artifact `15405767152`, with archive digest
`sha256:51cc3576ad6b1ec0490e6dfc4ef5b2d864bd33bb1207b57df210a54d59637459`.
Clean-machine installation acceptance remains a separate M5 C gate.
[Windows CI 46476864478](https://github.com/srodriguez-lefebre/here/actions/runs/46476864478) ·
[Windows package 46476864901](https://github.com/srodriguez-lefebre/here/actions/runs/46476864901/artifacts/15405767152)

Level 3 remains scoped to the real R19 provider smoke with synthetic
text on `688a49cb5816faa76315d60693c972bca5e02d87`. The two-hour run
remains omitted under ruling 5.
[Acceptance audit](ACCEPTANCE.md#cierre-de-m4--050--2026-11-30)

## 2026-11-30 — M5 A and B contracts merged

Docs-only PR #35 merged at 18:21:43 UTC as
`b5e95dadd8bd97404e222bfe8eb8bf67035f9fe0`. Independent reviewers
`m4_product_contract_review_sol` (M4 closure and M5 A) and
`m5_portability_claim_contract_review_sol` (M5 B) approved exact head
`69ed682f251ded8b8bd6787d889f11398a31aaeb`. Copilot was omitted under
ruling 64. Root ran
`gh pr merge 35 --merge --admin --match-head-commit 69ed682f251ded8b8bd6787d889f11398a31aaeb`.
The reviewed head is the second parent and shares the merge tree.
[PR #35](https://github.com/srodriguez-lefebre/here/pull/35)

On that head, Windows CI passed 1,902 tests with 106 skips and two
warnings in 677.87 s. `uv build` produced the 0.5.0 wheel and sdist.
The Windows package run passed and uploaded `here-0.5.0-windows-x64`
as artifact `15406074356` with archive digest
`sha256:03ae79647cc5a689d1f025f45e159b9e386e81041e619049f7794e9b6d72564e`.
Both runs supply synthetic level 2 evidence for the 0.5.0 source at
the documentation checkpoint. M5 implementation and certification
remain separate milestones in the delivery record.
[Windows CI 46480926424](https://github.com/srodriguez-lefebre/here/actions/runs/46480926424) ·
[Windows package 46480926409](https://github.com/srodriguez-lefebre/here/actions/runs/46480926409/artifacts/15406074356)

## 2026-11-30 — M5 A T1 local log and diagnostics checkpoint

Synthetic Windows receipts are under `m5-settings-20261130-01` in the local
Here evidence directory. This checkpoint covers the redacted product log,
the diagnostic preview and ZIP writer, and startup wiring for the GUI, CLI
and standalone `record`. The wiring runs after each entrypoint's applicable
helper or smoke dispatch and keeps deliberate CLI output separate.

| Receipt | Recorded result |
| --- | --- |
| `t1-redaction-red-96711d9` | Four failures because the log and diagnostics modules were absent. |
| `t1-log-integration-baseline-c069fbc` | Three log tests passed. Three entrypoints failed to log under the selected root. The diagnostic fixture also failed on its raw JSON encoding assertion. |
| `t1-log-integration-green` | Eight passed after the fixture and entrypoint wiring were corrected, on `94eea87`, tree `929f811dbb681299f8b809e8c97305014b165340`. |
| `t1-log-review-red-63dd238` | Four failures reproduced the review findings on shared write and rotation ownership, startup with an unavailable log directory, and oversized retained logs, plus loss of CLI result output. |
| `t1-log-review-green-8932787` | 69 passed in 27.94 s, with zero failures, errors or skips. |
| `t1-log-followup-red-5a40f70` | Two failures reproduced the recheck findings. Startup lease contention disabled later logging, and a CLI error lost its safe stderr message. |
| `t1-log-followup-green-3168458` | 71 passed in 23.00 s, with zero failures, errors or skips, on tree `bc8258cd9c3c06f2a47d97cc7703fcdc2103e2df`. |

Independent reviewer `m4_product_contract_review_sol` approved the slice on
`31684586f3ba7808bd0384a0df1103f3c616d5fc` after the follow-up fixes.
This is scoped level 1 and local synthetic evidence. The Qt diagnostic action
and end-to-end privacy canary, integrated Windows CI and level 3 certification
remain pending.

## 2026-11-30 — M5 A T1 first-run dialog checkpoint

The standalone Qt dialog has local synthetic offscreen evidence for
plain-text paths, keyboard access to Continue, credential availability,
and the distinction between local storage and provider transmission.
Receipts are under `m5-settings-20261130-01` in the local Here evidence
directory.

| Receipt | Recorded result |
| --- | --- |
| `t1-first-run-red-e97c773` | Three failures because the first-run module was absent. |
| `t1-first-run-green` | Three passed in 3.71 s on `46e6654`. |
| `t1-first-run-disclosure-red-a249ef2` | The new disclosure check failed and three controls passed. |
| `t1-first-run-disclosure-green` | Three passed and the disclosure check still failed because its regex did not match the accented wording in the revised copy. |
| `t1-first-run-disclosure-green-final` | Four passed in 9.31 s on tree `2a2dfea85b68bc36ebc87da873273981dbcb3e69`. |

Independent reviewer `m4_product_contract_review_sol` identified that the
initial copy omitted that **Nueva grabación** starts sending audio to OpenAI
during capture. The reviewer approved the corrected component at
`046deeba0ebb6f1aff7a34e3ce26acfc3b3e7eb9`. Production Qt wiring to the
R86 preferences and integrated M5 acceptance remain pending.

## 2026-11-30 — M5 A T1 integrated evidence and T2 startup helper

The preceding log and first-run entries preserve the component history.
[ACCEPTANCE.md](ACCEPTANCE.md#checkpoint-de-m5-a-t1--arranque-y-preferencias--2026-11-30)
records the subsequent production Qt wiring, startup admission, relocation
and local deletion coverage. The T1 evidence checkpoint is `d351f98`.

- **Level 2, integrated T1 focus.** `t1-settings-integrated-gate-88255ce`
  passed 241 cases with one skip for directory symlink privileges and zero
  failures or errors in 172.894 s of JUnit time. The tested commit is
  `88255ce4ce2fb5e9e78b9808ca96b65d18839189`, tree
  `1512eacd7fc5058bd7e3e27988d6076d380a167d`.
- **Level 2, isolated T2 helper.** `t2-windows-startup-green-a4614fc`
  passed 2/2 in 0.71 s using simulated `winreg` on
  `a4614fc79fe0b995c95ff4c86752596b1d8d74f0`.
  `m4_product_contract_review_sol` gave static GO on that source.
  The detailed receipt scope is recorded in `0ade4d5`.

Both receipts are under `m5-settings-20261130-01` in the local Here
evidence directory. Criterion 5 still requires the full privacy canary
with M5 B portable exports. Criterion 9 still requires Settings and
entrypoint wiring and Windows package verification. Criterion 13 still
requires the cross-group canary with the verified portability and backup
inventory, including all registered retained copies. T2 and the group's
exact-head review, Windows CI and package gates remain open. Hardware
and clean-machine certification remain pending. The two-hour run
remains omitted under R5.

## 2026-11-30 — M5 A R94 and R96 dotenv startup evidence

The local Windows source runs under `m5-settings-20261130-01` used
simulated frozen flags. Times below are from JUnit.

| Receipt | Source | Result |
| --- | --- | --- |
| `m5-a-r94-red-first` | `5e41e2f` | Eight failures and three passes in 8.609 s. |
| `m5-a-r94-red-history` | `b5f7693` | One failure and one pass in 7.049 s. The passing control represented the previous policy. |
| `m5-a-r96-red` | `dae53e0` | Seven failures and one pass in 4.658 s. |
| `m5-a-r94-r96-green-558dae0` | `558dae06fd58723b89f77ee80840a7567c42a3a1` | 58 passes in 21.935 s, with zero failures, errors or skips. |

The GREEN is scoped level 2 evidence for source selection across the
development-to-frozen boundary, including legacy references with and without
verifiable provenance. Installer, real provider and hardware checks remain
outside this evidence. The full group suite remains pending.

Independent reviewer `m5_settings_group_review_sol` gave GO on
`558dae06fd58723b89f77ee80840a7567c42a3a1`, tree
`565e27348210897e9c6ac2492f7c3447345e95de`, after inspecting the source
and JUnit receipts. The review reused the recorded runs.

## M5 A — Second group review and recovered native originals

The second review examined integrated source `76bcb04`. Its five
previously accepted corrections retain scoped local level 2 evidence:
the UNC and known sync-location warning (`9079a9e`, 9 passes after the
fixture alignment), the CLI diagnostic boundary (`2328acc`, 23 passes),
effective intelligence mode and provider consent (`2e9077d`, 9 focused
and 14 regression passes), R94/R96 dotenv selection (see the preceding
58-pass checkpoint), and R95 verified native originals (`e4f4e83`,
54 passes and one directory symlink skip). The detailed RED and GREEN
receipts for those slices are indexed in [ACCEPTANCE.md](ACCEPTANCE.md).

The review left two recovery paths open under R95: an interrupted native
capture whose catalog reservation was blocked by a busy database, and one
whose reservation had succeeded. Both need to prove custody of the
recovered originals through transcription and confirmed deletion, with
imported and external controls preserved.

The first fixture attempt, `t1-r95-recovered-originals-red-bc1b6d3` in
`m5-settings-20261130-01`, ended with two setup errors in 2.95 s
(pytest summary). The seed-session import returned `rejected` where the
shared fixture expected `inserted`. Neither recovery case reached the
assertion, so causal RED and GREEN evidence for these paths are pending.
Full local verification, exact-head group review and hosted CI and package
gates remain pending. Installed and hardware certification retain their
separate scope.

### R95 follow-up — Retry and capture recovery

The [R95 acceptance record](ACCEPTANCE.md#r95--reintento-nativo-y-recuperación-tras-contención-del-catálogo)
indexes the causal retry and recovery REDs and the separate GREEN focuses:
56 passes on `c431b02` and 26 on `a3ea9c3`. The integrated
`t1-r95-joined-recovery-green-793ddb2` receipt records 45 passes, one
directory symlink skip and zero failures or errors in 225.098 s (JUnit)
on `793ddb2690d83525197f11d4451f1e2134f4372b`. This is scoped local
level 2 evidence.

The integrated review requested a further case for a device failure
during audio startup before the constructor returns a handle. Chat D
is working on it. The full criterion 13 canary still depends on M5 B;
the full suite, hosted gates and M5 C certification retain their own
evidence requirements.

### R95 follow-up — Device failure before a capture handle is returned

The [acceptance record](ACCEPTANCE.md#r95--fallo-de-dispositivo-durante-el-arranque-de-captura)
ties the requested startup case to two causal failures and two passing
controls on `b8c7395`, then 18/18 with a scoped review GO on `e395b30`.
The integrated commit `da38ca0` has identical `src/` and `tests/`.
The Windows focus is local level 2 evidence. Full verification and group
review are pending, along with hosted gates and certification.

## M5 A — Integrated suite with Qt exit failures

The [acceptance record](ACCEPTANCE.md#m5-a--suite-integrada-y-fallos-qt-dependientes-del-orden)
records the full Windows run on `38a987f`, with 2,118 passes, two
Qt cutover exit failures, 121 skips and zero errors. Both non-editable
0.5.0 wheel entrypoint smokes passed locally. The two cutover cases
passed in a fresh run and failed after the prior terminal-and-completion
exit case in the ordered focus. Both moves activated their destination.
Diagnosis and group level 1 remain pending. Hosted Windows gates and
release certification retain their separate scope.

### M5 A follow-up — Qt exit diagnosis and atomic settings replacement

The instrumented exit RED on `ec9c080` observed that the application
dispatched exit after both cutovers while the shared Qt method was
shadowed by a prior test spy. `3581972` restored the test spies. Its
initial 47-case focus still had one failure before destination activation.
The instrumented rerun passed all 47 cases and seven individual moves
completed. The earlier activation failure remains undiagnosed.

The separate `d042b7a` RED reproduced a real Windows access denial
during public settings operations and an inherited Qt `exec` spy issue.
R98 records the bounded replacement decision. The detailed receipts
are indexed in [ACCEPTANCE.md](ACCEPTANCE.md). Verification of the
proposed fixes was completed in the scoped Windows follow-up below.
Group level 1 and hosted gates remain pending.

The initial replacement and Qt focus on `47e9eaf` passed 10/10 in
8.755 s of JUnit time. Independent review found a cancellation gap:
`1801363` returned completed after a real denial and a cancellation
request. `4b43349` rechecks cancellation before every publication
attempt. It received independent code GO and passed 94 cases with one
directory symlink skip in 47.868 s of JUnit time. See [ACCEPTANCE.md](ACCEPTANCE.md)
for the level 2 receipts.

## M5 A — PR #36 local suite and hosted Windows failures

[PR #36](https://github.com/srodriguez-lefebre/here/pull/36) was independently
approved at `8387ea77070f6a8c8b65c1ff9416b85d9e16f005`, tree
`7653abc6dcca723305351809a71ab2041d72f059`. Copilot was omitted
under ruling 64.

**Level 1.** The local Windows suite `m5-a-full-8387ea7-01` on that
head passed 2,123 tests with 121 skips and zero failures or errors
in 1,030.822 s of JUnit time. Both non-editable 0.5.0 wheel entrypoint
smokes passed. Ruff and its format check passed across the 79 changed
Python files, and mypy added zero diagnostics relative to `b5e95da`.
The local receipt, JUnit checksum and log are indexed in the
[acceptance record](ACCEPTANCE.md#m5-a--suite-local-y-gates-hospedados-de-pr-36).

**Level 2.** The hosted Windows gates failed on the same exact head.
[CI 46552462176, Tests (windows-latest, Python 3.13), job 142319054404](https://github.com/srodriguez-lefebre/here/actions/runs/46552462176/job/142319054404)
ran 2,137 passes, 106 skips and one failure in 664.34 s. The alias
case of `test_unsafe_destination_is_rejected_before_staging` returned
`failed` where `blocked` was expected.
[Windows package 46552462154, Locked Windows bundle and installer, job 142319053949](https://github.com/srodriguez-lefebre/here/actions/runs/46552462154/job/142319053949)
failed the stable-AppId installation check at `scripts/smoke_windows.ps1:145`.
The installed inventory, Start shortcut launch and refusal to replace the
active application had passed, along with the build, shipped SQLite checks
and Qt Multimedia audit. The smoke failed to confirm idle GUI exit with
`CloseMainWindow()` and a 10 s exit bound. The condition short-circuits if
`CloseMainWindow()` returns false, and the receipt leaves it undetermined
whether the exit wait was reached.
The [uploaded artifact 15442730343](https://github.com/srodriguez-lefebre/here/actions/runs/46552462154/artifacts/15442730343)
is retained for diagnosis of the failed workflow. Its SHA-256 digest is
`73a5c4ce1e97562a10d947e1e3d632ce8fb373b1e77d792abd24ba182ed05bbd`.
Both gates remain open for a corrected head and exact-head review.

**Level 3.** Clean Windows installation and upgrade over the real 0.2.0
installation remain open for M5 C. The two-hour test remains
**omitida por ruling 5**.

### M5 A follow-up — Local reproduction of the hosted failures

[The acceptance record](ACCEPTANCE.md#m5-a--reproducciones-locales-de-los-fallos-hospedados)
indexes the scoped Windows level 2 receipts. The destination RED on
`661ed74763b9c4eae84d649c551deedf5795beed` reproduced the
`failed` versus `blocked` mismatch with one causal failure, three passes
and one symlink skip in 16.55 s of pytest. The existing validator rejects
`FILE_ATTRIBUTE_REPARSE_POINT` before normalization or admission.
`58d9bf61f4b86cf6c3926ecde3858725bac2ec4c` classifies the specific typed
destination rejection at first validation and at both rechecks. Independent
reviewer `m5_a_hosted_independent_sol` gave GO on that commit. Its first
focus with the longer temporary prefix recorded eight passes, one skip
and 14 failures. The same source with only the temporary prefix shortened
recorded 22 passes and one symlink skip in 31.85 s of pytest.

The isolated-settings RED on `213e46b5bb026495cf788c78a777e051ca7ddf54`
recorded one failure in 3.54 s of pytest and showed that the caller's fixed
preferences could reach the child process. `portable-modal-vs-idle.json`
records a local test of the exact portable package from artifact
`15442730343`. With the fixed JSON absent, first run was visible, the
main window was disabled and `CloseMainWindow()` returned false. With
isolated seeded preferences, the main window was enabled, the close
request returned true and exit code 0 arrived within 10 s. Cleanup left
zero residual processes. The hosted receipt leaves the branch and timing
of its failure undetermined. The idle-exit candidate and exact integrated
head still require their verification.

### M5 A follow-up — Scoped idle-exit smoke verification

The [acceptance record](ACCEPTANCE.md#m5-a--verificación-dirigida-del-smoke-de-salida-en-reposo)
indexes the local level 2 receipts. Supplemental RED
`hosted-idle-exit-red-preseed-6c96b6a` on
`6c96b6a7188abfdb6503e36c795360ea64fd3757` recorded one causal
failure in 1.53 s of pytest. `hosted-idle-exit-green-8276dcc` recorded
38 passes and three opt-in skips (two wheel and one onedir) in 17.62 s
on `8276dcc99b2856733485647ec2982a60622be1fa`, tree
`198aacc2559c9565f5d985ad1b628daf4cc88279`, with an independent
review GO from Chat A.

The smoke script uses an isolated `LOCALAPPDATA` for fixed preferences
and seeds initialized defaults with tray and login startup off. It
validates the real main window by title, records the close outcome and
exit code, retains the handle for cleanup and restores the environment.
Its portable-only run on the verified `8387ea7` executable passed,
preserved the synthetic caller canaries and left zero residual processes.
Receipts are under `m5-a-hosted-idle-exit-20261201/`, including
`portable-candidate-smoke-8276dcc`. The full suite, hosted CI and
installation smoke remain pending for the exact integrated head.
Clean-machine acceptance remains with M5 C.

## 2026-12-01 — M5 A settings and Windows runtime merged

[PR #36](https://github.com/srodriguez-lefebre/here/pull/36) merged at
2026-12-01T15:11:31Z (12:11:31 Montevideo) in
`a417059dcd5075536da431df76a8d9f3d6b03e9a`. Its second parent is the
published head `4565d628779f0d7ac879de2314087e0931ffb2a5`, and both share
tree `a976ab8b006ecbff29e783e86a76f74ea4b1b458`. Independent reviewer
`m5_a_hosted_independent_sol` gave GO on that exact head. Copilot was
omitted under ruling 64. Root used
`gh pr merge 36 --merge --admin --match-head-commit 4565d628779f0d7ac879de2314087e0931ffb2a5`.

- **Level 1.** The complete hosted Windows offscreen suite passed on the
  reviewed head with 2,140 passes and 106 skips in 666.30 s.
  [CI 46666741965, job 142710649070](https://github.com/srodriguez-lefebre/here/actions/runs/46666741965/job/142710649070)
- **Level 2.** The same CI run verifies the synthetic suite. The exact-head
  package passed stable-AppId installation, real Start shortcut launch,
  active replacement refusal, idle exit, reinstall and uninstall preserving
  a synthetic data canary, shipped SQLite v2 and Qt Multimedia checks.
  [Package 46666742024, job 142710649201](https://github.com/srodriguez-lefebre/here/actions/runs/46666742024/job/142710649201)
- The package workflow published the 0.5.0 Windows artifact with digest
  `sha256:5ea275cfc89da2bcb2322289cb2298f4bfde86329c69eb064c9947d21c57cf1c`.
  [Artifact 15498586210](https://github.com/srodriguez-lefebre/here/actions/runs/46666742024/artifacts/15498586210)
- **Local evidence on the same head.** `m5-a-full-4565d62-01` was
  interrupted at 39% during a previously passing playback case, exit
  `1073807364`, without JUnit. The reason remains undetermined. The log
  records both wheel smokes passing. The fresh exact-wheel run
  `m5-a-wheel-4565d62-01` passed 2/2 in 18.84 s, with JUnit SHA-256
  `e47ba8305ea1fe9930441564be25e5f8b420dc8eb3bf29943aec8c5d56261e0e`.
  Ruff and formatting passed on all 79 changed Python files. The smoke
  parsed in PowerShell. Mypy added zero diagnostics, with 82 errors and
  33 notes versus 84 errors and 33 notes at baseline. The comparison is in
  `t1-static-quality-88255ce/group-mypy-4565d62`.

The before/after receipts `pr36-4565d62-before-merge.json` and
`pr36-4565d62-after-merge.json` and the local logs are under
`C:/Users/savar/.codex/evidence/here/m5-settings-20261130-01`.
The earlier failures retain their original source and receipts. R99
records the isolated initialized profile for the idle smoke.

Criteria 3, 5 and 13 remain open for A+B. The B documentation handoff
must merge on the actual A merge before product integration. **Level 3**
clean Windows installation, installed first run and upgrade from the
original 0.2.0 remain with M5 C on its exact 1.0.0 candidate. The
two-hour test remains **omitida por ruling 5**.

## 2026-12-01 — M5 B portability handoff merged

The R14 documentation handoff [PR #37](https://github.com/srodriguez-lefebre/here/pull/37)
merged at 2026-12-01T15:29:45Z (12:29:45 Montevideo) in
`9f0cfd898000a278b6ceb90cbee49d70a1032362`. Its first parent is the
M5 A merge `a417059dcd5075536da431df76a8d9f3d6b03e9a`. Its second
parent is the reviewed head `e3cb5d955f79ef3519115e1831aa03e248968ad6`,
which shares tree `2bbb21a7d1a5269c503a1df33feb2e7c9926d4a6` with the
merge. Independent reviewer `m5_b_handoff_independent_sol` gave GO on
that exact head. Copilot was omitted under ruling 64.

- **Level 2, documentary handoff.** The hosted Windows suite passed
  2,140 cases and skipped 106 in 650.41 s of pytest.
  [CI 46677339433, job 142748749345](https://github.com/srodriguez-lefebre/here/actions/runs/46677339433/job/142748749345)
- The exact-head Windows package and stable-AppId installation checks
  passed. The workflow published the 0.5.0 Windows artifact with digest
  `sha256:ee3c2e9843fbd7d3f9167697e8c7301f9f8b0b7e34846320013c9999327c666e`.
  [Package 46677339320, job 142748748194](https://github.com/srodriguez-lefebre/here/actions/runs/46677339320/job/142748748194) · [Artifact 15505370909](https://github.com/srodriguez-lefebre/here/actions/runs/46677339320/artifacts/15505370909)

The before/after receipts `pr37-e3cb5d9-before-merge.json` and
`pr37-e3cb5d9-after-merge.json` are under
`C:/Users/savar/.codex/evidence/here/m5-settings-20261130-01`.
The merge completes the documentation prerequisite for M5 B integration.
The composed A+B checks, including criteria 3, 5 and 13, and the M5 B
product acceptance remain pending. Level 3 clean Windows installation,
installed first run and upgrade from the original 0.2.0 remain with M5 C
on the exact 1.0.0 candidate. The two-hour test remains **omitida por ruling 5**.


## 2026-12-01 — M5 B integrated local Windows evidence

Merge `9c351fc` composed the prepared portability product from `cf1e599`
with the M5 A handoff. `ad820c7` added the reviewed synthetic controls.
`m5_b_baseline_independent_sol` gave static GO on that exact baseline.
Compatibility passed 14/14 in 43.22 s of pytest. The privacy canary
passed and selected deletion failed when relocation blocked on absent
portable audio, for one pass and one failure in 7.01 s.

The first integrated RED on `713f69a` recorded 16 failures and two passes
in 40.69 s. The isolated diagnostic reproduced three failures in 10.23 s
and captured `FileNotFoundError` in Windows relocation copy (WinError 3)
and portable receipt publication under the long temporary prefix.
The short-prefix rerun on the same source and selectors, with existing
product defaults, gave 15 causal failures and three passes in 49.13 s.
Both CLI pinned-root controls and the occupied-destination control passed
in that rerun. The first RED and diagnostic retain their measured failures.

- T1 registered export recovery `357b2ec` received independent GO from
  `m5_b_exports_independent_sol`. The relocation and export focus passed
  25 cases in 29.25 s, with one directory-symlink privilege skip.
- T2 Qt root admission `8e31a18` received independent GO. The focused
  admission run passed 11/11 in 35.701 s of JUnit and the Qt regression
  run passed 3/3 in 4.481 s of JUnit.
- The omitted-audio relocation guard `87ab5c4` received GO and
  `test_move_preserves_omitted_audio_and_citation_evidence` passed.
  The selected-deletion canary reached reimport and failed there because
  its constructor lacked the explicit sessions root required for cleanup.
  The focus recorded one pass and one failure in 13.04 s. `be62c72`
  corrected only that fixture, integrated as `064f528`.
- `m5_b_citation_independent_sol` gave GO on `c9a4096` for audio
  provenance in the verified moved library, including R100.

**Focused level 2.** The integrated local run on
`064f528312d4f605843dc81e476a4501b511fa31` passed 27 cases and skipped
one in 77.45 s. Both integrated canaries and all four relocation,
citation and custody cases passed. Same-volume ZIP publication passed.
The cross-volume test was skipped because TEMP and TMP were on the
library's only authorized temporary volume and RUNNER_TEMP was unset.

JUnit paths below are relative to
`C:/Users/savar/.codex/evidence/here/m5-b-windows-foci-20261130/`.
The run directories also contain pytest logs. The diagnostic includes its
instrumented runner, and the other directories include execution receipts.

| JUnit path | SHA-256 |
| --- | --- |
| `m5-b-integrated-baseline-compatibility-ad820c7/pytest.xml` | `5ffea65e2eec58e761d8cf5fd161e2692b2d9f2d30c7ba683ebc9351ccc41e07` |
| `m5-b-integrated-baseline-canaries-ad820c7/pytest.xml` | `8a269d631e288a1835763e69c5763cdea4dd4f8c3cc117232a2b96aef55d722a` |
| `m5-b-ab-red-713f69a/pytest.xml` | `9bd236906b6da5de50d08d432985cade8f8e45789832986903d436550f3a4e6b` |
| `m5-b-relocation-diagnostic-713f69a/pytest.xml` | `2be2053a6cfb45d2d0e39a77fc38b32fedda2cda1c4f17cf7bb5f306c7586769` |
| `m5-b-ab-red-713f69a-short/pytest.xml` | `137cda7db2d110cb45fcdc682a23c9d93bafa8f22e3ea31d33ac0ca24d1776f7` |
| `m5-b-relocation-exports-green-357b2ec/pytest.xml` | `8e260a579604a2b173eafbb6b8507ce1fb873675b98f42153a0f85fd930bfa5d` |
| `m5-b-qt-admission-green-8e31a18-short/pytest.xml` | `97248511e547bcb0df491d1afd5d4c48650b95aa5973a6f1fffb1c91f0aee82c` |
| `m5-b-qt-admission-regressions-8e31a18-short/pytest.xml` | `c9e68b6fd03566b97153463ddd587e12ae0d90b5d0c240e252fbae6983100aec` |
| `m5-b-relocation-audio-green-87ab5c4/pytest.xml` | `597e0876dabd67de18793da3b6680375022b3bd48a212805fb146b87018b9119` |
| `m5-b-ab-green-064f528/pytest.xml` | `6de424ade2d845ee3e8d26347c6ec3a3fb3c118dd06ee25454dad4817563ec48` |

Performance timings, the full suite, the hosted second-volume run, final-head
Windows CI and packaging, and final group review and acceptance remain
pending. Level 3 clean installation, installed first run and upgrade from
the original 0.2.0 remain with M5 C. The two-hour test remains **omitida por
ruling 5**.


## 2026-12-01 — M5 B types, native timings and supplemental controls

`m5_b_citation_independent_sol` gave GO on exact source
`ba9959ff4e8fb51ef8e36076e15e8abf568fad88`. Ruff lint, format checks
and `py_compile` passed. Mypy reported 82 existing errors and 33 notes,
compared with 84 errors and 33 notes on `b5e95da`, with zero new
diagnostics. The comparison receipt is
`m5-settings-20261130-01/t1-static-quality-88255ce/m5-b-mypy-ba9959f/mypy-comparison.json`
under `C:/Users/savar/.codex/evidence/here/`.

**Focused level 2.** The local native Windows timing run on that exact
source passed both benchmarks in 41.06 s of pytest and reported two
warnings for the unregistered slow mark. Public guarded search measured
389.52534500017464 ms p95 on 1,000 meetings and 100,000 segments, with
five warmup and 40 measured searches. Qt measured a maximum heartbeat
gap of 15.6115 ms over eight completed searches with render and worker
drain. The x64 search DLL came from the audited PR #30 Windows package.
Its SHA-256 was
`1d8c95f0763b31f6a5a4bed6fd7c2f106d530ba705bd696ba2718bb81c4e0d9c`.
The exact candidate's `native/search_v2.c` matched the audited source
SHA-256 `7a860838c875bf4d25b95c98558ef465f9d5a1474b5af4f0e72d40ad28b0981b`.

Two test-only follow-ups were measured on the same product source.
`f067396` passed 4/4 in 6.28 s and verified removal of a present,
legitimate registered export temporary before the relocation copy.
`1e423de` passed 4/4 in 20.84 s and verified that after mixed-history
rebuild the user can explicitly reimport the answer with its exact
uncited dependency, preserving its exclusion from the local cache.
The controls were integrated as `681bdf8` and `c4f40d5`, respectively.

The following JUnit paths are relative to
`C:/Users/savar/.codex/evidence/here/m5-b-windows-foci-20261130/`.

| JUnit path | SHA-256 |
| --- | --- |
| `m5-b-native-timing-ba9959f.xml` | `4b5b8735e6a7fb24416a6a7a02f661750c5451fb22827a0a9d9e7da79bcc43bf` |
| `m5-b-live-export-sibling-f067396/pytest.xml` | `0f2eb7de62dcb3dc816c4b6b71a89becfe7d0a699ee0e32dab69cee676767f12` |
| `m5-b-mixed-reimport-1e423de/pytest.xml` | `e91921687a213cd72e4b3c7920088fa59e4bfbff5c1d74a21ffe883cfe75d7b8` |

The full suite, hosted second-volume run, final-head Windows CI and
packaging, and final group review and acceptance remain pending.
Level 3 stays with M5 C. The two-hour test remains **omitida por ruling 5**.


## 2026-12-01 — M5 B independent review and pre-PR regression checkpoint

The wide Windows regression on `c4f40d5` passed 75 cases in 109.02 s
of pytest. Independent reviewer `m5_b_group_independent_sol` requested
proof from the cited native revision's own receipt when it plays a
portable-owned WAV in mixed history. RED `31718e5` gave one causal
failure and three passes in 20.85 s. The native citation remained playable
with its receipt absent, while its text and timing were preserved.

Fix `12d986b` verifies the exact audio link in the cited native or
portable revision's own receipt and retains the separate check of the
WAV owner's proof. The independent reviewer gave GO on
`13db9a828b4211338c2ee6468f7e5e7c0c211d60`. Mypy on that exact source
reported 82 existing errors and 33 notes against 84 errors and 33 notes on
`b5e95da`, with zero new diagnostics.

**Focused level 2.** The longer-prefix focus on `13db9a8` gave 27 passes,
one failure and one skip in 72.40 s. All admission and citation cases
passed. The selected-deletion canary failed during portable receipt setup
at a deep temporary path, before reaching deletion. The second-volume
publication test was skipped. Fixture-only `e93e173` shortened the
canary's case directory while preserving its assertions, and the exact
canary passed in 9.71 s under the same long-prefix harness. Product
source is equivalent to `13db9a8`. The longer-prefix focus retains its
original failure.

The native timing repeat on exact `13db9a8` passed both cases in 40.57 s.
Public guarded search measured 401.304610000011 ms p95 across 40
measured searches after five warmups on 1,000 meetings and 100,000
segments. The maximum Qt heartbeat gap was 8.4857 ms.

JUnit paths are relative to
`C:/Users/savar/.codex/evidence/here/m5-b-windows-foci-20261130/`.

| JUnit path | SHA-256 |
| --- | --- |
| `m5-b-regressions-c4f40d5/pytest.xml` | `ac382e8e76e29431d0c55fd83f8a14e2caf779af3d09db53a2e7eae830f67798` |
| `m5-b-native-receipt-red-31718e5/pytest.xml` | `848e5589afce6bb8346651f024b57b40be134e17e4d8fc3cfdf8a8421abb6d07` |
| `m5-b-final-green-13db9a8/pytest.xml` | `20ffb0567a4a0f20ab89e1d9af66f6f0b2317ee452b5ea137f0953420ffd12fe` |
| `m5-b-delete-canary-e93e173/pytest.xml` | `b4720ea5ec073cf8e9012c0be1651fedc824949a18915a75f993c1b25e17aab1` |
| `m5-b-native-timing-13db9a8.xml` | `f325ae72bc0b839c54bc7c6b38580d4d830c3b39ce909df0ef77cd023432003d` |

The full suite, hosted second-volume check, final-head Windows CI and
packaging, and group acceptance remain pending. Level 3 remains with
M5 C. The two-hour test remains **omitida por ruling 5**.

## 2026-12-01 — M5 B portability product candidate

Independent reviewer `m5_b_group_independent_sol` gave GO on
`45056a4278eeeba180ea72ef332b6e334d70dbfb`, tree
`37963bdee3d29f5652ed48fe10a61481af71e0aa`, against the portability
contract accepted in PR #37. Copilot was omitted under ruling 64.
[Product PR #38](https://github.com/srodriguez-lefebre/here/pull/38)

The candidate incorporates root admission through transfer cleanup,
verified relocation and export recovery under the catalog lock, exact
local receipt checks for moved citations and mixed native/portable audio
links, and explicit R92 answer reimport. The integrated canaries for
criteria 3, 5 and 13 and their limits are recorded in the local evidence
above. Each observation retains its own source and environment.

**Level 2, Windows package.** The 0.5.0 package job succeeded on the
reviewed head. The downloaded workflow artifact matched SHA-256
`272c2f18320dfd52e9da5910abcfdd94c722977a9a2a27c48418aac876bebc29`.
The verification receipt checked six component hashes, 776 inventory
entries, 110 native tests and six frozen smokes. Qt Multimedia passed
1/1. The receipt is `hosted-package-45056a4/artifact-verification.json`
under `C:/Users/savar/.codex/evidence/here/m5-b-windows-foci-20261130/`.
[Package 46688432248, job 142788793803](https://github.com/srodriguez-lefebre/here/actions/runs/46688432248/job/142788793803) · [Artifact 15511227310](https://github.com/srodriguez-lefebre/here/actions/runs/46688432248/artifacts/15511227310)

**First Windows CI attempt.** The job on `45056a4` was canceled after
about 20 minutes. Its log records 2320 passed, 104 skipped and four
failed cases before cancellation. The suite did not finish. Both Library
and open-detail accessibility cases failed in light and dark themes in
`tests/test_ui_library.py`. Local focus `m5-b-ci-qt-red-45056a4`
reproduced all four accessible-name failures and passed the 11 tray
controls. The evidence directory above contains the hosted log
`ci-46688432348-job-142788792416.log` and the local focus receipt
`m5-b-ci-qt-red-45056a4/receipt.json`.
[CI 46688432348, job 142788792416](https://github.com/srodriguez-lefebre/here/actions/runs/46688432348/job/142788792416)

**Level 2, destination volumes.** Both
`test_portable_zip_publication_on_destination_volume` cases,
`same-volume` and `different-volume`, passed in that same hosted job on
`45056a4`. The next product head, successful CI for that head and the
merge of #38 remain pending.

M5 C still owns the R14 release handoff and level 3 clean Windows
installation, installed first run and upgrade from the original 0.2.0
on the exact 1.0.0 candidate. The two-hour test remains
**omitida por ruling 5**.

## 2026-12-01 — M5 B portability product candidate, second round

The ordered Qt probe `m5-b-ci-ui-order-45056a4` reproduced the
minimized startup stall after running the preceding suite cases and was
stopped in a controlled manner. The faulthandler trace reached the native
event loop at `src/ui/gui.py:98` from `tests/test_ui_tray.py:252`.

Commit `27668e7` assigns accessible names to the four portability
buttons. The focused run `m5-b-ci-a11y-green-27668e7` passed 28 of 28
cases in 10.39 s. Commit `f09d16a` scopes the event-loop stub to the
application factory in the login test fixture. The production event loop
and the four startup assertions are preserved.

Independent reviewer `m5_b_group_independent_sol` gave GO on the
second head `ce9f3c297198f7eb134418fc23e3466ba0c243ed`, tree
`f1c8d1fc874b74ba8c8a105fcd146444f8b63eba`. The ordered run
`m5-b-ci-ui-order-green-ce9f3c2` on that head passed 201 cases in 82.67 s,
including accessibility and all four startup variants. The one skip was
the opt-in UI heartbeat benchmark. Logs and receipts for the three local
runs are in the evidence directory above under their run names.
[Product PR #38](https://github.com/srodriguez-lefebre/here/pull/38)

Both hosted Windows gates restarted on the second head. Their results
and the merge of #38 remain pending. The first round's package and
volume receipts remain evidence for `45056a4`. Copilot remains omitted
under ruling 64. The R14 handoff and level 3 stay with M5 C, and the
two-hour test remains **omitida por ruling 5**.

### Second-round distribution and hosted gates

The exact-head 0.5.0 wheel focus `m5-b-wheel-ce9f3c2-01` on
`ce9f3c297198f7eb134418fc23e3466ba0c243ed` passed both non-editable
entrypoint smokes in 7.05 s. The wheel SHA-256 is
`2ae82173f1370e87074f14e29bafc662cdeb16f3e53c00771241edcc7cf3e584`.
The receipt and JUnit are under that run name in the evidence directory
above. This is level 2 evidence. R101 records the test fixture decision
and preserves the R99 installed app exit smoke.

The hosted Windows gates are in progress on the same head. The
gate results and merge of #38 remain pending.
[CI 46693767630](https://github.com/srodriguez-lefebre/here/actions/runs/46693767630) · [Package 46693767577](https://github.com/srodriguez-lefebre/here/actions/runs/46693767577)

### Second-round hosted results

Windows CI finished on `ce9f3c297198f7eb134418fc23e3466ba0c243ed` with
2339 passed, 106 skipped and one failed in 733.29 s. Both destination
volume cases and all four R101 minimized startup cases passed. The
failure was citation activation in portable question history,
`test_question_history_shows_imported_question_and_opens_verified_citation`
in `tests/test_ui_portable_history.py`. The local probe
`m5-b-ci-history-scale-probe-ce9f3c2` reproduced that failure at
`QT_SCALE_FACTOR=1.25` after four passing playback cases, in 5.75 s.
The log `ci-46693767630-job-142807996601.log` and the probe receipt
are in the evidence directory above.
[CI 46693767630, job 142807996601](https://github.com/srodriguez-lefebre/here/actions/runs/46693767630/job/142807996601)

**Level 2, Windows package.** The 0.5.0 package passed on the same head.
The downloaded artifact matched SHA-256
`614262d181dd6024eecb758c72964c4c172f28ef477673793e30e97be79b541f`.
The receipts verify six component hashes, 776 inventory entries,
110 native tests, one Qt Multimedia check and the AppId smoke.
The evidence directory contains both `artifact-verification.json`
and `installer-verification.json` under `hosted-package-ce9f3c2`.
[Package 46693767577, job 142807996752](https://github.com/srodriguez-lefebre/here/actions/runs/46693767577/job/142807996752) · [Artifact 15512242541](https://github.com/srodriguez-lefebre/here/actions/runs/46693767577/artifacts/15512242541)

A test-only correction is in preparation. The next exact head, its
hosted gates and the merge of #38 remain pending.

## 2026-12-01 — M5 B portability product candidate, third round

Independent reviewer `m5_b_group_independent_sol` gave GO on
`05ed02bb9679c48f8c20bbb94fbaa2c21aebfc2f`, tree
`da6d3fbda9e3e49776654bf01f3e1146de73ae42`. The change is limited to
`tests/test_ui_portable_history.py`. Under R102 the test scrolls the
enabled citation button into view, verifies focus and viewport geometry,
activates it with Space and checks the same exact citation callback.
Copilot remains omitted under ruling 64.
[Product PR #38](https://github.com/srodriguez-lefebre/here/pull/38)

The ordered baseline at `QT_SCALE_FACTOR=1.25` on `ce9f3c2` recorded
four playback passes and one citation activation failure. The isolated
history case passed at 1.25 in
`m5-b-ci-history-only-scale-red-ce9f3c2`. The ordered baseline passed all
five cases at default scale in `m5-b-ci-history-order-probe-ce9f3c2`.
On `05ed02b`, `m5-b-ci-history-scale-green-05ed02b` passed 5/5 at 1.25
in 5.91 s and `m5-b-ci-history-order-green-05ed02b` passed 5/5 at default
scale in 5.54 s. Logs and JUnit are in the evidence directory above.

The exact-head hosted Windows gates are in progress. PR merge and the
R14 handoff to M5 C remain pending. The two-hour test remains
**omitida por ruling 5**.
[CI 46697090181](https://github.com/srodriguez-lefebre/here/actions/runs/46697090181) · [Package 46697090102](https://github.com/srodriguez-lefebre/here/actions/runs/46697090102)

## 2026-12-01 — M5 B product merge and R14 handoff base

Product PR #38 merged at 14:14:44 Montevideo (17:14:44 UTC) as
`b4f07a531ba01068c4e7bececd5f87b4d18060a4`. Its second parent is the
independently reviewed exact head `05ed02bb9679c48f8c20bbb94fbaa2c21aebfc2f`.
Both have tree `da6d3fbda9e3e49776654bf01f3e1146de73ae42`.
The independent GO was from `m5_b_group_independent_sol`. Copilot was
omitted under R64.
[Product PR #38](https://github.com/srodriguez-lefebre/here/pull/38)

**Windows CI, levels 1 and 2.** The exact head passed 2340 tests with
106 skips and two warnings in 1052.83 s. Both destination volumes,
the privacy/credential and selected-deletion canaries for criteria 3,
5 and 13, all four R101 startup cases and the R102 history activation
case passed. The evidence directory above contains
`ci-46697090181-job-142819974905.log`.
[CI 46697090181, job 142819974905](https://github.com/srodriguez-lefebre/here/actions/runs/46697090181/job/142819974905)

**Level 2, Windows package.** The exact-head 0.5.0 archive matched SHA-256
`ddc05eb163afc3d78e78ec5fa048798b3c73146c330795e993319294e390d17a`.
The receipts verify six component hashes, 776 inventory entries, 110
native tests, six frozen smokes and one Qt Multimedia check. The
stable-AppId smoke passed, including Start launch, refusal to replace
the running app, R99 idle exit and data preservation after reinstall
and uninstall. See `hosted-package-05ed02b/artifact-verification.json`
and `hosted-package-05ed02b/installer-verification.json`.
[Package 46697090102, job 142819974447](https://github.com/srodriguez-lefebre/here/actions/runs/46697090102/job/142819974447) · [Artifact 15514663107](https://github.com/srodriguez-lefebre/here/actions/runs/46697090102/artifacts/15514663107)

**Level 2, exact-head performance.** `m5-b-native-timing-05ed02b`
passed both benchmarks in 38.57 s using the DLL from the audited
package. Search p95 was 365.21443 ms on 1000 meetings and 100,000
segments, with five warmups and 40 measured samples. The maximum Qt
heartbeat gap was 8.8512 ms. The SHA-256 of
`m5-b-native-timing-05ed02b.xml` is
`adab3bcc72d386b0030ba03a28db80c0c650625f84aa43f52e1111e5b23bba2b`.

**Level 2, ordered Qt regression.** The exact-head run
`m5-b-ci-ui-ordinal-green-05ed02b` passed 201 cases and skipped the opt-in
UI heartbeat benchmark in 83.00 s. The evidence directory contains the
local receipts and the pre- and post-merge records
`pr38-05ed02b-before-merge.json` and `pr38-05ed02b-after-merge.json`.

The B merge is the base for the R14 documentation handoff to C.
The exact 1.0.0 package and level 3 clean installation, installed first
run and upgrade from the real 0.2.0 remain with C. The two-hour test
remains **omitida por ruling 5**.

## 2026-12-01 — M5 C R14 documentation merge

The M5 C specification and plan merged in PR #39 at 14:41:37
Montevideo (17:41:37 UTC) as `ca318d48d06ba57a1b208e3e67ac01fc571892cf`.
Its first parent is the M5 B product merge `b4f07a5`. Its second parent
is `c03d8c46daace145a153206400dbb36c61859804`, which received GO from
`m5_c_r14_independent_sol`. Both the reviewed head and the merge have
tree `d1409df8696e89466fb0ef41f05351833e8bdc63`. Copilot was omitted
under R64. The merge is the dispatch base for T4 and T5.
[R14 PR #39](https://github.com/srodriguez-lefebre/here/pull/39)

The Windows CI on the exact documentation head completed with 2340
passes and 106 skips in 1126.62 s. Same-volume and different-volume
ZIP publication both passed. The exact-head Windows package workflow
also passed. Its 0.5.0 artifact archive digest is
`a087111e1487c332e3e8df6de04c57c6463d16f79c2fc70506c3934fe00177a9`.
[CI 46702130550, job 142838246136](https://github.com/srodriguez-lefebre/here/actions/runs/46702130550/job/142838246136) · [Package 46702130428, job 142838245878](https://github.com/srodriguez-lefebre/here/actions/runs/46702130428/job/142838245878) · [Artifact 15517179647](https://github.com/srodriguez-lefebre/here/actions/runs/46702130428/artifacts/15517179647)

The handoff receipts `pr39-c03d8c4-before-merge.json`,
`pr39-c03d8c4-after-merge.json` and
`ci-46702130550-job-142838246136.log` are in the local
`m5-release-p0-prep` evidence directory. These are R14 baseline checks.
The 1.0.0 product head and its build checkout, exact Windows gates,
artifact digests and clean-machine observations are pending. The
[acceptance matrix](ACCEPTANCE.md#m5-c--matriz-de-evidencia-para-100)
indexes measured A/B evidence and the
[release evidence scaffold](M5_RELEASE_EVIDENCE.json) lists the pending
C receipts. The two-hour run remains **omitida por ruling 5**.

## 2026-12-01 — M5 C T4/T5 RED and workflow version checkpoint

The following local Windows focuses used synthetic inputs after the
R14 handoff. They record level-2 observations for the named commits.
The RED cases establish the reported gaps before the task fixes.

| Run and checkout | Pytest result | Observation |
| --- | --- | --- |
| `m5-c-r93-app-red-348325a` · `348325aa093ad4771c24de4090c435b696c47094` | 3 failed in 12.62 s | The application boundary for confirmed whole-library deletion was absent. |
| `m5-c-r93-qt-red-c1e2390` · `c1e23906331b58338949e96b1790d6e7dcdefec2` | 3 failed in 12.43 s | Settings did not expose the **Borrar mis datos** action. |
| `m5-c-accessibility-red-c7b771d` · `c7b771dc7b55b9e5424142b5a0826e472385a010` | 4 failed and 8 passed in 3.89 s | First run and Settings lacked a visible focus change in both light and dark themes. |
| `m5-c-upgrade-red-5255bc3` · `5255bc3fd7a3f6b9fd3830f1a3f7fcffa8c818ff` | 8 failed and 1 passed in 0.78 s | The upgrade script entrypoint was absent. The independent v1 backup control passed with the current migration path. |
| `m5-c-t4-red-16fc83b` · `16fc83b4d17dc676bb40618569eb22658b701ace` | 13 failed, 9 passed and 3 skipped in 26.19 s | Version propagation, delivery metadata and notices, required smoke flags and the visible About action exposed the expected gaps. Two wheel smokes and one onedir runtime check were skipped because their artifact environments were unset. |
| `m5-c-workflow-version-green-f30e87a` · `f30e87a6c9ad5f2403842b6035845462c1dc754c` | 1 passed in 0.46 s | Root's workflow-only version correction passed the installer-path and upload-name focus. Scoped review and final CI remain pending. |

Each run has `pytest.log`, `pytest.xml` and `receipt.json` under its run
name in `C:/Users/savar/.codex/evidence/here/m5-b-windows-foci-20261130/`.

| Run | JUnit SHA-256 |
| --- | --- |
| `m5-c-r93-app-red-348325a` | `ac4786ca0db93822ec9f33f71f84087183c2f365739133afb393ad2aa3775abd` |
| `m5-c-r93-qt-red-c1e2390` | `27563e3e1582f33d43f0bbd4f12acbafa0dabe8d8d9ee955ccea06eb9c76cb53` |
| `m5-c-accessibility-red-c7b771d` | `fca7f86d0910c3757742dd400d7e11b61766ed6e29d13cee827ed50851eee41f` |
| `m5-c-upgrade-red-5255bc3` | `106f2a7f5bc63895c9e4df5a55a3431ea75c416466c5bdd122c5ff1bd107845d` |
| `m5-c-t4-red-16fc83b` | `d486e383c39d0a52a4f3d5864d950669d390023790b25220c5cb6a4175ac3792` |
| `m5-c-workflow-version-green-f30e87a` | `e1a5db211c4bde7ef9e7152db277aaf71305030421f89b71d75f09d1a4419edb` |

The T4 and T5 fixes can proceed from their RED receipts. Their GREEN
runs, the reviewed 1.0.0 candidate and its exact release gates, and
level-3 Windows acceptance remain pending. The two-hour capture remains
**omitida por ruling 5**.

## 2026-12-01 — M5 C T4 focused verification and workflow decision

The local synthetic Windows focus `m5-c-t4-green-c43e426` on
`c43e426d7fb4154209a73e5ab5574d43a473207c` passed 21 cases in 21.93 s.
The two noneditable wheel smokes and the onedir Qt Multimedia check were
skipped because the artifact prerequisites were unset. The workflow version
case was deselected here and passed separately in
`m5-c-workflow-version-green-f30e87a` on `f30e87a` (1/1 in 0.46 s).

T4 received independent static review in its delivery front.
`m5_c_r14_independent_sol` gave scoped GO on the workflow correction.
The seven T4 implementation files for build, installer, packaged probes
and About match between the focused checkout and the group checkpoint
`19f5dbcb3527c1c38289c5d7873eb8b1afc67602`. The local results provide
level-2 evidence for their respective focuses. R103 records the workflow
version and separate wheel receipt decision.

The run's `receipt.json`, `pytest.log` and `pytest.xml` are under
`m5-c-t4-green-c43e426` in the Windows evidence directory above. The
JUnit SHA-256 is
`6b0a5ed9a8b11b3763f0497b34807f4f8f4621fe251b8fc2fe54033cf2948b62`.

The preliminary manual Windows package for 0.5.0 was pending at this
checkpoint. Its evidence belongs to that workflow, with the reviewed
1.0.0 build, exact CI and package gates and level-3 certification still
pending. The two-hour capture remains **omitida por ruling 5**.
[Preliminary package 46708881414](https://github.com/srodriguez-lefebre/here/actions/runs/46708881414)

## 2026-12-01 — M5 C preliminary package and T5 focused results

**T4 preliminary Windows package, level 2.** The manual 0.5.0 workflow
passed on checkout `19f5dbcb3527c1c38289c5d7873eb8b1afc67602`. The
downloaded artifact matched SHA-256
`aa3d45f1d2656568e936226fea053a96b37298e8f980fc1283b6552b5d3594c1`.
The receipts under `m5-release-p0-prep/preliminary-package-19f5dbc/`
verify seven component hashes, 776 inventory entries, two noneditable
wheel smokes, 110 native tests, one Qt Multimedia check and six frozen
reports with FTS5 and Qt Multimedia probes. The stable-AppId lifecycle
passed. `release-additions.json` records the byte comparison of the
external and embedded notice and build provenance, the checksum manifest
hash and the separate wheel JUnit hash.
[Package 46708881414, job 142862569174](https://github.com/srodriguez-lefebre/here/actions/runs/46708881414/job/142862569174) · [Artifact 15522955307](https://github.com/srodriguez-lefebre/here/actions/runs/46708881414/artifacts/15522955307)

**T5 synthetic Windows focuses, level 2.** Each result belongs to the
checkout named by its run. Logs, JUnit and receipts are under the run
names in the Windows focus evidence directory above.

| Run and checkout | Pytest result | Scope and limits |
| --- | --- | --- |
| `m5-c-accessibility-green-f5baecb` · `f5baecb5b3a6423c74d7f4b4a47c19b1cd94604e` | 12 passed in 5.11 s | The offscreen focus passed, including first-run and Settings focus visibility in both themes. About accessibility and installed visual inspection remain pending. |
| `m5-c-db-backup-proof-regression-5d7e0b0` · `5d7e0b0808d47b9fc4568307f7efa346ae65c78e` | 17 passed and one symlink privilege skip in 1.29 s | Database regression. The preceding `m5-c-backup-proof-regression-5d7e0b0` invocation collected zero tests because the upgrade selector was absent from that branch. The database-only invocation supplied this separate result. |
| `m5-c-upgrade-green-e11e870` · `e11e870da82424b731a1c9e665103edc5442d9f0` | 9 passed in 5.89 s | Upgrade harness and backup controls before the isolated profile guard decision. The real installer upgrade remains pending. |
| `m5-c-upgrade-profile-red-f6e6021` · `f6e6021d4b930ae534bad91dbd143dcb7d6eace5` | 14 failed, two symlink privilege skips and nine deselected in 7.36 s | The profile receipt reader was absent. The chosen guard reads the isolated `upgrade-inputs.json` receipt and avoids HKLM provisioning. Its GREEN is pending. |

| Run | JUnit SHA-256 |
| --- | --- |
| `m5-c-accessibility-green-f5baecb` | `d748bd4cdd360f347ebd577ff405b068724e3351ae6d7af6a02112dc7d8f7a08` |
| `m5-c-db-backup-proof-regression-5d7e0b0` | `dcaf919c1b5a4c048b7cb0b05e1d546deeb67205aeede6cd3fa53384cac35136` |
| `m5-c-upgrade-green-e11e870` | `305f6b3aa8935c285caef2b78c782fe163f92c81669c1efc8ea93ba0ea8f0312` |
| `m5-c-upgrade-profile-red-f6e6021` | `4368788ebb329703450e1ced980d9eb7297c13fb522f893e78ce202bc45cbddb` |

R104 is reserved for durable R93 cleanup restrictions. R105 is reserved
for the isolated profile guard after verification. The 1.0.0 candidate,
its release gates and the level-3 rows remain pending. The two-hour
capture remains **omitida por ruling 5**.

### M5 C Windows CI timeout reservation

Root reserved R106 for `b2ac5b7c0403144e73897ce5f0ff5fae7068c0e4`,
which raises the Windows CI job timeout from 20 to 30 minutes. On the
accepted R14 documentation head, pytest took 1126.62 s and the full job
took 19 min 26 s. That left 34 s under the old limit. The measured new
C focuses already exceed that margin. The command, matrix, merge
conditions and functional thresholds are preserved.
[PR #39 Windows CI](https://github.com/srodriguez-lefebre/here/actions/runs/46702130550/job/142838246136)

The cost if wrong is to review the job time and rerun the exact-head
gates. Enter R106 after the R104 durable cleanup restriction and the
R105 isolated profile guard have their measured GREEN and rulings.
The Windows CI result for the exact 1.0.0 candidate remains pending.

## 2026-12-01 — M5 C About accessibility focus

These synthetic Windows Qt offscreen runs provide level-2 evidence for
the About dialog. The independently reviewed fix is slated for
cherry-pick into the group branch.

| Run and checkout | Pytest result | Observation |
| --- | --- | --- |
| `m5-c-about-accessibility-red-a89774c` · `a89774c1468f91b8c7f63f5e4195032c5a0ac872` | 4 failed and 1 passed in 3.36 s | Visible focus failed in the Space and Enter cases in both themes. The bundled provenance and manual channel case passed. |
| `m5-c-about-accessibility-green-a5d97d2` · `a5d97d2e2c7273bedad5d1e95eb45b4c34f0c948` | 5 passed in 3.11 s | Both keys passed in light and dark themes, along with the original provenance and manual channel case. |

The Windows focus evidence directory above contains both logs, receipts
and JUnit files under their run names. The RED and GREEN JUnit SHA-256
values are, respectively,
`4d9af6aa470d2341d6fe2783f52cf349e4058af494cb906b4a7dfd30ba2c91c2`
and `a0fe3e8e3a3cd1b38fc3148cfe4ced5c41796322cbc106dcae59938f593cc949`.

The installed light and dark visual inspection and the 1.0.0 acceptance
rows remain pending. The two-hour capture remains
**omitida por ruling 5**.

## 2026-12-01 — M5 C isolated upgrade profile focus

The level-2 synthetic Windows run `m5-c-upgrade-profile-green-23e1746`
passed 23 cases and skipped two for unavailable Windows symlink
privileges in 12.10 s. Its exact checkout
`23e1746e59be92e9f1a433071e239aae03014b02` received independent static
GO. The upgrade script and dedicated tests are byte-identical in the
integrated product checkpoint `4e010f07aac6dd232e64d88db2fb5a3a877b5005`.

The decision reserved for R105 is to stage explicit authorization for
the disposable account in `upgrade-inputs.json` in its isolated
evidence directory. The guard matches the live Windows SID, profile
and Known Folders, pins the exact 1.0.0 installer hash, and retains
guarded paths and revalidation before subsequent launches. The
standard-user acceptance procedure stays intact and requires no
additional HKLM provisioning. The cost if wrong is to repeat preflight
and the exact upgrade test. R104 is still in preparation. The R106
Windows CI timeout change is already in the product branch.

The run's log, JUnit and receipt are under its run name in the Windows
focus evidence directory above. The JUnit SHA-256 is
`b1bc22b6c38c50a4e4e66019c64191ccdd990af869d41c79b0f40c04f79058bb`.
The installed upgrade and level-3 acceptance remain pending.
The two-hour capture remains **omitida por ruling 5**.

## 2026-12-01 — M5 C whole-library erasure and Settings admission

The first combined focus `m5-c-r93-green-549387b` on
`549387bab1c07a48ab9701dfd56b4ad9f703586d` recorded 18 passes,
two failures and 12 warnings in 37.98 s. The failing Settings cases
were confirmation and retry of whole-library erasure.

Two diagnostic probes on that checkout,
`m5-c-r93-qt-diagnostic-549387b` and
`m5-c-r93-qt-admission-probe-549387b`, each reproduced the confirmation
failure in 5.21 s and 5.19 s respectively. The initial Settings
`QTimer` submitted the meeting read after the erase submission and
before the worker obtained exclusive root admission. The probe observed
`LeaseBusy` and a `library_unavailable` rejection before publication
or erasure. The correction marks erasure active before submission,
defers Settings reads during erasure and resumes list loading when
the job settles.

The Level-2 rerun `m5-c-r93-green-d7161e8` on
`d7161e8b4a371478c5c44b95c9c3040b156694a0`, tree
`b88b0bd14d72f2f61be404297ad19b98644abf4e`, passed 20 of 20 in
41.43 s. It covered four application cases, four Settings cases and
12 accessibility cases, with 12 Qt deprecation warnings from the
test helper. The application cases cover verified roots, retained
pending cleanup and retry, custody of native originals, and external
export temporary preservation during cold reconciliation.

| Run | JUnit SHA-256 |
| --- | --- |
| `m5-c-r93-green-549387b` | `a684cd7fc612def10079febc089693eca6c4783a7d4d073b8815ea302b05f934` |
| `m5-c-r93-qt-diagnostic-549387b` | `7e20e9ba39f3e6814dde2d5f69aa1928e56ed81696b942ca19d9b8924afff1ea` |
| `m5-c-r93-qt-admission-probe-549387b` | `04169682e69bddc149346eb3b08d5effd47d740d2ea9bebd161f3c1fd800304f` |
| `m5-c-r93-green-d7161e8` | `5786ee449af21358aec10f4c81ca392442d827450778e4b9dad8e19dbf2b651a` |

Logs and JUnit are under the run names in the Windows focus evidence
directory above. The initial and corrected runs have `receipt.json`.
The diagnostic folders retain their instrumented `probe.py`.

R104 records the durable R93 restriction. R105 records the verified
upgrade profile input and R106 records the Windows CI timeout change.
The release-head Windows suite and package, installed upgrade and
deletion, visual inspection, and the R19 provider runs on the final
head remain pending. The two-hour capture remains
**omitida por ruling 5**.

## 2026-12-01 — M5 C integrated regression and R93 review findings

The level-2 Windows focus `m5-c-integration-regressions-e1e92f5` on
`e1e92f5534122ce636e365d2b8025e8014ee9199`, tree
`dff0d742505e91edb79d0c5e3905c9fc95a8328c`, collected 201 cases.
It recorded 192 passes, nine skips for unavailable symlink privileges
and zero failures or errors in 293.44 s.

The Settings `QTimer` admission correction received scoped GO. The
wider R93 review on `d7161e8` returned NO GO with two cases for the
Settings and runtime front. The integrated re-review on `11c9052`
confirmed the local export registration issue. The causal run
`m5-c-r93-review-red-839c5cf` on
`839c5cf00bc0875d84e693e2302a57f12c56d89b`, tree
`5e7b6fd427da391c2fcd804018b276da3f93a265`, reproduced both failures
in 12.72 s, with zero skips or errors.

- Cold reconciliation after erasing an empty library removed a backup
  without verified ownership.
- Preserving an external export temporary left its local registration
  in place, which blocked a later library move.

| Run | JUnit SHA-256 |
| --- | --- |
| `m5-c-integration-regressions-e1e92f5` | `e4beb70ba3b7e49b57b5d9114b36746631336b5f5e67ca859df103027f4177ec` |
| `m5-c-r93-review-red-839c5cf` | `272304506d92042588bf9a3c0da95ebe64b1bce57920d25146d2e57aea23c07c` |

The Windows focus evidence directory above contains the logs, JUnit
and checkout receipts. The R93 GREEN and re-review, exact-head full
CI and package, and installed acceptance remain pending. The two-hour
capture remains **omitida por ruling 5**.

## 2026-12-01 — M5 C R93 follow-up and R19 helper boundary

**Level 2, R93.** The additional RED
`m5-c-r93-locked-export-red-1b15615` on
`1b1561590be7273dd8bb76d8e36a901c27a54a35` reproduced one failure in
10.96 s when the local export registration was busy. The corrected focus
`m5-c-r93-review-green-6f82e88` on
`6f82e88d07b433e3b2e7089e96d0177a91121bab` passed 128 cases and skipped
six for unavailable symlink privileges in 171.93 s. The five follow-up
files match byte-for-byte in the integrated `55e3f8b`. R107 records the
completed-receipt and local-registration rules. The independent R93
review gave static GO on `6f82e88d07b433e3b2e7089e96d0177a91121bab`,
tree `1aad3c0a5181af23a134ab7c0b8daeb5592dfcab`.

Root's normalized mypy comparison `m5-c-static-r93-6f82e88`, using the
prior lock and baseline `b5e95da`, reported zero new errors, 82 remaining
baseline errors and 33 notes, and two baseline errors removed. The six
new errors observed at `e1e92f5` were corrected. Ruff check and format
passed on the 20 integrated Python files. The exact release-head
review remains pending.

**Level 2, R19 synthetic RED.** `m5-c-r19-helper-red-1de7487` on
`1de7487e3a247d14e46239149c6ddf156390a98e` recorded three causal
failures in 1.16 s. `OwnedHelper` inherited both synthetic credential
sentinels in the capture, device and signal modes. R19 keeps that
credential scope in the dedicated process. R108 is reserved for an
explicit helper environment that omits both provider credential
variables, pending its GREEN. This run used synthetic values.

| Run | JUnit SHA-256 |
| --- | --- |
| `m5-c-r93-locked-export-red-1b15615` | `a7a56140caf615b6e2eb805883f866f4d1445103b7263e3453b1db41e5e528a1` |
| `m5-c-r93-review-green-6f82e88` | `5c22a07d2dc36cdea9be59836d39b7b96ae5c186e9ac8a9a712963a5242575ba` |
| `m5-c-r19-helper-red-1de7487` | `1452643f33a644a2b08783008ceb800263dc1ee2b3a5b5556968e519909c5510` |

Logs, JUnit and checkout receipts are under the run names in the
Windows focus evidence directory above. Exact-head release gates,
provider runs and level-3 installed acceptance remain pending.
The two-hour capture remains **omitida por ruling 5**.

## 2026-12-01 — M5 C pre-PR checkpoint

The synthetic Windows focus `m5-c-r19-helper-green-ed24e61` on
`ed24e61aacac16877f77ad4a73c0dc84368dd699` passed 60 cases and skipped
three for missing wheel or onedir prerequisites in 103.69 s. The
capture, device and signal modes passed the R19 environment boundary
checks. The helper implementation and its fixture match the integrated
`cb9ccdd` byte-for-byte. R108 records the decision. The run log, JUnit
and receipt are under its run name in the Windows focus evidence
directory. JUnit SHA-256 is
`7560b34aea14152e6f0d6d6c7570bf676a075a1c277cd72e41908383547a5f83`.

Commit `a5a6c77` sets version 1.0.0 in the project and lockfile.
Root's `uv lock --check --offline --python 3.13.15` passed.
`m5_c_r14_independent_sol` gave independent group GO on
`d36426f0fa85d49a16ff481283c80db253b93b33`, tree
`7aa96692e20ed6cf226a4ce906f2cccb375724a5`, before this documentation
checkpoint. The release channel recheck found only the MVP tag and
its release has no assets. The installation route remains manual.
[Official releases](https://github.com/srodriguez-lefebre/here/releases)

Final documentation re-review, exact-head Windows CI and package,
R19 provider runs and level-3 installed acceptance remain pending.
The two-hour capture remains **omitida por ruling 5**.

## GUI-1 · Desktop redesign · 2026-12-19

`codex/m5-recorder-redesign` branches from `ca318d4`. Independent reviewer
`independent_ui_review` gave source GO at `7f5d2d1` after three corrections
covering the cleanup disclosure, saved-audio retry display and keyboard
focus in compact mode. [Focused Windows runs](ACCEPTANCE.md#gui-1--desktop-redesign)
cover earlier revisions. M5 C and PR #40 remain separate and pending.

### GUI-1 · Merge record

[PR #41](https://github.com/srodriguez-lefebre/here/pull/41) merged at
`2026-12-19T14:59:46Z` as `4afc50ce43e1a33fcfd283b1faf6d051428d056c`.
The parents are `ca318d4` and `8bdf04e92fa4351e76c8a3ebac1f496cc56f1479`.
`independent_ui_review` gave GO on the second parent. Its tree matches
the merge. Copilot review was omitted under R64. [Windows CI and packaging](ACCEPTANCE.md#gui-1--desktop-redesign)
passed at level 2. Local records in `build/visual/` include `pr41-before.json`,
`pr41-after.json` and `pr-verified.md`.

## GUI-2 · Halo · 2026-12-19

Independent review gave code GO at `061c2e7b539c2ad02f0d6b56f56e1962e7d56a30`
after fixes for contrast and restoring the window when closing Halo.
[Focused Windows checks](ACCEPTANCE.md#gui-2--halo) cover the source build.
The separate 1.0.0 candidate in PR #40 still requires integration and revalidation.

### GUI-2 · Merge record

[PR #42](https://github.com/srodriguez-lefebre/here/pull/42) merged at
`2026-12-19T18:21:52Z` as `79905dacc71c8565a7392d0d119737dff20433ff`.
The first parent is `4afc50c`. Independent reviewer `independent_ui_review`
gave GO on the second parent `8fbf4e1e0fca1bf07a64de9fc15a9abb3d13d5a6`.
The merge tree matches the reviewed tree. Copilot was omitted under R64.
[Windows tests and packaging](ACCEPTANCE.md#gui-2--halo) passed on the
reviewed revision at level 2. Local receipts include `build/halo/pr42-before.json`,
`build/halo/pr42-after.json` and `build/halo/pr-verified.md`.

## 2026-12-15 — Windows capture contention on `codex/capture-win5`

Ruling: Ante WinError 5, 32 o 33 al reemplazar el diario durante la captura,
diferir su publicación sin esperar en el hilo de audio. Mantener la cabecera
WAV actualizada y publicar el estado más reciente cuando se libere el archivo.
En el cierre y al guardar la sesión, reintentar únicamente el reemplazo con
esperas acotadas. Cost if wrong: habría que ajustar los límites y volver a
validar la recuperación del WAV y los eventos de pausa tras una interrupción.

**Local Windows regression tests.** On `ca318d4`, five of the first seven
cases failed, then three additional cases failed. A native reader holding
the staged file exposed a cleanup failure in the initial fix. With the
cleanup correction, all 11 cases in `tests/test_capture_checkpoint_contention.py`
passed in 3.35 s using synthetic audio. A persistent lock can still prevent
final publication. Events awaiting publication can be lost if the process
dies. This run covers neither physical capture nor a two-hour meeting.

## Halo Windows update

The installed build and Halo update both use unsigned version 0.5.0.
`9eb154b` retained the journal contention fix from `895af31` unchanged
and received independent GO. `f42ac36` refined only the regression tests.
[Focused Windows results](ACCEPTANCE.md#halo-windows-update) cover the source.

The [update PR](https://github.com/srodriguez-lefebre/here/pulls?q=is%3Apr+head%3Acodex%2Fm5-halo-update)
is the permanent record for the verified final SHA, Windows evidence for
that revision and the GitHub merge commit once merged. The reviewed head
is the second parent. Copilot review is omitted under R64.

## GUI-3 · Library

Independent review gave code GO at `bfa8c76515a6c9883e84b739e6543b9c10d7d520`
after fixes for historical actions and invalid recovery durations.
Product code remained unchanged through the independent GO at
`555f727ef9ddb0f8d5eca94d0e140c450f076fc2`. All 225 [focused Windows checks](ACCEPTANCE.md#gui-3--library)
passed after the test corrections.

[PR #44](https://github.com/srodriguez-lefebre/here/pull/44)
is the permanent record for the verified final SHA, Windows CI for that
revision and the GitHub merge commit once merged. The reviewed head is
the second parent. Copilot review is omitted under R64.

## Here Preview

2026-12-19 · The Windows trial on `codex/here-preview` starts from
`main` at `1dfd2dd`. The integration uses the following product revisions.

| Product | Open PR against `main` | Revision |
| --- | --- | --- |
| [Halo assistant](HERE_ASSISTANT.md) | [#45](https://github.com/srodriguez-lefebre/here/pull/45) | `7212e31` |
| [Projects and library tools](HERE_PROJECTS.md) | [#46](https://github.com/srodriguez-lefebre/here/pull/46) | `485c388` |
| [Recording and transcription](HERE_RECORDING.md) | [#47](https://github.com/srodriguez-lefebre/here/pull/47) | `32a3db4` |

`d10bb34` combined recording and assistance. `a7a5160` added projects.
The PRs remain open at the user's request. [Integrated acceptance](ACCEPTANCE.md#here-preview)
tracks the trial separately from PR #40 and M5 C.

**Ruling:** la suite de Windows en la preview conserva todos los tests y
dispone de 30 minutos. El PR #46 usó más de 19 minutos y la primera
corrida del #45 agotó los 20 al 98 %. **Cost if wrong:** hasta diez minutos
adicionales de runner en caso de bloqueo.

**Ruling:** al cerrar, la aplicación conserva el evento de asignación de
proyecto antes de liberar la cola de trabajo. Los cambios de consentimiento
descartan la ayuda pendiente y una marca privada retira toda la reunión de
la consulta de contexto. **Cost if wrong:** una salida podría tardar más y
la ayuda podría omitir un antecedente útil.

## Windows integration

2026-12-19 · R109 supersedes the Preview merge hold. GitHub records the
three component PRs as merged through [#48](https://github.com/srodriguez-lefebre/here/pull/48).
Independent reviewer `ui_docs` gave GO on all four revisions. Windows CI
and packaging passed on each. Copilot was omitted under R64.

| PR | Reviewed head | Merge commit |
| --- | --- | --- |
| [#45](https://github.com/srodriguez-lefebre/here/pull/45) | `7212e31` | `d10bb340af19fa7ba3eaee88418f276b34454c40` |
| [#46](https://github.com/srodriguez-lefebre/here/pull/46) | `485c388` | `a7a5160da5e7b7ab6bf9d0872f193f40f97f32c8` |
| [#47](https://github.com/srodriguez-lefebre/here/pull/47) | `32a3db4` | `69dec1e90b126b674d42ee8ba23532568fce1e59` |
| [#48](https://github.com/srodriguez-lefebre/here/pull/48) | `ba8b466` | `bd77232c94424d663968c125823266c108a06002` |

The #48 merge and its second parent share tree
`0128f0ce51894570ef7f934a104fc70e8ed5d149`. See the
[Preview receipts](ACCEPTANCE.md#verified-preview-revision).

The [previous #40 candidate](ACCEPTANCE.md#previous-pr-40-candidate)
at `94b33a3` had independent GO from `m5_c_r14_independent_sol`, with
Copilot omitted under R64. Combining it with `ba8b466` and the new
single-meeting deletion entry point requires fresh review and checks.
[Integration acceptance](ACCEPTANCE.md#windows-integration) keeps those
checks separate from future 1.0.0 certification and publication.

### Desktop deletion and recovery · 2026-12-19

`6f9d749` refreshes project selection and Halo consent after whole-library
erasure and refreshes recovery and retry controls after accepted deletions.
The [focused Windows checks](ACCEPTANCE.md#desktop-deletion-checks--2026-12-19)
reproduced both defects with synthetic data. The two passing runs recorded
79 passes and 75 passes with three packaging prerequisites skipped.

[PR #40](https://github.com/srodriguez-lefebre/here/pull/40) is the permanent
record for the exact reviewed revision, independent GO, Windows CI and
package results, and the merge commit once integrated. Its second parent
will identify the reviewed revision. Copilot review is omitted under R64.

Review follow-up `d736e5d` verifies backup ownership under R42 before
single-meeting deletion. [Acceptance](ACCEPTANCE.md#desktop-deletion-checks--2026-12-19)
records the focused checks and the synthetic desktop trial. R93 retains
its separate whole-library policy.

Final storage review at `22a11c8` additionally scopes verified backups to
the selected meeting. The follow-up [checks](ACCEPTANCE.md#desktop-deletion-checks--2026-12-19)
cover a backup made before a second meeting, corrupted snapshots and the
atomic PID test fixture at `47adf72`. The [PR record](https://github.com/srodriguez-lefebre/here/pull/40)
identifies the final reviewed revision and its exact Windows checks.

### Here Dev local preview

[PR #40](https://github.com/srodriguez-lefebre/here/pull/40) integrated
`07633c6` as the second parent of `96f7561`. The trees match. The
independent GO, Windows CI and package checks belong to that revision.
Copilot was omitted under R64. The installed 0.5.0 provenance matches
`07633c6`. R109 still excludes publishing 1.0.0.

2026-12-19 · R111. The local `codex/here-dev` branch adds lookup diagnostics
in `f7a5174`, desktop decisions in `d6358c5` and Realtime failures in
`a253151`. The editable launcher, isolated profile, log reader, production
transport compatibility and diagnostic panel are in `be618b6`. An
independent reviewer gave a GO for local testing at that revision after
the isolation checks and a synthetic transport exercise. The separate
Windows scratch cleanup fix is `706fdb6`. See [local checks](ACCEPTANCE.md#here-dev-local-preview).
This is a feedback checkpoint. The stable installer and main remain unchanged.

At `b2636e1` Dev identifies inactive assistance in live modes and records
opt-in changes without content. Independent review returned GO for
local testing. [Acceptance](ACCEPTANCE.md#here-dev-local-preview) records
the remaining intermittent library check and the scope of the reruns.

2026-12-19 · R112. The independent review found no local preview
blockers in the quick toggle, gear buttons or revocation of buffered
text during capture. See [control checks](ACCEPTANCE.md#here-dev-capture-controls)
for the scope of verification at `30ae801`. The installed Windows
application and main remain unchanged under R111.

2026-12-19 · R111 local feedback. `b025d30` fixes confirmation dispatch
in Capture and Halo while keeping the existing safe default and distinct
cancellation semantics. Independent review returned GO for local preview.
[Qt checks](ACCEPTANCE.md#here-dev-cancellation) include the original
failure. Launched Here Dev from its shortcut. Stable 0.5.0 is unchanged.

2026-12-19 · R113. Independent review of `ba6df8b` changes identified a
cancellation window between startup logging and connection. A synthetic
regression reproduced it. The worker rechecks cancellation immediately
before connect. Independent follow-up gave GO for local testing.
[Verification scope](ACCEPTANCE.md#here-dev-realtime-startup) covers
startup and fallback. R111 continues to hold integration for feedback.

2026-12-19 · R114. `3812d67` introduced the capsule after the failing
tests in `2572a9b`. Independent review found that a held click could act
on a replacement reply. `ea4efeb` cancelled the press and `db25b04`
also handled pointer motion. `capsula_review` gave a static GO for local
testing at `db25b04`. See the [Windows checks](ACCEPTANCE.md#here-dev-halo-capsule).
R111 keeps this change in Here Dev pending feedback.

2026-12-19 · R115. `0419fe5` made ratings available on click after the
failing tests in `680613f`. Independent static review by `capsula_review`
approved local testing under R111. See the [capsule checks](ACCEPTANCE.md#here-dev-halo-capsule).

2026-12-19 · R116. `1e0c299` linked cited words and prior prices.
`c345860` excluded standalone punctuation and `5d0efda` preserved list
items and link positions across lines. Independent review approved
`5d0efda` for local testing under R111. See the [capsule checks](ACCEPTANCE.md#here-dev-halo-capsule).

2026-12-20 · R117. `f5eb07f` implemented placement and timing after the
failing tests in `8c91e02`. Review led to stricter hourly limit validation
and a timer update after text reflow. Independent review approved
`3771589` for local testing under R111. See the [Windows checks](ACCEPTANCE.md#here-dev-halo-capsule).

2026-12-20 · R118. `c20e95e` adjusted the ring, `6ea398b` extended local
recall and price comparisons, and `d5a791f` ranked early topics for titles.
`00576ab` validated multipart replies and added diagnostic reasons.
Independent review approved local testing at `f175e26` after the title
checks for dates, ranges and offers. R111 still applies. See the
[synthetic checks](ACCEPTANCE.md#here-dev-halo-and-project-recall).

2026-12-20 · R119. Independent review approved `52e23fc` against
`d883456` for local testing under R111. The [weather checks](ACCEPTANCE.md#here-dev-weather-citations)
record the synthetic regressions and all three authorized R19 requests.
The final prompt produced one accepted citation. The historical rejection
remains unexplained.

2026-12-20 · R120–121. Independent review approved `f92e9ee` after the
negation and list fixes to `67cc96b`, then `3f2feec` for the capsule and
ring controls. R111 limits both approvals to local testing. The
[synthetic checks](ACCEPTANCE.md#here-dev-indirect-questions-and-controls)
include the mypy comparison with `3a2dfe3`.

2026-12-20 · R122–125. Independent review approved reading time
(`d1ff0ba`), concise weather and echo handling (`28b7ec1`, `a49441d`),
meeting recall (`a7f62e3`) and the judge harness (`2963e11`) for local
testing under R111. The [checks](ACCEPTANCE.md#here-dev-reading-recall-and-judge)
exhausted the four authorized R19 calls. Live calibration failed one
control. The additional heuristic passed the offline replay only.

2026-12-20 · R126. Independent review approved `4503d32` after fixes
for local testing under R111. The [weather check](ACCEPTANCE.md#here-dev-web-sources)
used the single additional R19 call authorized for this change. Final
filter and menu changes were tested offline.

2026-12-20 · R127–128. Independent review approved `f476c5a` and,
after removal of the preliminary `lexists` check, `44b6073` for local
testing under R111. The [checks](ACCEPTANCE.md#here-dev-settings-and-library-selection)
covered temporary library exports, cancellation and external file retention.

2026-12-20 · R129. Independent review approved `7036027` and `66b6fe4`
for local testing under R111 after corrections to forecast periods and
multiline lists. The [checks](ACCEPTANCE.md#here-dev-task-recall-and-rain)
include one authorized R19 request for rain in Montevideo. Only synthetic
checks ran after the final period changes.

2026-12-20 · R130–131. Independent review approved project recall
(`5d09f95`, guides in `071bb40`) and live memory with local review
(`5f9069d`) for Here Dev under R111. The [local checks](ACCEPTANCE.md#here-dev-project-recall-and-live-memory)
used synthetic data and simulated provider responses.

2026-12-20 · R132. Independent review approved `fdaadd9` for Here Dev
under R111 after fixes to validation, cancellation, repeat and skip
handling, and forecast periods. The [provider smoke](ACCEPTANCE.md#here-dev-question-classification)
failed. An isolated temperature classification used the last authorized call.

2026-12-20 · Track 3B. Independent adversarial review gave **GO** on
`b558b01` for Here Dev. The [Level 2 regression run](ACCEPTANCE.md#here-dev-track-3b)
used synthetic audio and mocked HTTP. Microphone and live provider checks remain open.

2026-12-20 · Independent adversarial **GO** on `cb9cccf`. The focused
[Level 2 run](ACCEPTANCE.md#here-dev-microphone-calibration-and-halo)
returned 901 passed, 3 skipped and 10 warnings. Read-only replay detected
10/10 stretches and 284/284 speech packets with zero silent triggers.
Separate authorized OpenAI checks on `5f303cf` and `cb9cccf` covered Spanish
TTS and 6/6 Halo cases. Live user microphone certification remains open.

2026-12-21 · Here Dev V2 (`2cfa2b1`) e integración con N1 y N2
(`2f5c4b8`) con **GO** independiente. [Nivel 2](ACCEPTANCE.md#here-dev-v2-n1-y-n2)
con 843 pruebas aprobadas y una omitida. Se registraron por separado
la prueba sintética autorizada con OpenAI y la enumeración WASAPI
(4 micrófonos y 7 salidas loopback). Queda pendiente la certificación
del usuario con micrófono y cambio físico de dispositivos.

2026-12-21 · Live Channel V3 recibió **GO** adversarial independiente en
`c160934`. [Nivel 2](ACCEPTANCE.md#here-dev-live-channel-v3) con 287 pruebas
aprobadas. La prueba autorizada de dictado con OpenAI usó dos canales
sintéticos. Sigue pendiente la certificación con hardware real.

2026-12-21 · M-A y M-B integrados con los ajustes de captura y búsqueda web.
**GO** adversarial independiente en `d3aa764`. La [regresión de Nivel 2](ACCEPTANCE.md#here-dev-m-a-y-m-b)
registró 465 pruebas aprobadas y una omitida por proveedor. Otras 282
pruebas de fuentes y respuestas web pasaron con transporte simulado.

2026-12-21 · Preparación de Here 0.6.0 en `codex/here-dev`. **GO**
adversarial independiente en `0938878`, con 650 y 1001 pruebas aprobadas
en corridas separadas. Pasaron las [tres consultas autorizadas](ACCEPTANCE.md#here-060)
sobre el presidente de EE. UU., «presidente» con Uruguay como ciudad y
el último modelo de OpenAI. Para esta última, Halo mostró «GPT-6.3 Astra»
con cinco fuentes verificadas. Solo cambió la versión de
`here` en `uv.lock`. El merge a `main` queda pendiente de CI en Windows
y **Windows package** sobre el HEAD del PR.

### Here 0.6.0 PR 49

2026-12-21 · [PR #49](https://github.com/srodriguez-lefebre/here/pull/49)
de `codex/here-dev` a `main`. El subagente adversarial independiente
revisó en modo de solo lectura el HEAD `bd4afa43f606e93ddcc66d53d35fe88e75a2e74a`
y dio **GO** tras los ajustes de CI en `src/ui/library.py` y
`tests/test_device_hotswap.py` y la invalidación del detalle en `select_project()`.
Hubo GO previos en `0938878`, `0fa7836`, `c160934`, `2f5c4b8` y `2cfa2b1`.
Se omitió Copilot por el ruling 64.

En ese HEAD pasaron [Tests (windows-latest, Python 3.13)](https://github.com/srodriguez-lefebre/here/actions/runs/50897630090)
en 22 min 21 s y [Locked Windows bundle and installer](https://github.com/srodriguez-lefebre/here/actions/runs/50897630006)
en 7 min 10 s. El merge con `--merge --admin --match-head-commit bd4afa43f606e93ddcc66d53d35fe88e75a2e74a`
generó `845230ff059991b2d86edc89af871c845560036a`. La rama `codex/here-dev`
se sincronizó por fast-forward. El [empaquetado de main](https://github.com/srodriguez-lefebre/here/actions/runs/50902055610)
pasó en 12 min 34 s.

**Nivel 2.** El SHA-256 de `here-0.6.0-windows-x64-setup.exe` coincidió con
`SHA256SUMS.txt` (`ad8b411f2a4cd1418b33735406cd5156ae56bd7cde67c3a4aced3bfdfa49dbf0`).
La actualización silenciosa sobre 0.5.0 terminó con código 0 en
`C:\Users\savar\AppData\Local\Programs\here\`, con `DisplayVersion = 0.6.0`
y el perfil `%LOCALAPPDATA%\here` intacto. El Nivel 3 sigue pendiente de
pruebas con el micrófono y los auriculares físicos del usuario.

### Here 0.7.0 · Preparación del PR

2026-12-25 · Tres bloqueos resueltos en `codex/here-dev`. Cada corrección
recibió **GO** en una revisión adversarial independiente.

| HEAD | Cierre |
| --- | --- |
| `20ee364` | La compactación conserva la relación entre texto y fuentes. El asesoramiento sensible exige cita directa y se descarta si excede los límites. |
| `6661cf8` | Halo V4 distingue identificadores incidentales de credenciales y protege los PIN dictados por partes, incluso con pausas. |
| `5e30dd8` | Los diagnósticos filtran credenciales deletreadas, tokens Bearer fragmentados y direcciones IPv6 con identificador de zona. |

Solo cambió la versión de `here` en `uv.lock`. La
[verificación de Nivel 2 local](ACCEPTANCE.md#here-070) precede a CI en
Windows y **Windows package**, pendientes en el PR contra `main`. Falta
la prueba del usuario con hardware real para el Nivel 3.

### Here 0.7.0 PR 50

2026-12-26 · [PR #50](https://github.com/srodriguez-lefebre/here/pull/50)
de `codex/here-dev` a `main`. HEAD revisado y mergeado
`db26e03f883b9e69f5dc14b13e82886ad72621c7`. Las revisiones adversariales
independientes de solo lectura dieron **GO** a clima y compactación
(`20ee364`), Halo V4 (`6661cf8`) y tiempos exclusivos de Here Dev
(`5e30dd8`). Tras subir la versión en `2a6e396`, la corrección de la
carrera TOCTOU en rutas (`db26e03`) recibió **GO** de seguridad y pasó
las tres corridas (285/285). GPT-6.3-Astra High revisó `5e30dd8` y
`db26e03`. Se omitió Copilot por el ruling 64.

En `db26e03` pasaron [Tests (windows-latest, Python 3.13)](https://github.com/srodriguez-lefebre/here/actions/runs/51896778946)
en 21 min 23 s y [Locked Windows bundle and installer](https://github.com/srodriguez-lefebre/here/actions/runs/51896778877)
en 4 min 28 s. El merge con `--merge --admin --match-head-commit db26e03f883b9e69f5dc14b13e82886ad72621c7`
generó `e3537568b504f3267083375df7e8fff8b3c63f59`. La rama `codex/here-dev`
se sincronizó por fast-forward. El [empaquetado de main](https://github.com/srodriguez-lefebre/here/actions/runs/51899093785)
pasó en 4 min 42 s.

**Nivel 2 completo.** El SHA-256 de `here-0.7.0-windows-x64-setup.exe`
coincidió con `SHA256SUMS.txt` (`e412d2af38c6108a4ce2dbe9b916608f1c6ae38e9c644f74d804234739dc29b6`).
La actualización silenciosa sobre 0.6.0 terminó con código 0 en
`C:\Users\savar\AppData\Local\Programs\here\`, con `DisplayVersion = 0.7.0`
y `%LOCALAPPDATA%\here` intacto (`DATA_INTACT=True`). El Nivel 3 sigue
pendiente de la prueba del usuario con hardware real.

### Here 0.8.0 · Preparación del PR

2026-12-28 · Ambos bloques de `codex/here-dev` recibieron **GO** en
revisiones adversariales independientes.

| Bloque | HEAD revisado | Resultado |
| --- | --- | --- |
| Ajustes de Halo | `8f443d1` | **GO**. El diálogo simplifica las preferencias por proyecto y conserva los permisos explícitos de red. |
| Dictado en vivo y Captura | `eb32210` | **GO**. El dictado calibra el ruido del micrófono y distingue la voz baja de tonos estacionarios y batidos. Captura muestra mejor la señal débil. |

En `uv.lock` solo cambió la versión de `here`, de 0.7.0 a 0.8.0.
La [verificación local de Nivel 2](ACCEPTANCE.md#here-080) precede a la CI
y al empaquetado de Windows. Queda pendiente la prueba de Nivel 3 con el
micrófono y los auriculares físicos del usuario.

### Here 0.8.0 PR 51

2026-12-28 · [PR #51](https://github.com/srodriguez-lefebre/here/pull/51)
de `codex/here-dev` a `main`. HEAD revisado y mergeado
`103ac8af29876b1ab52b4c3aec423616c343ec57`. Las revisiones adversariales
independientes de solo lectura (GPT-6.3-Astra High) dieron **GO** al
Asistente del proyecto simplificado (`8f443d1`, 1.492 pruebas aprobadas)
y **GO** a las ayudas compactas, el medidor perceptual de Captura y el
dictado espectral para micrófono integrado (`eb32210`, 760 aprobadas en
30 archivos). El detector cerró el turno en 96/96 casos de batidos y banda
estrecha. Los controles de voz dieron error PCM cero. Se omitió Copilot
por el ruling 64.

En `103ac8a` pasaron [Tests (windows-latest, Python 3.13)](https://github.com/srodriguez-lefebre/here/actions/runs/52238968507)
en 20 min 3 s y [Locked Windows bundle and installer](https://github.com/srodriguez-lefebre/here/actions/runs/52238968520)
en 4 min 58 s. El comando `gh pr merge 51 --merge --admin --match-head-commit 103ac8af29876b1ab52b4c3aec423616c343ec57`
generó `0dfcf2407bb417035eb60efddb55a9c963b1f777`. Las ramas locales
`codex/here-dev` y `main` se sincronizaron por fast-forward a `0dfcf24`.

En `0dfcf24` pasó [Windows package](https://github.com/srodriguez-lefebre/here/actions/runs/52241814073).
La [CI inicial de main](https://github.com/srodriguez-lefebre/here/actions/runs/52241814091)
registró 5.111 pruebas aprobadas y un fallo de temporización en
`tests/test_isolated_capture.py::test_healthy_catchup_writes_outlive_reader_timeout[pause]`.
La corrida pasó tras el relanzamiento.

**Nivel 2 completo.** El SHA-256 de `here-0.8.0-windows-x64-setup.exe`
coincidió con `SHA256SUMS.txt` (`e685e5d0db94f88f6de9ba496094b01720c56432a81f380400d221fcf0e39c2a`,
`SHA256_MATCH=True`). La actualización sobre 0.7.0 con
`/VERYSILENT /SUPPRESSMSGBOXES /NORESTART` terminó con código 0 en
`C:\Users\savar\AppData\Local\Programs\here\`. Se verificaron
`DisplayName = here version 0.8.0` y `DisplayVersion = 0.8.0`.
`here-cli.exe --help` devolvió código 0 y `%LOCALAPPDATA%\here` quedó
intacto (121 archivos antes y después, `DATA_INTACT=True`). Para el Nivel 3
falta registrar en [ACCEPTANCE.md](ACCEPTANCE.md) la certificación con
hardware real y en una máquina limpia.

### Here 0.8.1 · Preparación del PR

2026-12-28 · La revisión adversarial independiente de `codex/here-dev`
dio **GO** en `837638ce8723c98fe1d5981cf443241184ba461e`.

| Bloque | HEAD revisado | Resultado |
| --- | --- | --- |
| Estabilidad de la captura en Windows | `837638c` | **GO**. Here publica `journal.json` fuera de los hilos de audio, agrupa los microcortes por canal y verifica cada evento antes de descartar temporales huérfanos. |

En `uv.lock` solo cambió la versión de `here`, de 0.8.0 a 0.8.1.
Tras la [verificación local de Nivel 2](ACCEPTANCE.md#here-081), quedan
pendientes la CI de Windows, **Windows package** y la certificación de
Nivel 3 con hardware real y en una máquina limpia.

### Here 0.8.1 PR 52

2026-12-28 · [PR #52](https://github.com/srodriguez-lefebre/here/pull/52)
de `codex/here-dev` a `main`. HEAD revisado y mergeado
`32b8bae3bd2ca85201c022c7d2ec91794a8ce19b`. La revisión adversarial
independiente de solo lectura (GPT-6.3-Astra High) dio **GO** en `837638c`
a la publicación del journal fuera de los hilos de audio, la validación
incremental con tipos estrictos, la agrupación acotada de `scheduling_gap`
y la protección de temporales entre procesos. Se omitió Copilot por el ruling 64.

En la corrida focalizada pasaron 294 pruebas y se omitieron 5 por permisos
de enlaces simbólicos. En la amplia pasaron 527 y se omitieron 6. La
simulación dual de 4 min 47 s con 100 ms de latencia de publicación
registró cero huecos adicionales y PCM idéntico al esperado en ambos canales.

En `32b8bae` pasaron [Locked Windows bundle and installer](https://github.com/srodriguez-lefebre/here/actions/runs/52332837805)
en 5 min 40 s y [Tests (windows-latest, Python 3.13)](https://github.com/srodriguez-lefebre/here/actions/runs/52332837728)
en 23 min 37 s. El primer intento de Tests aprobó 5.202 de 5.204 pruebas.
Se relanzó el trabajo porque dos pruebas agotaron el tiempo de espera
por lentitud del entorno de ejecución.

El comando `gh pr merge 52 --merge --admin --match-head-commit 32b8bae3bd2ca85201c022c7d2ec91794a8ce19b`
generó `da385dd92dd668dabe84eb6fe49036184461c639`. Las ramas locales
`codex/here-dev` y `main` se sincronizaron por fast-forward a `da385dd`.
En ese commit pasó [Windows package](https://github.com/srodriguez-lefebre/here/actions/runs/52341509935)
en 5 min 11 s. La [CI de main](https://github.com/srodriguez-lefebre/here/actions/runs/52341510184)
seguía en ejecución en segundo plano al cierre.

**Nivel 2 completo.** El SHA-256 de `here-0.8.1-windows-x64-setup.exe`
coincidió con `SHA256SUMS.txt` (`fda6dc719d243277ee205bfc682c9bc5a91dc497fb3807cac930f87556928540`,
`SHA256_MATCH=True`). La actualización sobre 0.8.0 con
`/VERYSILENT /SUPPRESSMSGBOXES /NORESTART` terminó con código 0 en
`C:\Users\savar\AppData\Local\Programs\here\`. Se verificaron
`DisplayName = here version 0.8.1` y `DisplayVersion = 0.8.1`.
`here-cli.exe --help` devolvió código 0. El perfil `%LOCALAPPDATA%\here`
quedó intacto (`DATA_INTACT=True`), con 148 archivos y `library.sqlite3`
de 540.672 bytes antes y después. Para el Nivel 3 falta registrar en
[ACCEPTANCE.md](ACCEPTANCE.md) la certificación con hardware real y
en una máquina limpia.

### Here 0.8.2 · Preparación del PR

2026-12-29 · La revisión adversarial independiente de `codex/here-dev`
dio **GO** en `a81adac35b00475534d607c5ff61124b587d9f3c`.

| Bloque | HEAD revisado | Resultado |
| --- | --- | --- |
| Selección de dispositivos | `a81adac` | **GO**. Desplazarse con la rueda sobre un selector cerrado conserva la selección. Cambiar el dispositivo en vivo requiere una elección explícita. |
| Alertas de silencio | `a81adac` | **GO**. Cerrar tarjetas de Halo conserva las alertas. Descartar el aviso flotante de un canal mantiene el de Captura. |
| Niveles por canal | `a81adac` | **GO**. Las colas IPC admiten 512 bloques. Los medidores y avisos siguen activos si se interrumpe la transcripción en vivo por saturación. |

En `uv.lock` solo cambió la versión de `here`, de 0.8.1 a 0.8.2.
Tras la [verificación local de Nivel 2](ACCEPTANCE.md#here-082), quedan
pendientes la CI de Windows, **Windows package** y la certificación de
Nivel 3 con hardware real y en una máquina limpia.
