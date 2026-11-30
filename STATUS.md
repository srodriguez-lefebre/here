# Estado de here

Actualizado el 2026-11-30. Para retomar, leé CLAUDE.md, este archivo,
docs/MASTER_PLAN.md y el SPEC y PLAN del frente activo. Los rulings, las
corridas y sus límites se registran en [DELIVERY.md](docs/development/DELIVERY.md)
y [ACCEPTANCE.md](docs/development/ACCEPTANCE.md).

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

## M5 en curso

El siguiente frente es M5 A. Su implementación empieza cuando el ajuste
documental entra a main. Las preferencias usan el settings.json fijo por
usuario (R86) y el traslado conserva la fuente dotenv efectiva anterior
(R87). El borrado confirmado desde Ajustes alcanza la raíz activa y el
origen retenido cuya pertenencia se pruebe (R88).

M5 B conserva el trabajo adelantado hasta 750e7bb. Los ensayos sintéticos
de reproducción mixta, interoperabilidad y adaptadores CLI, Qt y Markdown
alcanzaron nivel 2 en ese head. Tras el contrato documental, el adaptador
de claims puede avanzar en los archivos independientes. El cierre de
portabilidad espera la composición de raíz de M5 A. Las respuestas visibles
con todas sus fuentes incluidas pueden exportar la pregunta original (R89).
La respuesta importada queda consultable y fuera de la caché de consultas.

M5 C espera los grupos previos. El 0.2.0 original de GitHub Actions
está disponible para la prueba N→N+1. El ejecutable conservado coincide
con el SHA-256 de su artefacto. La máquina limpia se solicita cuando el
candidato exacto requiera la corrida de nivel 3.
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
| M5 A | M5_SETTINGS | Contrato post-M4 en codex/m5-settings-contract y luego T1 RED |
| M5 B | M5_PORTABILITY | Core y adaptadores en 750e7bb. Claims esperan ajuste documental |
| M5 C | M5_RELEASE | Espera A/B y la fase de lanzamiento 1.0.0 |

## Ramas, chats y reanudación

Los worktrees de la tabla se ubican bajo C:/Users/savar/.codex/worktrees.
Los chats activos para M5 usan GPT-6.2 Sol. El orquestador controla
responsabilidades por archivo, la ventana de pruebas de Windows, los
contratos compartidos, las migraciones, pyproject y versiones en serie.

| Frente | Rama y worktree | Responsable y checkpoint |
| --- | --- | --- |
| M4 B, cerrado | codex/m4-product, m4-product-group/here | Orquestador y chat 01a22d1d-191a-7481-b7c4-f6ecc89a4ccc. Head d852d96, merge ad110cc |
| M4, evidencia del cierre | codex/m4-product-merge-ledger, m4-product-merge-ledger/here | m4_grounded_checkpoint_docs_sol, 132c41e. Integra rulings 88 y 89 |
| M5, contrato documental | codex/m5-settings-contract, m5-settings-contract/here | Orquestador, base M4 ad110cc. Revisión independiente y gates exactos por pasar |
| M5 A, preparación | codex/m5-settings-contract-prep, m5-settings-contract-prep/here | Chat 01a1af04-e779-7363-be61-c840651b0b18, cb1eae3. Revisión de m4_product_contract_review_sol |
| M5 A, fixtures | codex/m5-settings-fixtures, m5-settings-fixtures/here | m4_cache_fixture_sol, 62a3742. Transferir al autor RED una vez mergeado el contrato |
| M5 B, core y adaptadores | codex/m5-b-post-m3-integration, m5-b-post-m3-integration/here | Chat 01a1af04-b158-75a2-8933-98783880f3e8, 750e7bb. Conservar trabajo y retomar sobre el siguiente head documentado |
| M5 B, contrato de claims | codex/m5-portability-claims-contract-prep, m5-portability-claims-contract-prep/here | Mismo chat, candidato 9f842f4, revisión independiente m5_portability_claim_contract_review_sol |
| M5 B, fixture de claims | codex/m5-claims-fixtures, m5-claims-fixtures/here | m4_a_architecture_docs_sol, e2f1058. Transferir con el fixture M4 al autor RED |
| M5 C | Por asignar | Orquestador. Primero cerrar A y B |

Al reanudar, verificar el merge y la evidencia exacta del ajuste documental
de M5. Asignar worktrees de RED, GREEN, review independiente y docs según
cada PLAN. Evitar escritores simultáneos en CLI, servicio/repositorio
de memoria, contrato Qt y biblioteca Qt, que cruzan A y B. La evidencia
local de M4 B se conserva en m4-product-20261130. Los tres focos Windows
de M5 B se conservan en m5-b-windows-foci-20261130.
