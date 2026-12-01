"""Plain data for M5 settings tests using caller-owned temporary roots."""

# Seed the library at old_root through memory using memory_fixtures.make_session.
# Derive file hashes from the generated artifacts before exercising migration.
DATA_ROOT_RELOCATION = {
    "old_root": "Biblioteca original",
    "new_root": "Biblioteca nueva – Ámbar",
    "session_origin": "origins/recording",
}

# Use the transcript as both transcript_text and segment text when making a
# session. Supply the credential to a fake configuration source.
REDACTION_CANARIES = {
    "transcript": "El trébol sintético quedó en el cajón azul.",
    "title": "Reunión sintética del mirador violeta",
    "device_name": "Micrófono sintético – Estudio Ñandú",
    "question": "¿Quién dejó el trébol sintético en el cajón azul?",
    "credential": "CLAVE_FICTICIA_M5_NO_AUTENTICA",
}

# Example safe aggregate values for a synthetic operation. The keys describe
# the metrics for the test without prescribing a log or diagnostics format.
SAFE_AGGREGATE_METRICS = {"meeting_count": 3, "duration_seconds": 12.5}

# Every canary must be absent from logs, including logs inside the ZIP.
# The fake enumerated name may appear in the explicit diagnostics device list.
DIAGNOSTICS_DEVICE_NAME = REDACTION_CANARIES["device_name"]

# Resolve the executable label below a temporary root. Pass the optional
# registry suffix only to an injected test backend rooted at Software\here-test.
STARTUP_REGISTRATION = {
    "frozen_executable": "Aplicación de prueba/here.exe",
    "test_registry_suffix": r"M5Settings\Run",
}
