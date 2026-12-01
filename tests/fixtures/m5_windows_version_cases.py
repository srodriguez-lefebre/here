"""Synthetic inputs and expected names for Windows version propagation in M5 C.

Use the project snippet in a disposable root. The checkout IDs and notice
variants are fixture controls. Real build provenance comes from the checkout
that produced the artifact.
"""

SYNTHETIC_VERSION = "7.8.9"
PROJECT_TOML = """\
[project]
name = "here"
version = "7.8.9"
"""

WHEEL_NAME = "here-7.8.9-py3-none-any.whl"
INSTALLER_STEM = "here-7.8.9-windows-x64-setup"
INSTALLER_NAME = "here-7.8.9-windows-x64-setup.exe"
ONEDIR_ZIP_NAME = "here-7.8.9-windows-x64.zip"
UPLOAD_ARTIFACT_NAME = "here-7.8.9-windows-x64"

NOTICE_NAME = "THIRD_PARTY_NOTICES.md"
BUNDLED_NOTICE_PATH = "_internal/notices/THIRD_PARTY_NOTICES.md"
NOTICE_HEADING = "here 7.8.9 Windows distribution."
MATCHING_NOTICE_BYTES = b"here 7.8.9 Windows distribution.\nSynthetic notice body.\n"
CHANGED_NOTICE_BYTES = b"here 7.8.9 Windows distribution.\nDifferent synthetic notice body.\n"

BUILD_PROVENANCE_NAME = "build-provenance.json"
BUNDLED_BUILD_PROVENANCE_PATH = "_internal/notices/build-provenance.json"
COMPILER_PROVENANCE_NAME = "compiler-provenance.json"
INVENTORY_NAME = "bundle-inventory.json"
BUILD_CHECKOUT_SHA = "197b0c2ab78a731a091ea5ec4cb2fb8f893d07ea"
DIFFERENT_CHECKOUT_SHA = "df7e9f842b02869839fc4641ed9c7d71fbd9020a"

CHECKSUM_MANIFEST_NAME = "SHA256SUMS.txt"
CHECKSUM_MEMBERS = (
    BUILD_PROVENANCE_NAME,
    COMPILER_PROVENANCE_NAME,
    INSTALLER_NAME,
    INVENTORY_NAME,
    NOTICE_NAME,
    ONEDIR_ZIP_NAME,
    WHEEL_NAME,
)
