"""Synthetic contents for an already occupied library relocation destination."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class RelocationDestinationCase:
    destination: Path
    preserved_file: Path
    preserved_bytes: bytes
    inventory_before: tuple[Path, ...]


def make_existing_relocation_destination(tmp_path: Path) -> RelocationDestinationCase:
    """Create a destination with unrelated text under a regular .exports directory."""
    destination = tmp_path / "existing-destination"
    exports = destination / ".exports"
    preserved_file = exports / "keep.txt"
    preserved_bytes = b"Unrelated synthetic text present before relocation.\n"

    destination.mkdir()
    exports.mkdir()
    preserved_file.write_bytes(preserved_bytes)

    return RelocationDestinationCase(
        destination=destination,
        preserved_file=preserved_file,
        preserved_bytes=preserved_bytes,
        inventory_before=(Path(".exports"), Path(".exports/keep.txt")),
    )
