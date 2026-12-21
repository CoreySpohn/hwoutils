"""Unit labels for file headers and table columns."""

from dataclasses import dataclass

_SYMBOLS = {"e-": "electron", "ph": "photon", "pix": "pixel", "sec": "s"}
_WORDS = {
    "electron": "electron",
    "electrons": "electron",
    "photon": "photon",
    "photons": "photon",
    "pixels": "pixel",
    "pixel": "pixel",
    "second": "s",
    "seconds": "s",
}


@dataclass(frozen=True, slots=True)
class Unit:
    """Equality-only metadata for a measured value.

    Slash-separated labels accept common count, time and pixel spellings.
    Other tokens are opaque and case sensitive, including SI prefixes.
    Use "1" for dimensionless quantities. Write str(unit) at output.

    Attributes:
        label: Canonical header or column label.
    """

    label: str

    def __post_init__(self):
        """Canonicalize once on the host."""
        if not isinstance(self.label, str):
            raise TypeError("Expected a unit string")
        parts = [part.strip() for part in self.label.split("/")]
        if not all(parts):
            raise ValueError("Expected a nonempty unit between separators")
        label = "/".join(_SYMBOLS.get(p, _WORDS.get(p.lower(), p)) for p in parts)
        object.__setattr__(self, "label", label)

    @classmethod
    def parse(cls, text: str) -> "Unit":
        """Read a unit from a FITS header or table.

        Args:
            text: Unit string, possibly padded with whitespace.

        Returns:
            Canonical unit.
        """
        return cls(text)

    def __str__(self) -> str:
        """Return the canonical spelling for output.

        Returns:
            Unit label.
        """
        return self.label

    def require_equal(self, other: "Unit") -> None:
        """Reject a mismatch before combining measured values.

        Args:
            other: Unit of the second value.

        Raises:
            ValueError: If the labels differ.
        """
        if self != other:
            raise ValueError(f"Unit mismatch: expected {self}, got {other}")
