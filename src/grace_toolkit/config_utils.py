"""
Utilities for turning a TOML sub-table (a nested [params.xxx] section) into
a typed, validated dataclass instance.

This is what lets a config's [params] be split into logical categories
(grid, filter, corrections, ...) while each procedure still gets clear,
typed objects instead of raw dicts with string keys.
"""

# External Imports
import dataclasses
from typing import Type, TypeVar


# Define generic type variable
T = TypeVar("T")


# Define Validation Layer
def from_dict(cls: Type[T], data: dict, section: str = "") -> T:
    """
    Instantiate a dataclass `cls` from a dict `data`.

    Args:
        cls: The dataclass type to instantiate (e.g. GridParams)
        data: A dict of key-value pairs from the TOML config (e.g. {"resolution_deg": 0.5})
        section: Optional string label for error messages (e.g. "params.grid")

    Raises ValueError with a clear message if:
        `data` contains a key that isn't a field on `cls` (typo protection)
        `cls` has a required field (no default) missing from `data`
    """

    # Guard clause: fail if regular dict instead of @dataclass
    if not dataclasses.is_dataclass(cls):
        raise TypeError(f"{cls} is not a dataclass")

    # Read the dataclass fields and returns a Field object for every attribute
    field_names = {f.name for f in dataclasses.fields(cls)}

    # set(data) gives the keys the user actually wrote in the TOML file.
    unknown = set(data) - field_names
    if unknown:
        label = f"[{section}]" if section else cls.__name__
        raise ValueError(f"Unknown key(s) in {label}: {sorted(unknown)}")

    # Define which fields are REQUIRED vs OPTIONAL
    required = {
        f.name for f in dataclasses.fields(cls)
        if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING  # type: ignore[misc]
    }

    # Required fields minus what the user actually supplied = what's missing.
    missing = required - set(data)
    if missing:
        label = f"[{section}]" if section else cls.__name__
        raise ValueError(f"Missing required key(s) in {label}: {sorted(missing)}")

    # Unpack the dict as keyword arguments into the dataclass
    return cls(**data)
