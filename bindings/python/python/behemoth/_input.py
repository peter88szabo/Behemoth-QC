"""Render Python values as inspectable, ordinary Behemoth input.

Only formatting belongs here. The native parser checks the method, task,
units, basis and allowed options exactly as it does for an input file.
"""

import math
import os
import re
from collections.abc import Mapping
from numbers import Real

_KEY = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*(?:\[[^\[\]=#@\r\n]+\])?")
_XYZ = {"xyz", "xyz[ang]", "xyz[angstrom]", "xyz[bohr]", "xyz[au]"}


def _key(name):
    """Allow native names and atom selectors, never additional input lines."""
    if not isinstance(name, str) or not _KEY.fullmatch(name):
        raise ValueError(f"invalid input keyword {name!r}")
    return name


def _scalar(value):
    """Keep enough digits for floating-point round trips and preserve paths."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, os.PathLike):
        value = os.fsdecode(value)
    if isinstance(value, Real):
        if not math.isfinite(value):
            raise ValueError("input numbers must be finite")
        return str(value)
    if not isinstance(value, str):
        raise TypeError(f"expected a string, path, number or boolean, got {type(value).__name__}")
    if not value.strip() or any(c in value for c in "\r\n\0"):
        raise ValueError("use a nonempty single line for each setting")
    if "#" in value or value != value.strip() or value[0] in "\"'" or value[-1] in "\"'":
        for quote in ('"', "'"):
            if quote not in value:
                return quote + value + quote
        raise ValueError("cannot quote this value in Behemoth input")
    return value


def _assignment(name, value):
    """Method and task tokens use spaces. Native list controls use commas."""
    _key(name)
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError(f"empty list for {name}")
        separator = " " if name.lower() in ("method", "todo") else ","
        text = separator.join(_scalar(item) for item in value)
    else:
        text = _scalar(value)
    return f"{name} = {text}"


def _geometry(name, xyz):
    """Accept multiline XYZ, optionally with its atom count and comment."""
    if isinstance(xyz, str):
        rows = xyz.strip().splitlines()
    else:
        rows = []
        for atom in xyz:
            if isinstance(atom, str):
                rows.append(atom)
            else:
                rows.append(" ".join(_scalar(v) for v in atom))
    if not rows or any(any(c in row for c in "]\r\n\0") for row in rows):
        raise ValueError("expected XYZ coordinates without closing brackets")
    return "\n".join([f"{name} = [", *("  " + row.strip() for row in rows), "]"])


def make_input(*, blocks=None, **settings):
    """Return a reusable native input string, without running a calculation.

    Pass top-level controls as keyword arguments. A dictionary value such as
    scf={"maxiter": 150} renders a named section. The optional blocks mapping
    also accepts section names prefixed with @. Use a string for any native
    value with its own syntax. No defaults or units are changed here.
    """
    top = {}
    sections = {}
    for key, value in settings.items():
        if isinstance(value, Mapping):
            sections[key] = value
        else:
            top[_key(key)] = value
    if blocks is not None:
        if not isinstance(blocks, Mapping):
            raise TypeError("blocks must map section names to dictionaries")
        for key, values in blocks.items():
            if key in sections:
                raise ValueError(f"duplicate section {key}")
            sections[key] = values

    # These groups only affect readability. Every other top-level option is
    # forwarded, including element-specific basis overrides and endpoints.
    groups = [[], [], [], []]
    order = ("nproc", "threads", "method", "functional", "basis", "auxbasis",
             "todo", "charge", "multi", "multiplicity", "spinpol")
    rank = {key: i for i, key in enumerate(order)}
    for key in sorted(top, key=lambda k: rank.get(k.lower(), len(rank))):
        value = top[key]
        name = key.lower()
        if name in _XYZ:
            groups[3].append(_geometry(key, value))
        else:
            group = 2
            if name in ("nproc", "threads", "memory", "max_memory"):
                group = 0
            elif name in ("method", "functional", "basis", "auxbasis", "todo"):
                group = 1
            elif name in ("charge", "multi", "multiplicity", "xyzfile",
                          "xyz_reactant", "xyz_product", "spinpol"):
                group = 3
            groups[group].append(_assignment(key, value))
    used = set()
    for name, options in sections.items():
        if not isinstance(name, str):
            raise TypeError("section names must be strings")
        name = _key(name.removeprefix("@"))
        normalized = name.lower().replace("-", "_")
        if normalized in used:
            raise ValueError(f"duplicate section {name}")
        used.add(normalized)
        if not isinstance(options, Mapping):
            raise TypeError(f"expected a dictionary for @{name}")
        body = ["  " + _assignment(k, v) for k, v in options.items()]
        groups.append([f"@{name}", *body, "end"])
    if not any(groups):
        raise ValueError("provide a Behemoth input or calculation settings")
    return "\n\n".join("\n".join(group) for group in groups if group) + "\n"
