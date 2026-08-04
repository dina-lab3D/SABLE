from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Iterable
import pandas as pd
from .constants import SPLIT_CHAR


def expand_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def atomic_copy(src: str | Path, dst: str | Path) -> None:
    src_p = Path(src)
    dst_p = Path(dst)
    ensure_dir(dst_p.parent)
    tmp = dst_p.with_suffix(dst_p.suffix + ".tmp")
    shutil.copy2(src_p, tmp)
    os.replace(tmp, dst_p)


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(obj: Any, path: str | Path) -> None:
    ensure_dir(Path(path).parent)
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=False)
        f.write("\n")


def parse_bool(value: Any) -> bool | None:
    """Parse common boolean encodings and return ``None`` for missing values."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return None
    text = str(value).strip().lower()
    if text in {"true", "t", "1", "yes", "y"}:
        return True
    if text in {"false", "f", "0", "no", "n"}:
        return False
    if text in {"", "na", "nan", "none", "null", "unknown"}:
        return None
    raise ValueError(f"Cannot parse boolean value: {value!r}")


def parse_index_tuple(value: Any) -> tuple[int, int] | None:
    """Parse region index tuples stored as strings such as '(0, 25)'.

    Returns None for missing values and invalid/sentinel values are preserved,
    e.g. (-1, 1) for absent light chains.
    """
    if value is None:
        return None

    if isinstance(value, tuple) and len(value) == 2:
        return int(value[0]), int(value[1])
    if isinstance(value, list) and len(value) == 2:
        return int(value[0]), int(value[1])
    missing = pd.isna(value)
    try:
        if bool(missing):
            return None
    except (TypeError, ValueError):
        return None
    text = str(value).strip()
    if text == "":
        return None
    try:
        parsed = ast.literal_eval(text)
    except Exception as exc:
        raise ValueError(f"Could not parse index tuple {value!r}") from exc
    if not isinstance(parsed, (tuple, list)) or len(parsed) != 2:
        raise ValueError(f"Index value must be a length-2 tuple/list, got {value!r}")
    return int(parsed[0]), int(parsed[1])


def safe_str(value: Any, default: str = "") -> str:
    """Return a string unless ``value`` is missing."""
    if value is None:
        return default
    missing = pd.isna(value)
    try:
        if bool(missing):
            return default
    except (TypeError, ValueError):
        return str(value)
    return str(value)


def safe_str_list(value: Any) -> list[str]:
    """Split a metadata list field on the configured delimiter."""
    if isinstance(value, (list, tuple)):
        return [safe_str(item).strip() for item in value if safe_str(item).strip()]
    raw = safe_str(value)
    if not raw:
        return []
    return [x.strip() for x in raw.split(SPLIT_CHAR) if x.strip()]


def safe_aligned_str_list(value: Any) -> list[str]:
    """Split an aligned metadata field while preserving empty positions."""
    if isinstance(value, (list, tuple)):
        return [safe_str(item).strip() for item in value]
    raw = safe_str(value)
    if raw == "":
        return []
    return [part.strip() for part in raw.split(SPLIT_CHAR)]



def unique_preserve_order(values: Iterable[Any]) -> list[Any]:
    seen: set[Any] = set()
    out = []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def is_aa_antigen(antigen_type: str) -> bool:
    """Return whether a metadata antigen type is protein or peptide."""
    normalized = safe_str(antigen_type).strip().lower()
    return normalized in {"protein", "peptide"}


def is_nucleic_antigen(antigen_type: str) -> bool:
    """Return whether a metadata antigen type represents DNA or RNA."""
    normalized = (
        safe_str(antigen_type)
        .strip()
        .lower()
        .replace("_", " ")
        .replace("-", " ")
    )
    return normalized in {"dna", "rna", "nucleic acid", "nucleic acids"}


def contains_aa_antigen(antigen_list: list[str]) -> bool:
    return any(is_aa_antigen(antigen) for antigen in antigen_list)
