from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .constants import NA_VALUES, REGIONS

DEPRECATED_COLUMNS = ["dataset", "numbering", "regions_indices"]
BOOL_COLUMNS = [
    "synthetic",
    "non_redundant",
    "scfv",
    "engineered",
    "has_antigen",
    "has_missing_in_cdrs",
    "has_clash",
]
FLOAT_COLUMNS = [
    "resolution",
    "r_free",
    "r_factor",
    "affinity",
    "delta_g",
    "temperature",
    "ptm",
    "iptm",
    "ranking_score",
    "fraction_disordered",
    "closest_train_blast_pident",
    "closest_train_blast_evalue",
    "closest_train_blast_bitscore",
    "closest_train_blast_shorter_cov",
    "closest_train_cdr3_edit_distance",
    "closest_train_seq_identity",
    "closest_synthetic_blast_pident",
    "closest_synthetic_blast_evalue",
    "closest_synthetic_blast_bitscore",
    "closest_synthetic_blast_shorter_cov",
    "closest_synthetic_cdr3_edit_distance",
    "closest_synthetic_seq_identity",
]
INT_COLUMNS = ["max_missing_gap", "sum_missing"]
REQUIRED_COLUMNS = [
    "entry_id",
    "split",
    "synthetic",
    "non_redundant",
    "redundancy_cluster",
    "pdb_id",
    "H_sequence",
]


def normalize_metadata(df: pd.DataFrame, *, drop_deprecated: bool = True) -> pd.DataFrame:
    """Normalize SABLE metadata dtypes and remove deprecated columns.

    CSV does not preserve nullable booleans/floats, so this function should be
    used by both release-generation scripts and runtime loaders.
    """
    df = df.copy()

    if drop_deprecated:
        df = df.drop(columns=[c for c in DEPRECATED_COLUMNS if c in df.columns])

    for col in FLOAT_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].replace(NA_VALUES, pd.NA), errors="coerce")

    for col in INT_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].replace(NA_VALUES, pd.NA), errors="coerce").astype("Int64")

    for col in BOOL_COLUMNS:
        if col in df.columns:
            normalized = (
                df[col]
                .replace({
                    "True": True,
                    "False": False,
                    "true": True,
                    "false": False,
                    "TRUE": True,
                    "FALSE": False,
                    "1": True,
                    "0": False,
                    "yes": True,
                    "no": False,
                    "unknown": pd.NA,
                    "Unknown": pd.NA,
                    "UNKNOWN": pd.NA,
                    "": pd.NA,
                })
                .astype("boolean")
            )
            df[col] = normalized

    if "entry_id" in df.columns:
        df["entry_id"] = df["entry_id"].astype("string")
    if "pdb_id" in df.columns:
        df["pdb_id"] = df["pdb_id"].astype("string").str.lower()
    if "split" in df.columns:
        df["split"] = df["split"].astype("string").str.lower()

    return df


def validate_metadata(df: pd.DataFrame) -> list[str]:
    """Return warnings for metadata issues that should be checked."""
    warnings: list[str] = []
    missing_required = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_required:
        warnings.append(f"Missing required columns: {missing_required}")
        return warnings

    if df["entry_id"].isna().any():
        warnings.append("Some entry_id values are missing.")
    if not df["entry_id"].is_unique:
        examples = df.loc[df["entry_id"].duplicated(), "entry_id"].head(10).tolist()
        warnings.append(f"entry_id must be unique. Example duplicates: {examples}")

    allowed_splits = {"train", "test"}
    splits = set(df["split"].dropna().astype(str).str.lower())
    unexpected = sorted(splits - allowed_splits)
    if unexpected:
        warnings.append(f"Unexpected split values: {unexpected}; expected train/test.")

    if "structure_path" in df.columns and df["structure_path"].isna().all():
        warnings.append("structure_path column exists but all values are missing.")

    for chain in ("H", "L"):
        for region in REGIONS:
            idx_col = f"{chain}_{region}_indices"
            seq_col = f"{chain}_{region}_sequence"
            if idx_col not in df.columns:
                warnings.append(f"Missing expected region index column: {idx_col}")
            if seq_col not in df.columns:
                warnings.append(f"Missing expected region sequence column: {seq_col}")

    return warnings


def load_metadata(
    root_or_file: str | Path,
    *,
    prefer_parquet: bool = True,
    normalize: bool = True,
) -> pd.DataFrame:
    """Load SABLE metadata from a release tree, metadata directory, or file.

    Parameters
    ----------
    root_or_file:
        Either a release tree root, a metadata directory, metadata.csv, or
        metadata.parquet.
    prefer_parquet:
        If a directory/root is provided, read metadata.parquet when available.
    normalize:
        Apply dtype normalization and remove deprecated columns.
    """
    path = Path(root_or_file).expanduser()

    if path.is_file():
        metadata_path = path
    else:
        candidates: list[Path] = []
        metadata_dir = path / "metadata" if (path / "metadata").exists() else path
        if prefer_parquet:
            candidates.append(metadata_dir / "metadata.parquet")
        candidates.append(metadata_dir / "metadata.csv")
        candidates.append(metadata_dir / "metadata.parquet")
        metadata_path = next((p for p in candidates if p.exists()), None)  # type: ignore[assignment]
        if metadata_path is None:
            raise FileNotFoundError(f"Could not find metadata.csv or metadata.parquet under {path}")

    if metadata_path.suffix == ".parquet":
        df = pd.read_parquet(metadata_path)
    else:
        df = pd.read_csv(metadata_path, na_values=NA_VALUES, keep_default_na=True)

    return normalize_metadata(df) if normalize else df


def metadata_summary(df: pd.DataFrame) -> dict[str, Any]:
    train = df[df["split"].astype(str).str.lower() == "train"] if "split" in df.columns else df.iloc[0:0]
    synthetic = train[train.get("synthetic", False).fillna(False).astype(bool)] if "synthetic" in train.columns else train.iloc[0:0]
    experimental = train[~train.get("synthetic", False).fillna(False).astype(bool)] if "synthetic" in train.columns else train
    non_redundant = experimental[experimental.get("non_redundant", False).fillna(False).astype(bool)] if "non_redundant" in experimental.columns else experimental.iloc[0:0]
    test = df[df["split"].astype(str).str.lower() == "test"] if "split" in df.columns else df.iloc[0:0]
    return {
        "total_entries": int(len(df)),
        "source_pdb_ids": int(df["pdb_id"].nunique()) if "pdb_id" in df.columns else None,
        "train_entries": int(len(train)),
        "test_entries": int(len(test)),
        "experimental_train_entries": int(len(experimental)),
        "synthetic_train_entries": int(len(synthetic)),
        "experimental_non_redundant_train_entries": int(len(non_redundant)),
    }
