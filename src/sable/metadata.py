from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .constants import NA_VALUES, REGIONS
from .utils import safe_aligned_str_list, safe_str_list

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
    "antigen_ptm",
    "antigen_iptm",
    "antigen_min_pae",
    "ranking_score",
    "fraction_disordered",
    "closest_train_blast_pident",
    "closest_train_blast_evalue",
    "closest_train_blast_bitscore",
    "closest_train_blast_shorter_cov",
    "closest_train_h_cdr3_distance",
    "closest_train_seq_identity",
    "closest_synthetic_blast_pident",
    "closest_synthetic_blast_evalue",
    "closest_synthetic_blast_bitscore",
    "closest_synthetic_blast_shorter_cov",
    "closest_synthetic_h_cdr3_distance",
    "closest_synthetic_seq_identity",
]
INT_COLUMNS = ["max_missing_gap", "sum_missing"]

LEGACY_H_CDR3_COLUMN_ALIASES = {
    "closest_train_by_cdr3_edit_distance": "closest_train_by_h_cdr3_distance",
    "closest_train_cdr3_edit_distance": "closest_train_h_cdr3_distance",
    "closest_synthetic_by_cdr3_edit_distance": "closest_synthetic_by_h_cdr3_distance",
    "closest_synthetic_cdr3_edit_distance": "closest_synthetic_h_cdr3_distance",
}



def _normalize_numeric_missing(value: Any) -> Any:
    if isinstance(value, str) and value.strip() in NA_VALUES:
        return pd.NA
    return value

REQUIRED_COLUMNS = [
    "entry_id",
    "split",
    "synthetic",
    "non_redundant",
    "redundancy_cluster",
    "pdb_id",
    "H_sequence",
    "antigen_sequence",
    "antigen_ptm",
    "antigen_iptm",
    "antigen_min_pae",
    "closest_train_by_h_cdr3_distance",
    "closest_train_h_cdr3_distance",
    "closest_synthetic_by_h_cdr3_distance",
    "closest_synthetic_h_cdr3_distance",
]


def _migrate_legacy_h_cdr3_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename old edit-distance columns to the v0.2 HCDR3 terminology."""
    migrated = df.copy()
    for old_name, new_name in LEGACY_H_CDR3_COLUMN_ALIASES.items():
        if old_name not in migrated.columns:
            continue
        if new_name not in migrated.columns:
            migrated = migrated.rename(columns={old_name: new_name})
            continue

        old_values = migrated[old_name]
        new_values = migrated[new_name]
        both = old_values.notna() & new_values.notna()
        if old_name.endswith("_distance"):
            old_comparable = pd.to_numeric(old_values, errors="coerce")
            new_comparable = pd.to_numeric(new_values, errors="coerce")
            conflicts = both & ~old_comparable.eq(new_comparable)
        else:
            conflicts = both & old_values.astype("string").ne(new_values.astype("string"))
        if bool(conflicts.any()):
            examples = (
                migrated.loc[conflicts, "entry_id"].astype(str).head(10).tolist()
                if "entry_id" in migrated.columns
                else []
            )
            raise ValueError(
                f"Conflicting values in {old_name!r} and {new_name!r}. "
                f"Example entry IDs: {examples}"
            )
        migrated[new_name] = new_values.where(new_values.notna(), old_values)
        migrated = migrated.drop(columns=[old_name])
    return migrated


def normalize_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize SABLE v0.2 metadata dtypes and legacy column names."""
    df = _migrate_legacy_h_cdr3_columns(df)

    for col in FLOAT_COLUMNS:
        if col in df.columns:
            values = df[col]
            if not pd.api.types.is_numeric_dtype(values.dtype):
                values = values.map(_normalize_numeric_missing)
            df[col] = pd.to_numeric(values, errors="coerce").astype("Float64")

    for col in INT_COLUMNS:
        if col in df.columns:
            values = df[col]
            if not pd.api.types.is_numeric_dtype(values.dtype):
                values = values.map(_normalize_numeric_missing)
            df[col] = pd.to_numeric(values, errors="coerce").astype("Int64")

    for col in BOOL_COLUMNS:
        if col in df.columns:
            df[col] = (
                df[col]
                .replace(
                    {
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
                    }
                )
                .astype("boolean")
            )

    if "entry_id" in df.columns:
        df["entry_id"] = df["entry_id"].astype("string").str.strip()
    if "pdb_id" in df.columns:
        df["pdb_id"] = df["pdb_id"].astype("string").str.lower()
    if "split" in df.columns:
        df["split"] = df["split"].astype("string").str.lower()
    if "antigen_sequence" in df.columns:
        df["antigen_sequence"] = df["antigen_sequence"].astype("string")

    return df


def _validate_antigen_sequence_alignment(df: pd.DataFrame) -> list[str]:
    warnings: list[str] = []
    if "antigen_chain_id" not in df.columns or "antigen_sequence" not in df.columns:
        return warnings
    mismatches: list[str] = []
    missing_for_antigen: list[str] = []
    unexpected_without_antigen: list[str] = []
    for _, row in df.iterrows():
        entry_id = str(row.get("entry_id", ""))
        chain_ids = safe_str_list(row.get("antigen_chain_id"))
        sequences = safe_aligned_str_list(row.get("antigen_sequence"))
        has_antigen = bool(row.get("has_antigen", False)) if not pd.isna(row.get("has_antigen", pd.NA)) else bool(chain_ids)
        if chain_ids and len(sequences) != len(chain_ids):
            mismatches.append(entry_id)
        if has_antigen and chain_ids and (not sequences or any(not item for item in sequences)):
            missing_for_antigen.append(entry_id)
        if not has_antigen and any(sequences):
            unexpected_without_antigen.append(entry_id)
    if mismatches:
        warnings.append(
            "antigen_sequence must contain one pipe-aligned value per antigen_chain_id. "
            f"Examples: {mismatches[:10]}"
        )
    if missing_for_antigen:
        warnings.append(
            "Some antigen-bearing entries have an incomplete antigen_sequence. "
            f"Examples: {missing_for_antigen[:10]}"
        )
    if unexpected_without_antigen:
        warnings.append(
            "Some has_antigen=False entries contain antigen_sequence values. "
            f"Examples: {unexpected_without_antigen[:10]}"
        )
    return warnings


def _validate_antigen_confidence(df: pd.DataFrame) -> list[str]:
    warnings: list[str] = []
    required = ["antigen_ptm", "antigen_iptm", "antigen_min_pae"]
    if any(column not in df.columns for column in required) or "synthetic" not in df.columns:
        return warnings
    synthetic = df["synthetic"].fillna(False).astype(bool)
    experimental = ~synthetic
    for column in required:
        missing = synthetic & df[column].isna()
        if bool(missing.any()):
            warnings.append(
                f"Synthetic entries are missing {column}. Examples: "
                f"{df.loc[missing, 'entry_id'].astype(str).head(10).tolist()}"
            )
        populated_experimental = experimental & df[column].notna()
        if bool(populated_experimental.any()):
            warnings.append(
                f"Experimental entries should have missing {column}. Examples: "
                f"{df.loc[populated_experimental, 'entry_id'].astype(str).head(10).tolist()}"
            )
    for column in ("antigen_ptm", "antigen_iptm"):
        invalid = df[column].notna() & ~df[column].between(0.0, 1.0, inclusive="both")
        if bool(invalid.any()):
            warnings.append(f"{column} must be in [0, 1].")
    invalid_pae = df["antigen_min_pae"].notna() & (df["antigen_min_pae"] < 0)
    if bool(invalid_pae.any()):
        warnings.append("antigen_min_pae must be non-negative.")
    below_threshold = synthetic & df["antigen_iptm"].notna() & (df["antigen_iptm"] < 0.8)
    if bool(below_threshold.any()):
        warnings.append(
            "Synthetic entries must satisfy the release-selection criterion "
            "antigen_iptm >= 0.8. Examples: "
            f"{df.loc[below_threshold, 'entry_id'].astype(str).head(10).tolist()}"
        )
    return warnings


def validate_metadata(df: pd.DataFrame) -> list[str]:
    """Return warnings for metadata issues that should be checked."""
    warnings: list[str] = []
    missing_required = [column for column in REQUIRED_COLUMNS if column not in df.columns]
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

    warnings.extend(_validate_antigen_sequence_alignment(df))
    warnings.extend(_validate_antigen_confidence(df))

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
    """Load SABLE metadata from a release tree, metadata directory, or file."""
    path = Path(root_or_file).expanduser()

    if path.is_file():
        metadata_path = path
    else:
        metadata_dir = path / "metadata" if (path / "metadata").exists() else path
        candidates: list[Path] = []
        if prefer_parquet:
            candidates.append(metadata_dir / "metadata.parquet")
        candidates.extend([metadata_dir / "metadata.csv", metadata_dir / "metadata.parquet"])
        metadata_path = next((candidate for candidate in candidates if candidate.exists()), None)  # type: ignore[assignment]
        if metadata_path is None:
            raise FileNotFoundError(f"Could not find metadata.csv or metadata.parquet under {path}")

    if metadata_path.suffix == ".parquet":
        df = pd.read_parquet(metadata_path)
    else:
        df = pd.read_csv(
            metadata_path,
            na_values=NA_VALUES,
            keep_default_na=True,
            low_memory=False,
        )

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
        "antigen_sequence_entries": int(df["antigen_sequence"].notna().sum()) if "antigen_sequence" in df.columns else 0,
    }
