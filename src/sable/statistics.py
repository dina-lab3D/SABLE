from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .metadata import load_metadata, metadata_summary
from .utils import contains_aa_antigen, safe_str, safe_str_list


def _value_counts(df: pd.DataFrame, column: str, *, top_n: int | None = None) -> dict[str, int]:
    if column not in df.columns:
        return {}
    counts = df[column].dropna().astype(str).replace("", pd.NA).dropna().value_counts()
    if top_n is not None:
        counts = counts.head(top_n)
    return {str(key): int(value) for key, value in counts.items()}


def _split_value_counts(df: pd.DataFrame, column: str, *, top_n: int | None = None) -> dict[str, int]:
    if column not in df.columns:
        return {}
    values: list[str] = []
    for raw in df[column]:
        values.extend(safe_str_list(raw))
    counts = pd.Series(values, dtype="string").replace("", pd.NA).dropna().value_counts()
    if top_n is not None:
        counts = counts.head(top_n)
    return {str(key): int(value) for key, value in counts.items()}


def _numeric_summary(df: pd.DataFrame, column: str) -> dict[str, float | int | None]:
    if column not in df.columns:
        return {}
    values = pd.to_numeric(df[column], errors="coerce").dropna()
    if values.empty:
        return {"count": 0, "min": None, "median": None, "mean": None, "max": None}
    return {
        "count": int(values.count()),
        "min": float(values.min()),
        "median": float(values.median()),
        "mean": float(values.mean()),
        "max": float(values.max()),
    }


def _bool_count(df: pd.DataFrame, column: str) -> int:
    if column not in df.columns:
        return 0
    return int(df[column].fillna(False).astype(bool).sum())


def _bool_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series([False] * len(df), index=df.index)
    return df[column].fillna(False).astype(bool)


def _structure_root(path: Path) -> Path | None:
    if path.is_file():
        return path.parent.parent if path.parent.name == "metadata" else path.parent
    if path.is_dir():
        return path.parent if path.name == "metadata" else path
    return None


def _structure_counts(df: pd.DataFrame, root: str | Path | None = None) -> dict[str, int]:
    if "structure_path" not in df.columns:
        return {"annotated": 0}
    paths = [safe_str(value) for value in df["structure_path"]]
    annotated = [path for path in paths if path]
    counts = {"annotated": len(annotated)}
    if root is not None:
        root_path = Path(root).expanduser()
        counts["existing"] = sum((root_path / path).exists() for path in annotated)
        counts["missing"] = counts["annotated"] - counts["existing"]
    return counts


def dataset_statistics(
    root_or_file: str | Path,
    *,
    prefer_parquet: bool = True,
    check_structures: bool = False,
    top_n: int = 20,
) -> dict[str, Any]:
    """Return a structured statistics report for a SABLE metadata table."""
    df = load_metadata(root_or_file, prefer_parquet=prefer_parquet)
    path = Path(root_or_file).expanduser()
    root_for_structures = _structure_root(path) if check_structures else None

    train = df[df["split"].astype(str).str.lower() == "train"] if "split" in df.columns else df.iloc[0:0]
    synthetic_mask = _bool_series(df, "synthetic")
    train_synthetic_mask = _bool_series(train, "synthetic")
    experimental = df[~synthetic_mask]
    synthetic = df[synthetic_mask]
    train_experimental = train[~train_synthetic_mask]
    train_synthetic = train[train_synthetic_mask]

    has_aa_antigen = (
        df["antigen_type"].map(lambda value: contains_aa_antigen(safe_str_list(value)))
        if "antigen_type" in df.columns
        else pd.Series([False] * len(df), index=df.index)
    )

    return {
        "path": str(path),
        "total_entries": int(len(df)),
        "summary": metadata_summary(df),
        "split_counts": _value_counts(df, "split"),
        "source_pdb_ids": int(df["pdb_id"].nunique()) if "pdb_id" in df.columns else None,
        "experimental_entries": int(len(experimental)),
        "synthetic_entries": int(len(synthetic)),
        "train_experimental_entries": int(len(train_experimental)),
        "train_synthetic_entries": int(len(train_synthetic)),
        "non_redundant_entries": _bool_count(df, "non_redundant"),
        "has_antigen_entries": _bool_count(df, "has_antigen"),
        "has_aa_antigen_entries": int(has_aa_antigen.sum()),
        "antigen_type_counts": _split_value_counts(df, "antigen_type", top_n=top_n),
        "antigen_name_counts": _split_value_counts(df, "antigen_name", top_n=top_n),
        "antibody_type_counts": _value_counts(df, "antibody_type", top_n=top_n),
        "method_counts": _value_counts(df, "method", top_n=top_n),
        "resolution": _numeric_summary(df, "resolution"),
        "ptm": _numeric_summary(df, "ptm"),
        "iptm": _numeric_summary(df, "iptm"),
        "antigen_ptm": _numeric_summary(df, "antigen_ptm"),
        "antigen_iptm": _numeric_summary(df, "antigen_iptm"),
        "antigen_min_pae": _numeric_summary(df, "antigen_min_pae"),
        "antigen_sequence_annotated": int(
            df["antigen_sequence"].fillna("").astype(str).str.len().gt(0).sum()
        ) if "antigen_sequence" in df.columns else 0,
        "missing_residues": {
            "has_missing_in_cdrs": _bool_count(df, "has_missing_in_cdrs"),
            "max_missing_gap": _numeric_summary(df, "max_missing_gap"),
            "sum_missing": _numeric_summary(df, "sum_missing"),
        },
        "chains": {
            "heavy_chain_annotated": int(df["H_chain_id"].notna().sum()) if "H_chain_id" in df.columns else 0,
            "light_chain_annotated": int(df["L_chain_id"].notna().sum()) if "L_chain_id" in df.columns else 0,
            "heavy_sequence_annotated": int(df["H_sequence"].notna().sum()) if "H_sequence" in df.columns else 0,
            "light_sequence_annotated": int(df["L_sequence"].notna().sum()) if "L_sequence" in df.columns else 0,
        },
        "structures": _structure_counts(df, root_for_structures),
    }


def format_dataset_statistics(report: dict[str, Any]) -> str:
    """Format a dataset statistics report for terminal output."""
    lines = [
        f"SABLE dataset summary: {report['path']}",
        f"Total entries: {report['total_entries']}",
        f"Source PDB IDs: {report.get('source_pdb_ids')}",
        "",
        "Splits:",
    ]
    for split, count in report["split_counts"].items():
        lines.append(f"  {split}: {count}")
    lines.extend(
        [
            "",
            "Core subsets:",
            f"  experimental: {report['experimental_entries']}",
            f"  synthetic: {report['synthetic_entries']}",
            f"  train experimental: {report['train_experimental_entries']}",
            f"  train synthetic: {report['train_synthetic_entries']}",
            f"  non-redundant: {report['non_redundant_entries']}",
            f"  has antigen: {report['has_antigen_entries']}",
            f"  has protein/peptide antigen: {report['has_aa_antigen_entries']}",
            "",
            "Antigen types:",
        ]
    )
    for antigen_type, count in report["antigen_type_counts"].items():
        lines.append(f"  {antigen_type}: {count}")
    lines.extend(["", "Antibody types:"])
    for antibody_type, count in report["antibody_type_counts"].items():
        lines.append(f"  {antibody_type}: {count}")
    lines.extend(["", "Methods:"])
    for method, count in report["method_counts"].items():
        lines.append(f"  {method}: {count}")
    resolution = report["resolution"]
    if resolution:
        lines.extend(
            [
                "",
                "Resolution:",
                f"  count: {resolution['count']}",
                f"  min/median/mean/max: {resolution['min']} / {resolution['median']} / {resolution['mean']} / {resolution['max']}",
            ]
        )
    lines.extend(["", "Synthetic antigen confidence:"])
    for key in ("antigen_ptm", "antigen_iptm", "antigen_min_pae"):
        summary = report.get(key, {})
        if summary:
            lines.append(
                f"  {key}: n={summary['count']}, min/median/mean/max="
                f"{summary['min']} / {summary['median']} / {summary['mean']} / {summary['max']}"
            )
    structures = report["structures"]
    lines.extend(["", "Structures:", f"  annotated paths: {structures.get('annotated', 0)}"])
    if "existing" in structures:
        lines.append(f"  existing paths: {structures['existing']}")
        lines.append(f"  missing paths: {structures['missing']}")
    return "\n".join(lines)


__all__ = ["dataset_statistics", "format_dataset_statistics"]
