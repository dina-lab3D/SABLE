from __future__ import annotations

import argparse
import json

from .constants import DEFAULT_VERSION, DEFAULT_ZENODO_RECORD_ID
from .download import prepare_dataset
from .release import extract_release_tree
from .statistics import dataset_statistics, format_dataset_statistics
from .validation import validate_release_tree, validate_zenodo_upload


def download_main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Download and prepare SABLE from Zenodo.")
    parser.add_argument("--root", required=True, help="Cache/output root directory.")
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument("--record-id", default=DEFAULT_ZENODO_RECORD_ID, help="Zenodo record ID.")
    parser.add_argument("--zenodo-upload", default=None, help="Local flat Zenodo files instead of downloading.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    path = prepare_dataset(
        args.root,
        version=args.version,
        record_id=args.record_id,
        zenodo_upload=args.zenodo_upload,
        overwrite=args.overwrite,
    )
    print(path)


def extract_main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Extract SABLE release tree from flat Zenodo files.")
    parser.add_argument("--zenodo-upload", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    path = extract_release_tree(args.zenodo_upload, args.out, version=args.version, overwrite=args.overwrite)
    print(path)


def validate_main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Validate a SABLE release tree or flat Zenodo upload.")
    parser.add_argument("path")
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument("--zenodo-upload", action="store_true")
    parser.add_argument("--allow-missing-structures", action="store_true")
    parser.add_argument(
        "--check-antigen-sequences",
        action="store_true",
        help=(
            "Compare every released antigen_sequence with the sequence reconstructed "
            "from the processed structure. This scans the complete release."
        ),
    )
    args = parser.parse_args(argv)
    if args.zenodo_upload:
        report = validate_zenodo_upload(args.path, version=args.version)
    else:
        report = validate_release_tree(
            args.path,
            require_structures=not args.allow_missing_structures,
            check_antigen_sequences=args.check_antigen_sequences,
        )
    print(json.dumps(report, indent=2))


def summary_main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Summarize a SABLE release tree or metadata file.")
    parser.add_argument("path", help="Release tree, metadata directory, metadata.csv, or metadata.parquet.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    parser.add_argument("--csv", action="store_true", help="Prefer metadata.csv over metadata.parquet.")
    parser.add_argument("--check-structures", action="store_true", help="Count existing/missing structure paths.")
    parser.add_argument("--top-n", type=int, default=20, help="Maximum categories to show for long counts.")
    args = parser.parse_args(argv)

    report = dataset_statistics(
        args.path,
        prefer_parquet=not args.csv,
        check_structures=args.check_structures,
        top_n=args.top_n,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_dataset_statistics(report))
