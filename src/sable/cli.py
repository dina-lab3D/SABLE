from __future__ import annotations

import argparse
import json

from .constants import DEFAULT_VERSION
from .download import prepare_dataset
from .release import extract_release_tree
from .validation import validate_release_tree, validate_zenodo_upload


def download_main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Download and prepare SABLE from Zenodo.")
    parser.add_argument("--root", required=True, help="Cache/output root directory.")
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument("--record-id", required=True, help="Zenodo record ID.")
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
    args = parser.parse_args(argv)
    if args.zenodo_upload:
        report = validate_zenodo_upload(args.path, version=args.version)
    else:
        report = validate_release_tree(args.path, require_structures=not args.allow_missing_structures)
    print(json.dumps(report, indent=2))
