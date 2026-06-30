from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable

import pandas as pd
import numpy as np
from torch.utils.data import Dataset

from .antibody import Antibody
from .constants import DEFAULT_VERSION, ALLOWED_SPLITS
from .download import prepare_dataset
from .metadata import load_metadata, validate_metadata
from .release import release_prefix
from .collate import collate_antibodies
from .utils import safe_str, safe_str_list, contains_aa_antigen


class SableDataset:
    """Map-style SABLE dataset.

    Parameters
    ----------
    root:
        Directory containing ``sable_v<version>/`` or a cache directory where it
        should be downloaded/extracted.
    split:
        Optional split filter: ``train`` or ``test``.
    subset:
        Optional train subset filter. Supported values: ``experimental``,
        ``synthetic``, ``experimental_non_redundant``,
        ``experimental_non_redundant_synthetic``.
    download:
        Download and extract from Zenodo before loading.
    zenodo_upload:
        Local flat Zenodo-upload directory. Useful for development and tests.
    transform:
        Callable receiving an :class:`sable.Antibody` and returning any sample.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        split: str | None = None,
        experimental: bool = True,
        synthetic: bool = True,
        non_redundant: bool = False,
        has_antigen_only: bool = False,
        has_aa_antigen_only: bool = False,
        version: str = DEFAULT_VERSION,
        download: bool = False,
        overwrie: bool = False,
        include_structures: bool = True,
        record_id: str | None = None,
        zenodo_upload: str | Path | None = None,
        transform: Callable[[Antibody], Any] | None = None,
        prefer_parquet: bool = True,
        validate: bool = True,
    ):
        self.cache_root = Path(root).expanduser()
        self.version = version
        self.transform = transform

        if download:
            self.release_root = prepare_dataset(
                self.cache_root,
                version=version,
                record_id=record_id,
                zenodo_upload=zenodo_upload,
                overwrite=overwtire,
                include_structures=include_structures
            )
        else:
            candidate = self.cache_root / release_prefix(version)
            self.release_root = candidate if candidate.exists() else self.cache_root

        self.df = load_metadata(self.release_root, prefer_parquet=prefer_parquet)
        if validate:
            warnings = validate_metadata(self.df)
            critical = [w for w in warnings if w.startswith("Missing required") or "entry_id must be unique" in w]
            if critical:
                raise ValueError("Invalid SABLE metadata:\n" + "\n".join(critical))

        if split is not None:
            split_norm = split.lower()
            if split_norm not in ALLOWED_SPLITS :
                raise ValueError(f"Invalid SABLE split: {split}, allowd splits are: {ALLOWED_SPLITS}")
            self.df = self.df[self.df["split"].astype(str).str.lower() == split_norm]


        self.df = self._filter_subset(self.df, experimental, synthetic, non_redundant, has_antigen_only, has_aa_antigen_only)
        self.df = self.df.reset_index(drop=True)

    @staticmethod
    def _filter_subset(df: pd.DataFrame, experimental: bool, synthetic: bool, non_redundant: bool, has_antigen_only : bool, has_aa_antigen_only : bool) -> pd.DataFrame:


        filter = np.array([True] * len(df))
        if not experimental:
            no_experimental_subset = (df["synthetic"].fillna(False).astype(bool))
            filter = filter & no_experimental_subset
            #df = df[no_experimental_subset].reset_index(drop=True)
        if not synthetic:
            no_synthetic_subset = (~df["synthetic"].fillna(False).astype(bool))  # Only experimental
            filter = filter & no_synthetic_subset

            #df = df[no_synthetic_subset].reset_index(drop=True)
        if has_antigen_only:
            has_antigen_only_subset = (df["has_antigen"].fillna(False).astype(bool))
            filter = filter & has_antigen_only_subset

            #df = df[has_antigen_only_subset].reset_index(drop=True)
        if has_aa_antigen_only:
            has_aa_antigen_only_subset = np.array([contains_aa_antigen(safe_str_list(ag_type)) for ag_type in df["antigen_type"]])
            filter = filter & has_aa_antigen_only_subset

            #df = df[has_aa_antigen_only_subset].reset_index(drop=True)
        if non_redundant:
            non_redundant_subset = (df["non_redundant"].fillna(False).astype(bool))
            filter = filter & non_redundant_subset

            #df = df[non_redundant_subset].reset_index(drop=True)


        return df[filter]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx].to_dict()
        antibody = Antibody(row, root=self.release_root)
        if self.transform is not None:
            return self.transform(antibody)
        return antibody

    @property
    def entry_ids(self) -> list[str]:
        return self.df["entry_id"].astype(str).tolist()

    def get_by_entry_id(self, entry_id: str):
        matches = self.df.index[self.df["entry_id"].astype(str) == entry_id].tolist()
        if not matches:
            raise KeyError(entry_id)
        return self[matches[0]]

    def iter_antibodies(self) -> Iterable[Antibody]:
        for i in range(len(self)):
            item = self[i]
            if isinstance(item, Antibody):
                yield item
            else:
                yield Antibody(self.df.iloc[i].to_dict(), root=self.release_root)

    def to_dataframe(self) -> pd.DataFrame:
        return self.df.copy()

    @staticmethod
    def collate_fn(batch):
        return collate_antibodies(batch)


class TorchSableDataset(SableDataset, Dataset):
    """PyTorch Dataset subclass for SABLE."""
    pass