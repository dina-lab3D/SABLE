from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable

import pandas as pd
import numpy as np
from torch.utils.data import Dataset

from .antibody import Antibody
from .constants import ALLOWED_SPLITS, DEFAULT_VERSION
from .download import prepare_dataset
from .metadata import load_metadata, validate_metadata
from .release import release_prefix
from .collate import collate_antibodies
from .utils import contains_aa_antigen, safe_str_list


class SableDataset:
    """Map-style access to a local or downloadable SABLE release.

    Parameters
    ----------
    root:
        Directory containing ``sable_v<version>/`` or a cache directory where it
        should be downloaded/extracted.
    split:
        Optional split filter: ``train`` or ``test``.
    experimental:
        Include experimental entries. Set to false to keep only synthetic
        entries.
    synthetic:
        Include synthetic entries. Set to false to keep only experimental
        entries.
    non_redundant:
        Keep only rows whose ``non_redundant`` metadata flag is true.
    has_antigen_only:
        Keep only entries with an antigen annotation.
    has_aa_antigen_only:
        Keep only entries whose antigen type includes protein or peptide.
    download:
        Download and extract from Zenodo before loading.
    overwrite:
        Re-download and re-extract the release even if a complete local copy
        already exists.
    include_structures:
        Download structure archives when ``download`` is true.
    record_id:
        Override the Zenodo record for the requested dataset version.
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
        overwrite: bool = False,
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
                overwrite=overwrite,
                include_structures=include_structures,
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
            if split_norm not in ALLOWED_SPLITS:
                raise ValueError(f"Invalid SABLE split: {split}, allowed splits are: {ALLOWED_SPLITS}")
            self.df = self.df[self.df["split"].astype(str).str.lower() == split_norm]


        self.df = self._filter_subset(self.df, experimental, synthetic, non_redundant, has_antigen_only, has_aa_antigen_only)
        self.df = self.df.reset_index(drop=True)

    @staticmethod
    def _filter_subset(
        df: pd.DataFrame,
        experimental: bool,
        synthetic: bool,
        non_redundant: bool,
        has_antigen_only: bool,
        has_aa_antigen_only: bool,
    ) -> pd.DataFrame:


        mask = np.array([True] * len(df))
        if not experimental:
            no_experimental_subset = (df["synthetic"].fillna(False).astype(bool))
            mask = mask & no_experimental_subset
        if not synthetic:
            no_synthetic_subset = (~df["synthetic"].fillna(False).astype(bool))  # Only experimental
            mask = mask & no_synthetic_subset
        if has_antigen_only and "has_antigen" in df.columns:
            has_antigen_only_subset = (df["has_antigen"].fillna(False).astype(bool))
            mask = mask & has_antigen_only_subset
        if has_aa_antigen_only and "antigen_type" in df.columns:
            has_aa_antigen_only_subset = np.array([contains_aa_antigen(safe_str_list(ag_type)) for ag_type in df["antigen_type"]])
            mask = mask & has_aa_antigen_only_subset
        if non_redundant:
            non_redundant_subset = (df["non_redundant"].fillna(False).astype(bool))
            mask = mask & non_redundant_subset


        return df[mask]

    def __len__(self) -> int:
        """Return the number of entries after all filters are applied."""
        return len(self.df)

    def __getitem__(self, idx: int):
        """Return an :class:`Antibody` or the transformed sample at ``idx``."""
        row = self.df.iloc[idx].to_dict()
        antibody = Antibody(row, root=self.release_root)
        if self.transform is not None:
            return self.transform(antibody)
        return antibody

    @property
    def entry_ids(self) -> list[str]:
        """Entry identifiers in dataset order."""
        return self.df["entry_id"].astype(str).tolist()

    def get_by_entry_id(self, entry_id: str):
        """Return the first sample whose ``entry_id`` matches ``entry_id``."""
        matches = self.df.index[self.df["entry_id"].astype(str) == entry_id].tolist()
        if not matches:
            raise KeyError(entry_id)
        return self[matches[0]]

    def iter_antibodies(self) -> Iterable[Antibody]:
        """Yield raw :class:`Antibody` objects regardless of any transform."""
        for i in range(len(self)):
            item = self[i]
            if isinstance(item, Antibody):
                yield item
            else:
                yield Antibody(self.df.iloc[i].to_dict(), root=self.release_root)

    def to_dataframe(self) -> pd.DataFrame:
        """Return a copy of the filtered metadata table."""
        return self.df.copy()

    @staticmethod
    def collate_fn(batch):
        """Collate transformed SABLE samples with :func:`collate_antibodies`."""
        return collate_antibodies(batch)


class TorchSableDataset(SableDataset, Dataset):
    """PyTorch Dataset subclass for SABLE."""


AntibodyDataset = TorchSableDataset
