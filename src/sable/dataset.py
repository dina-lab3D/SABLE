from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable

import pandas as pd

from .antibody import Antibody
from .constants import DEFAULT_VERSION
from .download import prepare_dataset
from .metadata import load_metadata, validate_metadata
from .release import release_prefix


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
        ``experimental_redundant_only``.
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
        subset: str | None = None,
        version: str = DEFAULT_VERSION,
        download: bool = False,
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
                record_id=record_id or "REPLACE",
                zenodo_upload=zenodo_upload,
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
            self.df = self.df[self.df["split"].astype(str).str.lower() == split_norm]

        if subset is not None:
            self.df = self._filter_subset(self.df, subset)

        self.df = self.df.reset_index(drop=True)

    @staticmethod
    def _filter_subset(df: pd.DataFrame, subset: str) -> pd.DataFrame:
        subset = subset.lower()
        if subset == "experimental":
            return df[(df["split"].astype(str).str.lower() == "train") & (~df["synthetic"].fillna(False).astype(bool))]
        if subset == "synthetic":
            return df[(df["split"].astype(str).str.lower() == "train") & (df["synthetic"].fillna(False).astype(bool))]
        if subset == "experimental_non_redundant":
            return df[
                (df["split"].astype(str).str.lower() == "train")
                & (~df["synthetic"].fillna(False).astype(bool))
                & (df["non_redundant"].fillna(False).astype(bool))
            ]
        if subset == "experimental_redundant_only":
            return df[
                (df["split"].astype(str).str.lower() == "train")
                & (~df["synthetic"].fillna(False).astype(bool))
                & (~df["non_redundant"].fillna(False).astype(bool))
            ]
        raise ValueError(
            "Unknown subset. Expected one of: experimental, synthetic, "
            "experimental_non_redundant, experimental_redundant_only."
        )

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
        from .collate import collate_antibodies

        return collate_antibodies(batch)


def make_torch_dataset_class():
    from torch.utils.data import Dataset

    class TorchSableDataset(SableDataset, Dataset):
        pass

    return TorchSableDataset
