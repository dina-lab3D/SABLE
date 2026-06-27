from __future__ import annotations

from typing import Any


def _is_tensor(x: Any) -> bool:
    try:
        import torch

        return isinstance(x, torch.Tensor)
    except Exception:
        return False


def pad_tensor_batch(tensors, pad_value: float = 0.0):
    import torch

    if not tensors:
        return torch.empty(0), torch.empty(0, dtype=torch.bool)
    max_shape = [max(t.shape[dim] for t in tensors) for dim in range(tensors[0].ndim)]
    out = tensors[0].new_full((len(tensors), *max_shape), pad_value)
    mask = torch.zeros((len(tensors), max_shape[0]), dtype=torch.bool)
    for i, tensor in enumerate(tensors):
        slices = tuple(slice(0, n) for n in tensor.shape)
        out[(i, *slices)] = tensor
        if tensor.ndim >= 1:
            mask[i, : tensor.shape[0]] = True
    return out, mask


def collate_antibodies(batch: list[Any]) -> dict[str, Any]:
    """Collate SABLE samples into a batch.

    Handles dictionary samples returned by ToCACoords/ToBackboneAtoms and keeps
    metadata as a list. Variable-length coordinate arrays are padded on the
    residue dimension.
    """
    if not batch:
        return {}

    if not isinstance(batch[0], dict):
        return {"items": batch}

    result: dict[str, Any] = {}
    keys = set().union(*(item.keys() for item in batch))
    for key in keys:
        values = [item.get(key) for item in batch]
        if key == "coords" and all(_is_tensor(v) for v in values):
            result["coords"], result["residue_mask"] = pad_tensor_batch(values)
        elif key == "atom_mask" and all(_is_tensor(v) for v in values):
            result["atom_mask"], _ = pad_tensor_batch(values, pad_value=0)
        else:
            result[key] = values
    return result
