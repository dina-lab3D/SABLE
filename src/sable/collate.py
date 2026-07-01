from __future__ import annotations
import torch
from typing import Any


def _is_tensor(x: Any) -> bool:

    return isinstance(x, torch.Tensor)


def pad_tensor_batch(tensors, pad_value: float = 0.0):
    """Pad variable-length tensors along the first dimension."""

    if not tensors:
        return torch.empty(0), torch.empty(0, dtype=torch.bool)
    max_shape = [max(t.shape[dim] for t in tensors) for dim in range(tensors[0].ndim)]
    out = tensors[0].new_full((len(tensors), *max_shape), pad_value)
    mask = torch.zeros((len(tensors), max_shape[0]), dtype=torch.bool, device=tensors[0].device)
    for i, tensor in enumerate(tensors):
        slices = tuple(slice(0, n) for n in tensor.shape)
        out[(i, *slices)] = tensor
        if tensor.ndim >= 1:
            mask[i, : tensor.shape[0]] = True
    return out, mask


def _first_tensor(values: list[Any]) -> torch.Tensor | None:
    for value in values:
        if _is_tensor(value):
            return value
        if isinstance(value, (list, tuple)):
            for item in value:
                if _is_tensor(item):
                    return item
    return None


def _entry_tensor(value: Any, reference: torch.Tensor | None) -> torch.Tensor | None:
    if _is_tensor(value):
        return value
    if isinstance(value, (list, tuple)):
        tensors = [item for item in value if _is_tensor(item)]
        if tensors:
            return torch.cat(tensors, dim=0)
    if reference is None:
        return None
    return reference.new_empty((0, *reference.shape[1:]))


def _pad_feature_pair(batch: list[dict[str, Any]], result: dict[str, Any], coords_key: str, mask_key: str) -> bool:
    coord_values = [item.get(coords_key) for item in batch]
    mask_values = [item.get(mask_key) for item in batch]
    coord_ref = _first_tensor(coord_values)
    mask_ref = _first_tensor(mask_values)
    if coords_key == "ag_coords" and coord_ref is None:
        fallback_values = []
        for item in batch:
            value = item.get("h_coords")
            fallback_values.append(value if value is not None else item.get("l_coords"))
        coord_ref = _first_tensor(fallback_values)
    if mask_key == "ag_mask" and mask_ref is None:
        fallback_values = []
        for item in batch:
            value = item.get("h_mask")
            fallback_values.append(value if value is not None else item.get("l_mask"))
        mask_ref = _first_tensor(fallback_values)
    if coord_ref is None or mask_ref is None:
        return False
    coords = [_entry_tensor(value, coord_ref) for value in coord_values]
    masks = [_entry_tensor(value, mask_ref) for value in mask_values]
    if not all(_is_tensor(value) for value in coords + masks):
        return False
    result[coords_key], _ = pad_tensor_batch(coords)
    result[mask_key], _ = pad_tensor_batch(masks, pad_value=False)
    return True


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
    handled_keys: set[str] = set()
    for coords_key, mask_key in (("h_coords", "h_mask"), ("l_coords", "l_mask"), ("ag_coords", "ag_mask")):
        if _pad_feature_pair(batch, result, coords_key, mask_key):
            handled_keys.update({coords_key, mask_key})

    keys = set().union(*(item.keys() for item in batch))
    for key in keys:
        if key in handled_keys:
            continue
        values = [item.get(key) for item in batch]
        if key == "coords" and all(_is_tensor(v) for v in values):
            result["coords"], result["residue_mask"] = pad_tensor_batch(values)
        elif key == "atom_mask" and all(_is_tensor(v) for v in values):
            result["atom_mask"], _ = pad_tensor_batch(values, pad_value=0)
        else:
            result[key] = values
    return result
