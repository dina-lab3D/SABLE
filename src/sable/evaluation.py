from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from .constants import CDRS, CHAINS, REGIONS


@dataclass(frozen=True)
class AlignmentResult:
    """Result of rigidly aligning one coordinate set onto another."""

    aligned: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray
    rmsd: float
    n_aligned: int


def _as_coords(coords: Any, *, name: str = "coords") -> np.ndarray:
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{name} must have shape [n, 3], got {arr.shape}")
    return arr


def _as_mask(mask: Any | None, length: int) -> np.ndarray:
    if mask is None:
        return np.ones(length, dtype=bool)
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 1 or arr.shape[0] != length:
        raise ValueError(f"mask must have shape [{length}], got {arr.shape}")
    return arr


def _paired_coords(
    reference: Any,
    prediction: Any,
    *,
    reference_mask: Any | None = None,
    prediction_mask: Any | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ref = _as_coords(reference, name="reference")
    pred = _as_coords(prediction, name="prediction")
    if ref.shape[0] != pred.shape[0]:
        raise ValueError(f"coordinate lengths must match, got {ref.shape[0]} and {pred.shape[0]}")
    mask = _as_mask(reference_mask, ref.shape[0]) & _as_mask(prediction_mask, pred.shape[0])
    mask &= np.isfinite(ref).all(axis=1) & np.isfinite(pred).all(axis=1)
    if not mask.any():
        raise ValueError("no valid coordinate pairs after masking")
    return ref, pred, mask


def rmsd(
    reference: Any,
    prediction: Any,
    *,
    reference_mask: Any | None = None,
    prediction_mask: Any | None = None,
) -> float:
    """Return RMSD between paired coordinates without superposition."""
    ref, pred, mask = _paired_coords(
        reference,
        prediction,
        reference_mask=reference_mask,
        prediction_mask=prediction_mask,
    )
    diff = ref[mask] - pred[mask]
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def kabsch_align(
    reference: Any,
    prediction: Any,
    *,
    reference_mask: Any | None = None,
    prediction_mask: Any | None = None,
) -> AlignmentResult:
    """Rigidly align ``prediction`` onto ``reference`` using the Kabsch algorithm."""
    ref, pred, mask = _paired_coords(
        reference,
        prediction,
        reference_mask=reference_mask,
        prediction_mask=prediction_mask,
    )
    ref_fit = ref[mask]
    pred_fit = pred[mask]
    ref_center = ref_fit.mean(axis=0)
    pred_center = pred_fit.mean(axis=0)
    ref_centered = ref_fit - ref_center
    pred_centered = pred_fit - pred_center
    covariance = pred_centered.T @ ref_centered
    u, _, vt = np.linalg.svd(covariance)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    translation = ref_center - pred_center @ rotation
    aligned = pred @ rotation + translation
    return AlignmentResult(
        aligned=aligned,
        rotation=rotation,
        translation=translation,
        rmsd=rmsd(ref, aligned, reference_mask=mask, prediction_mask=mask),
        n_aligned=int(mask.sum()),
    )


def aligned_rmsd(
    reference: Any,
    prediction: Any,
    *,
    reference_mask: Any | None = None,
    prediction_mask: Any | None = None,
) -> float:
    """Return RMSD after optimal rigid-body superposition."""
    return kabsch_align(
        reference,
        prediction,
        reference_mask=reference_mask,
        prediction_mask=prediction_mask,
    ).rmsd


def _chain_ca(antibody: Any, chain: str) -> tuple[np.ndarray, np.ndarray]:
    chain = chain.upper()
    if chain == "H":
        return antibody.heavy_ca_coords()
    if chain == "L":
        return antibody.light_ca_coords()
    raise ValueError(f"chain must be one of {CHAINS}")


def antibody_chain_aligned_rmsd(reference: Any, prediction: Any, chain: str) -> float:
    """Return aligned CA RMSD for one antibody chain.

    ``reference`` and ``prediction`` are expected to expose the SABLE
    ``Antibody`` coordinate API.
    """
    ref_coords, ref_mask = _chain_ca(reference, chain)
    pred_coords, pred_mask = _chain_ca(prediction, chain)
    return aligned_rmsd(
        ref_coords,
        pred_coords,
        reference_mask=ref_mask,
        prediction_mask=pred_mask,
    )


def antibody_heavy_light_aligned_rmsd(reference: Any, prediction: Any) -> dict[str, float | None]:
    """Return heavy-chain and light-chain aligned CA RMSD values."""
    scores: dict[str, float | None] = {}
    for chain, label in (("H", "heavy"), ("L", "light")):
        try:
            scores[label] = antibody_chain_aligned_rmsd(reference, prediction, chain)
        except ValueError:
            scores[label] = None
    return scores


def _chain_region_indices(antibody: Any, chain: str, regions: Iterable[str]) -> list[int]:
    indices: list[int] = []
    for region in regions:
        region = region.upper()
        if region not in REGIONS:
            raise ValueError(f"region must be one of {REGIONS}")
        bounds = antibody.region_indices(chain, region)
        if bounds is None:
            continue
        start, end = bounds
        indices.extend(range(start, end))
    return indices


def cdr_rmsd_after_framework_alignment(
    reference: Any,
    prediction: Any,
    *,
    chain: str,
    cdr: int,
    framework_regions: Iterable[str] = ("FR1", "FR2", "FR3", "FR4"),
) -> float:
    """Return CDR CA RMSD after aligning the predicted framework to reference.

    This is the standard antibody-modeling use case: superpose framework
    residues, then score a CDR loop in that aligned frame.
    """
    chain = chain.upper()
    if chain not in CHAINS:
        raise ValueError(f"chain must be one of {CHAINS}")
    if cdr not in CDRS:
        raise ValueError(f"cdr must be one of {CDRS}")

    ref_coords, ref_mask = _chain_ca(reference, chain)
    pred_coords, pred_mask = _chain_ca(prediction, chain)
    if ref_coords.shape[0] != pred_coords.shape[0]:
        raise ValueError("reference and prediction must have the same residue count")

    framework_indices = _chain_region_indices(reference, chain, framework_regions)
    cdr_indices = _chain_region_indices(reference, chain, (f"CDR{cdr}",))
    if not framework_indices:
        raise ValueError("no framework residues available for alignment")
    if not cdr_indices:
        raise ValueError("no CDR residues available for scoring")

    framework_mask = np.zeros(ref_coords.shape[0], dtype=bool)
    framework_mask[framework_indices] = True
    framework_mask &= np.asarray(ref_mask, dtype=bool) & np.asarray(pred_mask, dtype=bool)

    cdr_mask = np.zeros(ref_coords.shape[0], dtype=bool)
    cdr_mask[cdr_indices] = True
    cdr_mask &= np.asarray(ref_mask, dtype=bool) & np.asarray(pred_mask, dtype=bool)

    alignment = kabsch_align(
        ref_coords,
        pred_coords,
        reference_mask=framework_mask,
        prediction_mask=framework_mask,
    )
    return rmsd(ref_coords, alignment.aligned, reference_mask=cdr_mask, prediction_mask=cdr_mask)


def antibody_cdr_rmsds(reference: Any, prediction: Any) -> dict[str, float | None]:
    """Return framework-aligned RMSDs for all heavy/light CDRs."""
    scores: dict[str, float | None] = {}
    for chain in CHAINS:
        for cdr in CDRS:
            key = f"{chain}_CDR{cdr}"
            try:
                scores[key] = cdr_rmsd_after_framework_alignment(
                    reference,
                    prediction,
                    chain=chain,
                    cdr=cdr,
                )
            except ValueError:
                scores[key] = None
    return scores


def pairwise_distances(coords_a: Any, coords_b: Any) -> np.ndarray:
    """Return pairwise Euclidean distances between two coordinate arrays."""
    a = _as_coords(coords_a, name="coords_a")
    b = _as_coords(coords_b, name="coords_b")
    deltas = a[:, None, :] - b[None, :, :]
    return np.sqrt(np.sum(deltas * deltas, axis=-1))


def contact_pairs(receptor_coords: Any, ligand_coords: Any, threshold: float = 5.0) -> set[tuple[int, int]]:
    """Return residue-index contact pairs under a distance threshold."""
    distances = pairwise_distances(receptor_coords, ligand_coords)
    receptor_idx, ligand_idx = np.where(distances <= threshold)
    return set(zip(receptor_idx.tolist(), ligand_idx.tolist()))


def fraction_native_contacts(
    reference_receptor_coords: Any,
    reference_ligand_coords: Any,
    prediction_receptor_coords: Any,
    prediction_ligand_coords: Any,
    *,
    threshold: float = 5.0,
) -> float:
    """Return the fraction of native contacts recovered by the prediction."""
    native = contact_pairs(reference_receptor_coords, reference_ligand_coords, threshold=threshold)
    if not native:
        return 0.0
    predicted = contact_pairs(prediction_receptor_coords, prediction_ligand_coords, threshold=threshold)
    return len(native & predicted) / len(native)


def dockq_score(fnat: float, interface_rmsd: float, ligand_rmsd: float) -> float:
    """Return the DockQ score from FnAt, interface RMSD, and ligand RMSD."""
    fnat = float(np.clip(fnat, 0.0, 1.0))
    i_term = 1.0 / (1.0 + (float(interface_rmsd) / 1.5) ** 2)
    l_term = 1.0 / (1.0 + (float(ligand_rmsd) / 8.5) ** 2)
    return float((fnat + i_term + l_term) / 3.0)


def dockq(
    reference_receptor_coords: Any,
    reference_ligand_coords: Any,
    prediction_receptor_coords: Any,
    prediction_ligand_coords: Any,
    *,
    contact_threshold: float = 5.0,
    interface_threshold: float = 10.0,
) -> dict[str, float]:
    """Approximate DockQ components from receptor/ligand residue coordinates.

    The predicted complex is first superposed on the reference receptor. Ligand
    RMSD is measured on the aligned ligand, interface RMSD on residues in native
    contacts expanded by ``interface_threshold``, and DockQ is computed from the
    standard three terms.
    """
    ref_receptor = _as_coords(reference_receptor_coords, name="reference_receptor_coords")
    ref_ligand = _as_coords(reference_ligand_coords, name="reference_ligand_coords")
    pred_receptor = _as_coords(prediction_receptor_coords, name="prediction_receptor_coords")
    pred_ligand = _as_coords(prediction_ligand_coords, name="prediction_ligand_coords")

    receptor_alignment = kabsch_align(ref_receptor, pred_receptor)
    pred_receptor_aligned = receptor_alignment.aligned
    pred_ligand_aligned = pred_ligand @ receptor_alignment.rotation + receptor_alignment.translation

    fnat = fraction_native_contacts(
        ref_receptor,
        ref_ligand,
        pred_receptor_aligned,
        pred_ligand_aligned,
        threshold=contact_threshold,
    )
    ligand_rmsd = rmsd(ref_ligand, pred_ligand_aligned)

    native_distances = pairwise_distances(ref_receptor, ref_ligand)
    receptor_interface = np.where(native_distances.min(axis=1) <= interface_threshold)[0]
    ligand_interface = np.where(native_distances.min(axis=0) <= interface_threshold)[0]
    if len(receptor_interface) == 0 or len(ligand_interface) == 0:
        interface_rmsd = float("nan")
    else:
        ref_interface = np.concatenate([ref_receptor[receptor_interface], ref_ligand[ligand_interface]], axis=0)
        pred_interface = np.concatenate(
            [pred_receptor_aligned[receptor_interface], pred_ligand_aligned[ligand_interface]],
            axis=0,
        )
        interface_rmsd = rmsd(ref_interface, pred_interface)

    score = dockq_score(fnat, interface_rmsd, ligand_rmsd) if np.isfinite(interface_rmsd) else float("nan")
    return {
        "dockq": score,
        "fnat": float(fnat),
        "interface_rmsd": float(interface_rmsd),
        "ligand_rmsd": float(ligand_rmsd),
        "receptor_rmsd": float(receptor_alignment.rmsd),
    }


def sequence_recovery(reference_sequence: str, predicted_sequence: str) -> float:
    """Return exact-position sequence recovery over the shared sequence length."""
    if not reference_sequence:
        return 0.0
    n = min(len(reference_sequence), len(predicted_sequence))
    if n == 0:
        return 0.0
    matches = sum(
        ref.upper() == pred.upper()
        for ref, pred in zip(reference_sequence[:n], predicted_sequence[:n])
    )
    return matches / len(reference_sequence)


def antibody_sequence_recovery(reference: Any, prediction: Any) -> dict[str, float]:
    """Return heavy, light, and paired sequence recovery for two antibodies."""
    heavy = sequence_recovery(reference.heavy_sequence, prediction.heavy_sequence)
    light = sequence_recovery(reference.light_sequence, prediction.light_sequence)
    paired = sequence_recovery(
        reference.heavy_sequence + reference.light_sequence,
        prediction.heavy_sequence + prediction.light_sequence,
    )
    return {"heavy": heavy, "light": light, "paired": paired}


def evaluate_antibody_prediction(reference: Any, prediction: Any) -> dict[str, Any]:
    """Return a compact benchmark metric dictionary for one predicted antibody."""
    return {
        "chain_aligned_rmsd": antibody_heavy_light_aligned_rmsd(reference, prediction),
        "cdr_rmsd": antibody_cdr_rmsds(reference, prediction),
        "sequence_recovery": antibody_sequence_recovery(reference, prediction),
    }


__all__ = [
    "AlignmentResult",
    "aligned_rmsd",
    "antibody_cdr_rmsds",
    "antibody_chain_aligned_rmsd",
    "antibody_heavy_light_aligned_rmsd",
    "antibody_sequence_recovery",
    "cdr_rmsd_after_framework_alignment",
    "contact_pairs",
    "dockq",
    "dockq_score",
    "evaluate_antibody_prediction",
    "fraction_native_contacts",
    "kabsch_align",
    "pairwise_distances",
    "rmsd",
    "sequence_recovery",
]
