from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import numpy as np

from .bio_utils import bio_residues_to_seq, needleman_wunsch_mapping
from .constants import CDRS, CHAINS, REGIONS
from .dockq import official_dockq


@dataclass(frozen=True)
class AlignmentResult:
    """Result of rigidly aligning one coordinate set onto another."""

    aligned: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray
    rmsd: float
    n_aligned: int


def _as_coords(coords: Any, *, name: str = "coords") -> np.ndarray:
    array = np.asarray(coords, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must have shape [n, 3], got {array.shape}")
    return array


def _as_mask(mask: Any | None, length: int) -> np.ndarray:
    if mask is None:
        return np.ones(length, dtype=bool)
    array = np.asarray(mask, dtype=bool)
    if array.ndim != 1 or array.shape[0] != length:
        raise ValueError(f"mask must have shape [{length}], got {array.shape}")
    return array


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
    differences = ref[mask] - pred[mask]
    return float(np.sqrt(np.mean(np.sum(differences * differences, axis=1))))


def kabsch_align(
    reference: Any,
    prediction: Any,
    *,
    reference_mask: Any | None = None,
    prediction_mask: Any | None = None,
) -> AlignmentResult:
    """Rigidly align ``prediction`` onto ``reference`` using Figure 5 convention."""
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
    covariance = (pred_fit - pred_center).T @ (ref_fit - ref_center)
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


def _clean_sequence(value: Any) -> str:
    return "".join(character for character in str(value) if character.isalpha()).upper()


def _chain_residues(antibody: Any, chain: str) -> list[Any]:
    chain = chain.upper()
    if chain == "H":
        return list(antibody.heavy_residues)
    if chain == "L":
        return list(antibody.light_residues)
    raise ValueError(f"chain must be one of {CHAINS}")


def _chain_sequence(antibody: Any, chain: str) -> str:
    return antibody.heavy_sequence if chain.upper() == "H" else antibody.light_sequence


def metadata_indexed_ca(
    antibody: Any,
    chain: str,
    metadata_sequence: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return C-alpha coordinates indexed by the complete metadata sequence."""
    sequence = _clean_sequence(
        metadata_sequence if metadata_sequence is not None else _chain_sequence(antibody, chain)
    )
    coordinates = np.zeros((len(sequence), 3), dtype=np.float64)
    mask = np.zeros(len(sequence), dtype=bool)
    if not sequence:
        return coordinates, mask

    residues = _chain_residues(antibody, chain)
    structure_sequence = _clean_sequence(bio_residues_to_seq(residues))
    mapping = needleman_wunsch_mapping(sequence, structure_sequence)
    for metadata_index, residue_index in mapping.items():
        if metadata_index >= len(sequence) or residue_index >= len(residues):
            continue
        residue = residues[residue_index]
        if "CA" not in residue:
            continue
        coordinate = np.asarray(residue["CA"].coord, dtype=np.float64)
        if np.isfinite(coordinate).all():
            coordinates[metadata_index] = coordinate
            mask[metadata_index] = True
    return coordinates, mask


def antibody_chain_aligned_rmsd(reference: Any, prediction: Any, chain: str) -> float:
    """Return metadata-indexed, sequence-mapped aligned CA RMSD for one chain."""
    chain = chain.upper()
    metadata_sequence = _chain_sequence(reference, chain)
    reference_coords, reference_mask = metadata_indexed_ca(
        reference, chain, metadata_sequence
    )
    prediction_coords, prediction_mask = metadata_indexed_ca(
        prediction, chain, metadata_sequence
    )
    return aligned_rmsd(
        reference_coords,
        prediction_coords,
        reference_mask=reference_mask,
        prediction_mask=prediction_mask,
    )


def antibody_heavy_light_aligned_rmsd(reference: Any, prediction: Any) -> dict[str, float | None]:
    """Return heavy-chain and light-chain sequence-mapped aligned CA RMSDs."""
    scores: dict[str, float | None] = {}
    for chain, label in (("H", "heavy"), ("L", "light")):
        try:
            scores[label] = antibody_chain_aligned_rmsd(reference, prediction, chain)
        except (ValueError, RuntimeError):
            scores[label] = None
    return scores


def _chain_region_indices(antibody: Any, chain: str, regions: Iterable[str]) -> list[int]:
    length = len(_clean_sequence(_chain_sequence(antibody, chain)))
    indices: list[int] = []
    for region in regions:
        normalized = region.upper()
        if normalized not in REGIONS:
            raise ValueError(f"region must be one of {REGIONS}")
        bounds = antibody.region_indices(chain, normalized)
        if bounds is None:
            continue
        start, end = bounds
        indices.extend(index for index in range(start, end) if 0 <= index < length)
    return indices


def cdr_rmsd_after_framework_alignment(
    reference: Any,
    prediction: Any,
    *,
    chain: str,
    cdr: int,
    framework_regions: Iterable[str] = ("FR1", "FR2", "FR3", "FR4"),
) -> float:
    """Return Figure-5 CDR RMSD after metadata-indexed framework alignment."""
    chain = chain.upper()
    if chain not in CHAINS:
        raise ValueError(f"chain must be one of {CHAINS}")
    if cdr not in CDRS:
        raise ValueError(f"cdr must be one of {CDRS}")

    metadata_sequence = _chain_sequence(reference, chain)
    reference_coords, reference_mask = metadata_indexed_ca(reference, chain, metadata_sequence)
    prediction_coords, prediction_mask = metadata_indexed_ca(prediction, chain, metadata_sequence)
    framework_indices = _chain_region_indices(reference, chain, framework_regions)
    cdr_indices = _chain_region_indices(reference, chain, (f"CDR{cdr}",))
    if not framework_indices:
        raise ValueError("no framework indices")
    if not cdr_indices:
        raise ValueError("no CDR indices")

    framework_mask = np.zeros(len(_clean_sequence(metadata_sequence)), dtype=bool)
    framework_mask[framework_indices] = True
    framework_mask &= reference_mask & prediction_mask
    alignment = kabsch_align(
        reference_coords,
        prediction_coords,
        reference_mask=framework_mask,
        prediction_mask=framework_mask,
    )

    cdr_mask = np.zeros(len(_clean_sequence(metadata_sequence)), dtype=bool)
    cdr_mask[cdr_indices] = True
    cdr_mask &= reference_mask & prediction_mask
    if not cdr_mask.any():
        raise ValueError("no paired C-alpha coordinates in CDR")
    return rmsd(
        reference_coords,
        alignment.aligned,
        reference_mask=cdr_mask,
        prediction_mask=cdr_mask,
    )


def antibody_cdr_rmsds(reference: Any, prediction: Any) -> dict[str, float | None]:
    """Return Figure-5 framework-aligned RMSDs for all six CDR loops."""
    scores: dict[str, float | None] = {}
    for chain in CHAINS:
        for cdr in CDRS:
            key = f"{chain}_CDR{cdr}"
            try:
                scores[key] = cdr_rmsd_after_framework_alignment(
                    reference, prediction, chain=chain, cdr=cdr
                )
            except (ValueError, RuntimeError):
                scores[key] = None
    return scores


def pairwise_distances(coords_a: Any, coords_b: Any) -> np.ndarray:
    """Return pairwise Euclidean distances between two coordinate arrays."""
    first = _as_coords(coords_a, name="coords_a")
    second = _as_coords(coords_b, name="coords_b")
    differences = first[:, None, :] - second[None, :, :]
    return np.sqrt(np.sum(differences * differences, axis=-1))


def contact_pairs(receptor_coords: Any, ligand_coords: Any, threshold: float = 5.0) -> set[tuple[int, int]]:
    """Return residue-index contact pairs under a distance threshold."""
    distances = pairwise_distances(receptor_coords, ligand_coords)
    receptor_index, ligand_index = np.where(distances <= threshold)
    return set(zip(receptor_index.tolist(), ligand_index.tolist()))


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
    """Return the algebraic DockQ score from already computed components."""
    fnat = float(np.clip(fnat, 0.0, 1.0))
    interface_term = 1.0 / (1.0 + (float(interface_rmsd) / 1.5) ** 2)
    ligand_term = 1.0 / (1.0 + (float(ligand_rmsd) / 8.5) ** 2)
    return float((fnat + interface_term + ligand_term) / 3.0)


def approximate_dockq_from_coordinates(
    reference_receptor_coords: Any,
    reference_ligand_coords: Any,
    prediction_receptor_coords: Any,
    prediction_ligand_coords: Any,
    *,
    contact_threshold: float = 5.0,
    interface_threshold: float = 10.0,
) -> dict[str, float]:
    """Legacy coordinate-only approximation; not used by the SABLE benchmark."""
    reference_receptor = _as_coords(reference_receptor_coords, name="reference_receptor_coords")
    reference_ligand = _as_coords(reference_ligand_coords, name="reference_ligand_coords")
    prediction_receptor = _as_coords(prediction_receptor_coords, name="prediction_receptor_coords")
    prediction_ligand = _as_coords(prediction_ligand_coords, name="prediction_ligand_coords")
    receptor_alignment = kabsch_align(reference_receptor, prediction_receptor)
    prediction_receptor_aligned = receptor_alignment.aligned
    prediction_ligand_aligned = (
        prediction_ligand @ receptor_alignment.rotation + receptor_alignment.translation
    )
    fnat = fraction_native_contacts(
        reference_receptor,
        reference_ligand,
        prediction_receptor_aligned,
        prediction_ligand_aligned,
        threshold=contact_threshold,
    )
    ligand_rmsd = rmsd(reference_ligand, prediction_ligand_aligned)
    native_distances = pairwise_distances(reference_receptor, reference_ligand)
    receptor_interface = np.where(native_distances.min(axis=1) <= interface_threshold)[0]
    ligand_interface = np.where(native_distances.min(axis=0) <= interface_threshold)[0]
    if len(receptor_interface) == 0 or len(ligand_interface) == 0:
        interface_rmsd = float("nan")
    else:
        reference_interface = np.concatenate(
            [reference_receptor[receptor_interface], reference_ligand[ligand_interface]], axis=0
        )
        prediction_interface = np.concatenate(
            [
                prediction_receptor_aligned[receptor_interface],
                prediction_ligand_aligned[ligand_interface],
            ],
            axis=0,
        )
        interface_rmsd = rmsd(reference_interface, prediction_interface)
    score = (
        dockq_score(fnat, interface_rmsd, ligand_rmsd)
        if np.isfinite(interface_rmsd)
        else float("nan")
    )
    return {
        "dockq": score,
        "fnat": float(fnat),
        "interface_rmsd": float(interface_rmsd),
        "ligand_rmsd": float(ligand_rmsd),
        "receptor_rmsd": float(receptor_alignment.rmsd),
    }


def dockq(
    reference: Any,
    prediction: Any,
    *,
    antigen_mapping: Mapping[int, int] | None = None,
    dockq_python_path: str | None = None,
    minimum_chain_identity: float = 70.0,
    minimum_target_coverage: float = 85.0,
    minimum_candidate_coverage: float = 85.0,
    minimum_length_ratio: float = 0.75,
    mapping_identity_tolerance: float = 0.25,
    max_antigen_mapping_permutations: int = 120,
    dockq_mapping_tie_tolerance: float = 1e-6,
    geometry_mapping_min_ca_pairs: int = 3,
    capri_peptide: bool | None = None,
) -> dict[str, Any]:
    """Run symmetry-safe grouped DockQ-v2 evaluation used by SABLE Figure 5.

    When ``antigen_mapping`` is omitted, protein/peptide antigen chains are
    assigned by sequence. Ambiguous near-optimal assignments are evaluated with
    grouped DockQ and the highest-scoring mapping is retained. Large symmetric
    permutation sets use the Figure-5 geometry fallback after antibody
    superposition. Passing ``antigen_mapping`` explicitly bypasses this search.
    ``capri_peptide=None`` automatically uses DockQ's CAPRI-peptide thresholds
    for peptide-only native antigens; pass a boolean to override auto-detection.
    """
    return official_dockq(
        reference,
        prediction,
        antigen_mapping=antigen_mapping,
        dockq_python_path=dockq_python_path,
        minimum_chain_identity=minimum_chain_identity,
        minimum_target_coverage=minimum_target_coverage,
        minimum_candidate_coverage=minimum_candidate_coverage,
        minimum_length_ratio=minimum_length_ratio,
        mapping_identity_tolerance=mapping_identity_tolerance,
        max_antigen_mapping_permutations=max_antigen_mapping_permutations,
        dockq_mapping_tie_tolerance=dockq_mapping_tie_tolerance,
        geometry_mapping_min_ca_pairs=geometry_mapping_min_ca_pairs,
        capri_peptide=capri_peptide,
    )


def sequence_recovery(reference_sequence: str, predicted_sequence: str) -> float:
    """Return exact-position sequence recovery over the reference length."""
    if not reference_sequence:
        return 0.0
    shared = min(len(reference_sequence), len(predicted_sequence))
    if shared == 0:
        return 0.0
    matches = sum(
        reference.upper() == predicted.upper()
        for reference, predicted in zip(
            reference_sequence[:shared], predicted_sequence[:shared]
        )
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


def evaluate_antibody_prediction(
    reference: Any,
    prediction: Any,
    *,
    include_dockq: bool = False,
    antigen_mapping: Mapping[int, int] | None = None,
    dockq_python_path: str | None = None,
    capri_peptide: bool | None = None,
) -> dict[str, Any]:
    """Return the standard Figure-5 sequence-mapped evaluation metrics."""
    metrics: dict[str, Any] = {
        "chain_aligned_rmsd": antibody_heavy_light_aligned_rmsd(reference, prediction),
        "cdr_rmsd": antibody_cdr_rmsds(reference, prediction),
        "sequence_recovery": antibody_sequence_recovery(reference, prediction),
    }
    if include_dockq:
        metrics["dockq"] = dockq(
            reference,
            prediction,
            antigen_mapping=antigen_mapping,
            dockq_python_path=dockq_python_path,
            capri_peptide=capri_peptide,
        )
    return metrics


__all__ = [
    "AlignmentResult",
    "aligned_rmsd",
    "antibody_cdr_rmsds",
    "antibody_chain_aligned_rmsd",
    "antibody_heavy_light_aligned_rmsd",
    "antibody_sequence_recovery",
    "approximate_dockq_from_coordinates",
    "cdr_rmsd_after_framework_alignment",
    "contact_pairs",
    "dockq",
    "dockq_score",
    "evaluate_antibody_prediction",
    "fraction_native_contacts",
    "kabsch_align",
    "metadata_indexed_ca",
    "needleman_wunsch_mapping",
    "pairwise_distances",
    "rmsd",
    "sequence_recovery",
]
