"""Official DockQ-v2 evaluation for SABLE antibody-antigen complexes.

The implementation follows the SABLE Figure 5 pipeline: native/model residues
are globally sequence-paired, copied to matching temporary chains, antibody H+L
chains are merged into one receptor, protein/peptide antigen chains are merged
into one ligand, and the official :mod:`DockQ` package computes the score.
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence, TYPE_CHECKING

import numpy as np
from Bio import Align
from Bio.PDB import PDBIO
from Bio.PDB.Polypeptide import is_aa as biopython_is_aa
from Bio.PDB.Polypeptide import protein_letters_3to1_extended
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model
from Bio.PDB.Structure import Structure

from .bio_utils import (
    bio_residues_to_seq,
    is_aa,
    metadata_indexed_ca_coords,
    needleman_wunsch_mapping,
)
from .utils import is_aa_antigen

if TYPE_CHECKING:
    from .antibody import Antibody


def sequence_alignment_pairs(
    sequence_1: str,
    sequence_2: str,
) -> tuple[list[tuple[int, int]], dict[str, float]]:
    """Return Figure-5 global alignment pairs and assignment diagnostics."""
    target = "".join(character for character in str(sequence_1).upper() if character.isalpha())
    candidate = "".join(character for character in str(sequence_2).upper() if character.isalpha())
    empty_metrics: dict[str, float] = {
        "matches": 0,
        "aligned_pairs": 0,
        "target_length": len(target),
        "candidate_length": len(candidate),
        "identity_aligned": 0.0,
        "identity_target": 0.0,
        "identity_candidate": 0.0,
        "target_coverage": 0.0,
        "candidate_coverage": 0.0,
        "length_ratio": 0.0,
        "assignment_score": 0.0,
    }
    if not target or not candidate:
        return [], empty_metrics

    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -2.0
    aligner.extend_gap_score = -0.5
    alignment = aligner.align(target, candidate)[0]

    pairs: list[tuple[int, int]] = []
    matches = 0
    for (start_1, end_1), (start_2, end_2) in zip(*alignment.aligned):
        span = min(end_1 - start_1, end_2 - start_2)
        for offset in range(span):
            first_index = int(start_1 + offset)
            second_index = int(start_2 + offset)
            pairs.append((first_index, second_index))
            matches += int(target[first_index] == candidate[second_index])

    aligned_pairs = len(pairs)
    target_length = len(target)
    candidate_length = len(candidate)
    metrics = {
        "matches": int(matches),
        "aligned_pairs": int(aligned_pairs),
        "target_length": int(target_length),
        "candidate_length": int(candidate_length),
        "identity_aligned": 100.0 * matches / aligned_pairs if aligned_pairs else 0.0,
        "identity_target": 100.0 * matches / target_length,
        "identity_candidate": 100.0 * matches / candidate_length,
        "target_coverage": 100.0 * aligned_pairs / target_length,
        "candidate_coverage": 100.0 * aligned_pairs / candidate_length,
        "length_ratio": min(target_length, candidate_length) / max(target_length, candidate_length),
        "assignment_score": min(
            100.0 * matches / target_length,
            100.0 * matches / candidate_length,
        ),
    }
    return pairs, metrics


def _coordinate_residues(residues: Sequence[Any]) -> list[Any]:
    """Return coordinate-bearing amino-acid residues exactly as in Figure 5."""
    return [
        residue
        for residue in residues
        if biopython_is_aa(residue, standard=False)
        and any(True for _ in residue.get_atoms())
    ]


def _protein_sequence(residues: Sequence[Any]) -> str:
    """Return the Figure-5 one-letter sequence for amino-acid residues."""
    return "".join(
        protein_letters_3to1_extended.get(str(residue.resname).upper(), "X")
        for residue in residues
    )


def _copy_paired_chain(
    native_chain: Chain,
    model_chain: Chain,
    temporary_chain_id: str,
) -> tuple[Chain, Chain, dict[str, Any]]:
    native_residues = _coordinate_residues(list(native_chain.get_residues()))
    model_residues = _coordinate_residues(list(model_chain.get_residues()))
    native_sequence = _protein_sequence(native_residues)
    model_sequence = _protein_sequence(model_residues)
    pairs, metrics = sequence_alignment_pairs(native_sequence, model_sequence)

    native_out = Chain(temporary_chain_id)
    model_out = Chain(temporary_chain_id)
    retained_pairs = 0
    for native_index, model_index in pairs:
        if native_index >= len(native_residues) or model_index >= len(model_residues):
            continue
        native_residue = (
            native_residues[native_index].copy()
            if hasattr(native_residues[native_index], "copy")
            else copy.deepcopy(native_residues[native_index])
        )
        model_residue = (
            model_residues[model_index].copy()
            if hasattr(model_residues[model_index], "copy")
            else copy.deepcopy(model_residues[model_index])
        )
        if not any(True for _ in native_residue.get_atoms()) or not any(
            True for _ in model_residue.get_atoms()
        ):
            continue
        native_residue.detach_parent()
        model_residue.detach_parent()
        retained_pairs += 1
        residue_id = (" ", retained_pairs, " ")
        native_residue.id = residue_id
        model_residue.id = residue_id
        native_out.add(native_residue)
        model_out.add(model_residue)

    if retained_pairs == 0:
        raise ValueError(
            f"no coordinate-bearing aligned residue pairs for chain "
            f"{native_chain.id}->{model_chain.id}"
        )
    diagnostics = {
        "native_chain_id": str(native_chain.id),
        "model_chain_id": str(model_chain.id),
        "temporary_chain_id": temporary_chain_id,
        "native_coordinate_residues": len(native_residues),
        "model_coordinate_residues": len(model_residues),
        "paired_residues": retained_pairs,
        "dropped_native_residues": len(native_residues) - retained_pairs,
        "dropped_model_residues": len(model_residues) - retained_pairs,
        "alignment_metrics": metrics,
    }
    return native_out, model_out, diagnostics


def _write_paired_inputs(
    pairs: Sequence[tuple[str, Chain, Chain]],
    output_dir: Path,
) -> tuple[Path, Path, dict[str, str], list[dict[str, Any]]]:
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    if len(pairs) > len(alphabet):
        raise ValueError("too many chains for temporary PDB chain identifiers")

    native_structure = Structure("native_paired")
    model_structure = Structure("model_paired")
    native_model = Model(0)
    model_model = Model(0)
    native_structure.add(native_model)
    model_structure.add(model_model)

    temporary_map: dict[str, str] = {}
    diagnostics: list[dict[str, Any]] = []
    for index, (logical_name, native_chain, model_chain) in enumerate(pairs):
        temporary_id = alphabet[index]
        native_out, model_out, record = _copy_paired_chain(
            native_chain, model_chain, temporary_id
        )
        native_model.add(native_out)
        model_model.add(model_out)
        temporary_map[logical_name] = temporary_id
        diagnostics.append(record)

    native_path = output_dir / "native_paired.pdb"
    model_path = output_dir / "model_paired.pdb"
    io = PDBIO()
    io.set_structure(native_structure)
    io.save(str(native_path))
    io.set_structure(model_structure)
    io.save(str(model_path))
    return native_path, model_path, temporary_map, diagnostics


def _import_dockq(python_path: str | Path | None = None) -> tuple[Any, Any]:
    if python_path:
        candidate = Path(python_path).expanduser().resolve()
        for path in (candidate, candidate / "src"):
            if path.exists() and str(path) not in sys.path:
                sys.path.insert(0, str(path))
    try:
        from DockQ.DockQ import load_PDB, run_on_all_native_interfaces
    except ImportError as exc:
        raise RuntimeError(
            "DockQ 2.1.3 is a required SABLE dependency but could not be imported. "
            "Reinstall the package with `python -m pip install --upgrade --force-reinstall "
            "sable-antibody` or install DockQ==2.1.3 directly."
        ) from exc
    return load_PDB, run_on_all_native_interfaces


def _merge_dockq_chains(structure: Any, chain_ids: Sequence[str]) -> str:
    present = [str(chain_id) for chain_id in chain_ids if str(chain_id) in structure]
    present = list(dict.fromkeys(present))
    if not present:
        raise ValueError("none of the requested chains are present in the DockQ structure")
    if len(present) == 1:
        return present[0]
    base_id = present[0]
    base_chain = structure[base_id]
    for chain_id in present[1:]:
        source_chain = structure[chain_id]
        for residue in list(source_chain):
            residue.id = (chain_id, residue.id[1], residue.id[2])
            base_chain.add(residue)
        structure.detach_child(chain_id)
    merged_id = "".join(present)
    base_chain.id = merged_id
    return merged_id


def _metric(info: Mapping[str, Any], *names: str) -> float:
    for name in names:
        if name in info:
            try:
                value = float(info[name])
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                return value
    return float("nan")


def _add_physical_mapping(
    chain_map: dict[str, str],
    native_chain_id: str,
    model_chain_id: str,
    *,
    role: str,
) -> None:
    if not native_chain_id or not model_chain_id:
        return
    previous = chain_map.get(native_chain_id)
    if previous is not None and previous != model_chain_id:
        raise ValueError(
            f"native chain {native_chain_id!r} maps to both {previous!r} and "
            f"{model_chain_id!r} ({role})"
        )
    chain_map[native_chain_id] = model_chain_id



def _assignment_residues(chain: Any) -> list[Any]:
    """Return amino-acid residues used by the current Figure 5 chain mapper."""
    return [
        residue
        for residue in chain.get_residues()
        if is_aa(residue, modified=True)
    ]


def _assignment_chain_sequence(chain: Any) -> str:
    """Return the SABLE one-letter chain sequence used for chain assignment."""
    sequence = bio_residues_to_seq(_assignment_residues(chain))
    return "".join(character for character in sequence.upper() if character.isalpha())


def _protein_antigen_indices(antibody: "Antibody") -> list[int]:
    return [
        index
        for index, antigen_type in enumerate(antibody.antigen_types)
        if is_aa_antigen(antigen_type)
    ]


def _resolve_capri_peptide(
    reference: "Antibody",
    capri_peptide: bool | None,
) -> bool:
    """Return whether DockQ CAPRI-peptide thresholds should be used.

    ``None`` enables SABLE's metadata-driven default: CAPRI-peptide mode is
    used when every protein/peptide antigen chain participating in DockQ is
    annotated as ``peptide``. Mixed protein/peptide ligands retain standard
    DockQ thresholds. Passing ``True`` or ``False`` overrides auto-detection.
    """
    if capri_peptide is not None:
        return bool(capri_peptide)
    indices = _protein_antigen_indices(reference)
    antigen_types = reference.antigen_types
    return bool(indices) and all(
        index < len(antigen_types)
        and str(antigen_types[index]).strip().lower() == "peptide"
        for index in indices
    )


def _antigen_assignment_sequences(
    reference: "Antibody",
    prediction: "Antibody",
    native_model: Any,
    prediction_model: Any,
) -> tuple[dict[int, str], dict[int, str]]:
    """Return structure-derived protein/peptide antigen sequences by metadata index."""
    targets: dict[int, str] = {}
    candidates: dict[int, str] = {}

    for antibody, model, indices, output, label in (
        (reference, native_model, _protein_antigen_indices(reference), targets, "native"),
        (
            prediction,
            prediction_model,
            _protein_antigen_indices(prediction),
            candidates,
            "prediction",
        ),
    ):
        chain_ids = antibody.antigen_chain_ids
        selected_chain_ids: list[str] = []
        for index in indices:
            if index >= len(chain_ids):
                raise ValueError(f"{label} antigen metadata index {index} has no chain ID")
            chain_id = chain_ids[index]
            if chain_id not in model:
                raise ValueError(f"{label} antigen chain {chain_id!r} is absent")
            if chain_id in selected_chain_ids:
                raise ValueError(
                    f"{label} protein/peptide antigen chain {chain_id!r} occurs more than once "
                    "in antigen_chain_id; DockQ chain assignment requires unique physical chains"
                )
            sequence = _assignment_chain_sequence(model[chain_id])
            if not sequence:
                raise ValueError(
                    f"{label} antigen chain {chain_id!r} has no amino-acid sequence for mapping"
                )
            output[index] = sequence
            selected_chain_ids.append(chain_id)
    return targets, candidates


def _assignment_metric_matrix(
    targets: Mapping[int, str],
    candidates: Mapping[int, str],
) -> tuple[list[int], list[int], np.ndarray, list[list[dict[str, float]]]]:
    target_ids = list(targets)
    candidate_ids = list(candidates)
    scores = np.zeros((len(target_ids), len(candidate_ids)), dtype=np.float64)
    metrics_matrix: list[list[dict[str, float]]] = []
    for row_index, target_id in enumerate(target_ids):
        row: list[dict[str, float]] = []
        for column_index, candidate_id in enumerate(candidate_ids):
            _, metrics = sequence_alignment_pairs(
                targets[target_id], candidates[candidate_id]
            )
            row.append(metrics)
            scores[row_index, column_index] = float(metrics["assignment_score"])
        metrics_matrix.append(row)
    return target_ids, candidate_ids, scores, metrics_matrix


def _jsonable_metrics(metrics: Mapping[str, float]) -> dict[str, float | int]:
    integer_fields = {"matches", "aligned_pairs", "target_length", "candidate_length"}
    return {
        key: int(value) if key in integer_fields else float(value)
        for key, value in metrics.items()
    }


def _linear_sum_assignment(cost_matrix: np.ndarray) -> list[tuple[int, int]]:
    """Solve a rectangular minimum-cost assignment without a SciPy dependency.

    This is the Hungarian shortest-augmenting-path algorithm for ``n_rows <=
    n_columns``. It is used for the same two linear assignments as Figure 5:
    maximum sequence-assignment score (by negating scores) and minimum
    post-antibody-alignment antigen-chain RMSD.
    """
    costs = np.asarray(cost_matrix, dtype=np.float64)
    if costs.ndim != 2:
        raise ValueError(f"cost_matrix must be two-dimensional, got {costs.shape}")
    n_rows, n_columns = costs.shape
    if n_rows == 0:
        return []
    if n_columns < n_rows:
        raise ValueError("assignment requires at least as many columns as rows")

    finite_values = costs[np.isfinite(costs)]
    if finite_values.size == 0:
        raise ValueError("assignment matrix contains no finite costs")
    scale = max(1.0, float(np.max(np.abs(finite_values))))
    forbidden = scale * 1.0e9
    work = np.where(np.isfinite(costs), costs, forbidden)

    # 1-indexed formulation of the rectangular Hungarian algorithm.
    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_columns + 1, dtype=np.float64)
    p = np.zeros(n_columns + 1, dtype=np.int64)
    way = np.zeros(n_columns + 1, dtype=np.int64)

    for row in range(1, n_rows + 1):
        p[0] = row
        minv = np.full(n_columns + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_columns + 1, dtype=bool)
        column0 = 0
        while True:
            used[column0] = True
            row0 = int(p[column0])
            delta = np.inf
            column1 = 0
            for column in range(1, n_columns + 1):
                if used[column]:
                    continue
                current = work[row0 - 1, column - 1] - u[row0] - v[column]
                if current < minv[column] - 1e-12:
                    minv[column] = current
                    way[column] = column0
                if (
                    minv[column] < delta - 1e-12
                    or (
                        abs(float(minv[column] - delta)) <= 1e-12
                        and (column1 == 0 or column < column1)
                    )
                ):
                    delta = float(minv[column])
                    column1 = column
            if not np.isfinite(delta):
                raise ValueError("no complete finite assignment")
            for column in range(n_columns + 1):
                if used[column]:
                    u[p[column]] += delta
                    v[column] -= delta
                else:
                    minv[column] -= delta
            column0 = column1
            if p[column0] == 0:
                break
        while True:
            column1 = int(way[column0])
            p[column0] = p[column1]
            column0 = column1
            if column0 == 0:
                break

    assignment = [
        (int(p[column]) - 1, column - 1)
        for column in range(1, n_columns + 1)
        if p[column] != 0
    ]
    assignment.sort()
    return assignment


def _enumerate_antigen_assignments(
    targets: Mapping[int, str],
    candidates: Mapping[int, str],
    *,
    minimum_chain_identity: float,
    minimum_target_coverage: float,
    minimum_candidate_coverage: float,
    minimum_length_ratio: float,
    mapping_identity_tolerance: float,
    max_assignments: int,
) -> dict[str, Any]:
    """Enumerate Figure-5 near-optimal one-to-one antigen assignments.

    The assignment score and coverage constraints are identical to those used by
    the manuscript Figure 5 pipeline.  The search is branch-and-bound so SABLE
    does not need SciPy merely to solve the chain-assignment problem.
    """
    target_ids, candidate_ids, scores, metrics_matrix = _assignment_metric_matrix(
        targets, candidates
    )
    diagnostics: dict[str, Any] = {
        "targets": target_ids,
        "candidates": candidate_ids,
        "identity_matrix": {
            target_id: {
                candidate_id: float(scores[i, j])
                for j, candidate_id in enumerate(candidate_ids)
            }
            for i, target_id in enumerate(target_ids)
        },
        "match_metrics": {
            target_id: {
                candidate_id: _jsonable_metrics(metrics_matrix[i][j])
                for j, candidate_id in enumerate(candidate_ids)
            }
            for i, target_id in enumerate(target_ids)
        },
        "minimum_identity": float(minimum_chain_identity),
        "minimum_target_coverage": float(minimum_target_coverage),
        "minimum_candidate_coverage": float(minimum_candidate_coverage),
        "minimum_length_ratio": float(minimum_length_ratio),
        "identity_tolerance": float(mapping_identity_tolerance),
        "assignments": [],
        "truncated": False,
        "best_total_identity": float("nan"),
        "missing_targets": [],
        "rejected_candidates": {},
    }
    if not target_ids:
        diagnostics["best_total_identity"] = 0.0
        diagnostics["assignments"] = [
            {
                "mapping": {},
                "identities": {},
                "match_metrics": {},
                "total_identity": 0.0,
                "minimum_assigned_identity": float("nan"),
            }
        ]
        return diagnostics
    if len(candidate_ids) < len(target_ids):
        diagnostics["missing_targets"] = list(target_ids)
        return diagnostics

    allowed = np.zeros_like(scores, dtype=bool)
    for i, target_id in enumerate(target_ids):
        rejected: dict[int, list[str]] = {}
        for j, candidate_id in enumerate(candidate_ids):
            metrics = metrics_matrix[i][j]
            reasons: list[str] = []
            if float(metrics["assignment_score"]) < float(minimum_chain_identity):
                reasons.append("identity")
            if float(metrics["target_coverage"]) < float(minimum_target_coverage):
                reasons.append("target_coverage")
            if float(metrics["candidate_coverage"]) < float(minimum_candidate_coverage):
                reasons.append("candidate_coverage")
            if float(metrics["length_ratio"]) < float(minimum_length_ratio):
                reasons.append("length_ratio")
            if reasons:
                rejected[candidate_id] = reasons
            else:
                allowed[i, j] = True
        if rejected:
            diagnostics["rejected_candidates"][target_id] = rejected

    viable_by_row = {
        i: [j for j in range(len(candidate_ids)) if bool(allowed[i, j])]
        for i in range(len(target_ids))
    }
    diagnostics["missing_targets"] = [
        target_ids[i] for i, viable in viable_by_row.items() if not viable
    ]
    if diagnostics["missing_targets"]:
        return diagnostics

    search_order = sorted(
        range(len(target_ids)),
        key=lambda i: (len(viable_by_row[i]), target_ids[i]),
    )

    invalid_cost = 1.0e12
    best_pairs = _linear_sum_assignment(
        np.where(allowed, -scores, invalid_cost)
    )
    if len(best_pairs) != len(target_ids) or any(
        not bool(allowed[i, j]) for i, j in best_pairs
    ):
        return diagnostics
    best_total = float(sum(scores[i, j] for i, j in best_pairs))
    diagnostics["best_total_identity"] = best_total
    threshold = float(best_total) - max(0.0, float(mapping_identity_tolerance))
    cap = max(1, int(max_assignments))
    retained: list[dict[str, Any]] = []

    def optimistic_upper_bound(rows: Sequence[int], used: set[int]) -> float:
        total = 0.0
        for i in rows:
            available = [scores[i, j] for j in viable_by_row[i] if j not in used]
            if not available:
                return -np.inf
            total += float(max(available))
        return total

    def enumerate_near_optimal(
        depth: int,
        used: set[int],
        chosen: dict[int, int],
        total: float,
    ) -> None:
        if diagnostics["truncated"]:
            return
        remaining = search_order[depth:]
        upper = optimistic_upper_bound(remaining, used)
        if not np.isfinite(upper) or total + upper < threshold - 1e-12:
            return
        if depth == len(search_order):
            if total < threshold - 1e-12:
                return
            mapping = {
                target_ids[i]: candidate_ids[j]
                for i, j in chosen.items()
            }
            identities = {
                target_ids[i]: float(scores[i, j])
                for i, j in chosen.items()
            }
            assigned_metrics = {
                target_ids[i]: _jsonable_metrics(metrics_matrix[i][j])
                for i, j in chosen.items()
            }
            retained.append(
                {
                    "mapping": mapping,
                    "identities": identities,
                    "match_metrics": assigned_metrics,
                    "total_identity": float(total),
                    "minimum_assigned_identity": float(min(identities.values())),
                }
            )
            if len(retained) > cap:
                diagnostics["truncated"] = True
            return

        i = search_order[depth]
        options = sorted(
            viable_by_row[i],
            key=lambda j: (-float(scores[i, j]), candidate_ids[j]),
        )
        for j in options:
            if j in used:
                continue
            chosen[i] = j
            used.add(j)
            enumerate_near_optimal(
                depth + 1,
                used,
                chosen,
                total + float(scores[i, j]),
            )
            used.remove(j)
            chosen.pop(i, None)
            if diagnostics["truncated"]:
                return

    enumerate_near_optimal(0, set(), {}, 0.0)
    if diagnostics["truncated"]:
        retained = retained[:cap]
    retained.sort(
        key=lambda item: (
            -float(item["total_identity"]),
            json.dumps(item["mapping"], sort_keys=True),
        )
    )
    diagnostics["assignments"] = retained
    return diagnostics


def antigen_sequence_assignments(
    reference: "Antibody",
    prediction: "Antibody",
    *,
    minimum_chain_identity: float = 70.0,
    minimum_target_coverage: float = 85.0,
    minimum_candidate_coverage: float = 85.0,
    minimum_length_ratio: float = 0.75,
    mapping_identity_tolerance: float = 0.25,
    max_antigen_mapping_permutations: int = 120,
) -> dict[str, Any]:
    """Return Figure-5 protein/peptide antigen-chain assignment candidates.

    Sequences are reconstructed from the native and prediction structures with
    the current SABLE amino-acid rules.  Complete one-to-one mappings are kept
    when they satisfy the Figure 5 identity/coverage constraints and their sum
    of assignment scores is within ``mapping_identity_tolerance`` of optimum.
    """
    native_model = reference.load_structure()
    prediction_model = prediction.load_structure()
    targets, candidates = _antigen_assignment_sequences(
        reference, prediction, native_model, prediction_model
    )
    return _enumerate_antigen_assignments(
        targets,
        candidates,
        minimum_chain_identity=minimum_chain_identity,
        minimum_target_coverage=minimum_target_coverage,
        minimum_candidate_coverage=minimum_candidate_coverage,
        minimum_length_ratio=minimum_length_ratio,
        mapping_identity_tolerance=mapping_identity_tolerance,
        max_assignments=max_antigen_mapping_permutations,
    )


def _normalize_antigen_mapping(
    antigen_mapping: Mapping[int, int],
    native_indices: Sequence[int],
    model_indices: Sequence[int],
) -> dict[int, int]:
    mapping = {int(key): int(value) for key, value in dict(antigen_mapping).items()}
    native_set = set(native_indices)
    model_set = set(model_indices)
    unknown_native = sorted(set(mapping) - native_set)
    if unknown_native:
        raise ValueError(f"unknown native antigen metadata indices: {unknown_native}")
    missing_native = sorted(native_set - set(mapping))
    if missing_native:
        raise ValueError(f"native antigen metadata indices have no prediction mapping: {missing_native}")
    unknown_model = sorted(set(mapping.values()) - model_set)
    if unknown_model:
        raise ValueError(f"unknown prediction antigen metadata indices: {unknown_model}")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("antigen_mapping must be one-to-one")
    return mapping


def _fixed_mapping_dockq(
    reference: "Antibody",
    prediction: "Antibody",
    mapping: Mapping[int, int],
    *,
    native_model: Any,
    prediction_model: Any,
    dockq_python_path: str | Path | None,
    capri_peptide: bool,
) -> dict[str, Any]:
    """Evaluate one explicit antigen mapping with the merged Figure-5 DockQ."""
    chain_map: dict[str, str] = {}
    native_antibody: list[str] = []
    for role, native_chain_id, model_chain_id in (
        ("H", reference.heavy_chain_id, prediction.heavy_chain_id),
        ("L", reference.light_chain_id, prediction.light_chain_id),
    ):
        if not native_chain_id and not model_chain_id:
            continue
        if not native_chain_id or not model_chain_id:
            raise ValueError(f"incomplete {role}-chain mapping for DockQ")
        if native_chain_id not in native_model:
            raise ValueError(f"native {role} chain {native_chain_id!r} is absent")
        if model_chain_id not in prediction_model:
            raise ValueError(f"model {role} chain {model_chain_id!r} is absent")
        _add_physical_mapping(
            chain_map, native_chain_id, model_chain_id, role=f"antibody {role}"
        )
        native_antibody.append(native_chain_id)
    native_antibody = list(dict.fromkeys(native_antibody))

    native_indices = _protein_antigen_indices(reference)
    native_antigen: list[str] = []
    antigen_chain_mapping: dict[str, str] = {}
    for native_index in native_indices:
        if native_index not in mapping:
            raise ValueError(f"native antigen index {native_index} has no prediction mapping")
        model_index = int(mapping[native_index])
        if native_index >= len(reference.antigen_chain_ids):
            raise ValueError("native antigen index is out of range")
        if model_index >= len(prediction.antigen_chain_ids):
            raise ValueError("prediction antigen index is out of range")
        native_chain_id = reference.antigen_chain_ids[native_index]
        model_chain_id = prediction.antigen_chain_ids[model_index]
        if native_chain_id not in native_model:
            raise ValueError(f"native antigen chain {native_chain_id!r} is absent")
        if model_chain_id not in prediction_model:
            raise ValueError(f"model antigen chain {model_chain_id!r} is absent")
        _add_physical_mapping(
            chain_map,
            native_chain_id,
            model_chain_id,
            role=f"antigen {native_index}->{model_index}",
        )
        antigen_chain_mapping[native_chain_id] = model_chain_id
        native_antigen.append(native_chain_id)
    native_antigen = list(dict.fromkeys(native_antigen))

    if not native_antibody:
        raise ValueError("no mapped antibody chains are available for DockQ")
    if not native_antigen:
        raise ValueError("no mapped protein/peptide antigen chains are available for DockQ")
    overlap = set(native_antibody) & set(native_antigen)
    if overlap:
        raise ValueError(
            "DockQ receptor and ligand cannot share physical chains: "
            + ", ".join(sorted(overlap))
        )

    ordered_native = native_antibody + native_antigen
    logical_pairs = [
        (chain_id, native_model[chain_id], prediction_model[chain_map[chain_id]])
        for chain_id in ordered_native
    ]

    load_pdb, run_all = _import_dockq(dockq_python_path)
    with tempfile.TemporaryDirectory(prefix="sable_dockq_paired_") as temp_dir:
        native_path, model_path, temporary_map, pairing_records = _write_paired_inputs(
            logical_pairs, Path(temp_dir)
        )
        model = load_pdb(str(model_path))
        native = load_pdb(str(native_path))
        temporary_antibody = [temporary_map[chain_id] for chain_id in native_antibody]
        temporary_antigen = [temporary_map[chain_id] for chain_id in native_antigen]
        native_receptor = _merge_dockq_chains(native, temporary_antibody)
        model_receptor = _merge_dockq_chains(model, temporary_antibody)
        native_ligand = _merge_dockq_chains(native, temporary_antigen)
        model_ligand = _merge_dockq_chains(model, temporary_antigen)
        merged_map = {native_receptor: model_receptor, native_ligand: model_ligand}
        results, _ = run_all(
            model,
            native,
            chain_map=merged_map,
            capri_peptide=bool(capri_peptide),
        )

    if not results:
        raise ValueError("DockQ found no merged antibody-antigen interface")
    info = next(iter(results.values()))
    dockq_value = _metric(info, "DockQ")
    if not np.isfinite(dockq_value):
        raise ValueError("DockQ did not return a finite DockQ score")

    interface_record = {
        "native_receptor": native_receptor,
        "native_ligand": native_ligand,
        "model_receptor": model_receptor,
        "model_ligand": model_ligand,
        "dockq": dockq_value,
        "irmsd": _metric(info, "iRMSD", "irms", "IRMSD"),
        "lrmsd": _metric(info, "LRMSD", "Lrms", "lrms"),
        "fnat": _metric(info, "fnat", "Fnat"),
        "capri_peptide": bool(capri_peptide),
    }
    return {
        "dockq": float(interface_record["dockq"]),
        "dockq_irmsd": float(interface_record["irmsd"]),
        "dockq_lrmsd": float(interface_record["lrmsd"]),
        "dockq_fnat": float(interface_record["fnat"]),
        "dockq_n_interfaces": 1,
        "dockq_interfaces_json": json.dumps([interface_record], sort_keys=True),
        "dockq_pairing_json": json.dumps(pairing_records, sort_keys=True),
        "dockq_pairing_records": pairing_records,
        "dockq_antigen_chain_mapping": antigen_chain_mapping,
        "dockq_capri_peptide": bool(capri_peptide),
    }


def _kabsch_transform(
    reference_coordinates: np.ndarray,
    prediction_coordinates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    reference_coordinates = np.asarray(reference_coordinates, dtype=np.float64)
    prediction_coordinates = np.asarray(prediction_coordinates, dtype=np.float64)
    if (
        reference_coordinates.ndim != 2
        or prediction_coordinates.ndim != 2
        or reference_coordinates.shape != prediction_coordinates.shape
        or reference_coordinates.shape[1:] != (3,)
        or len(reference_coordinates) == 0
    ):
        raise ValueError("Kabsch inputs must be matching non-empty [n, 3] arrays")
    reference_center = reference_coordinates.mean(axis=0)
    prediction_center = prediction_coordinates.mean(axis=0)
    covariance = (
        prediction_coordinates - prediction_center
    ).T @ (reference_coordinates - reference_center)
    u, _, vt = np.linalg.svd(covariance)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    translation = reference_center - prediction_center @ rotation
    return rotation, translation


def _antibody_alignment_transform(
    reference: "Antibody",
    prediction: "Antibody",
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return the Figure-5 antibody superposition used by geometry fallback."""
    reference_parts: list[np.ndarray] = []
    prediction_parts: list[np.ndarray] = []
    for role in ("H", "L"):
        if role == "H":
            sequence = reference.heavy_sequence
            reference_residues = reference.heavy_residues
            prediction_residues = prediction.heavy_residues
        else:
            sequence = reference.light_sequence
            reference_residues = reference.light_residues
            prediction_residues = prediction.light_residues
        if not sequence:
            continue
        reference_coords, reference_mask = metadata_indexed_ca_coords(
            reference_residues, sequence
        )
        prediction_coords, prediction_mask = metadata_indexed_ca_coords(
            prediction_residues, sequence
        )
        valid = (
            reference_mask
            & prediction_mask
            & np.isfinite(reference_coords).all(axis=1)
            & np.isfinite(prediction_coords).all(axis=1)
        )
        if valid.any():
            reference_parts.append(reference_coords[valid].astype(np.float64))
            prediction_parts.append(prediction_coords[valid].astype(np.float64))
    if not reference_parts:
        raise ValueError("no paired antibody C-alpha coordinates for geometric mapping")
    reference_all = np.concatenate(reference_parts, axis=0)
    prediction_all = np.concatenate(prediction_parts, axis=0)
    rotation, translation = _kabsch_transform(reference_all, prediction_all)
    return rotation, translation, int(len(reference_all))


def _chain_ca_rmsd_after_transform(
    native_chain: Any,
    prediction_chain: Any,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> tuple[float, int]:
    native_residues = _assignment_residues(native_chain)
    prediction_residues = _assignment_residues(prediction_chain)
    native_sequence = bio_residues_to_seq(native_residues).upper()
    prediction_sequence = bio_residues_to_seq(prediction_residues).upper()
    mapping = needleman_wunsch_mapping(native_sequence, prediction_sequence)
    native_coords: list[np.ndarray] = []
    prediction_coords: list[np.ndarray] = []
    for native_index, prediction_index in mapping.items():
        if native_index >= len(native_residues) or prediction_index >= len(prediction_residues):
            continue
        native_residue = native_residues[native_index]
        prediction_residue = prediction_residues[prediction_index]
        if "CA" not in native_residue or "CA" not in prediction_residue:
            continue
        native_coordinate = np.asarray(native_residue["CA"].coord, dtype=np.float64)
        prediction_coordinate = np.asarray(prediction_residue["CA"].coord, dtype=np.float64)
        if np.isfinite(native_coordinate).all() and np.isfinite(prediction_coordinate).all():
            native_coords.append(native_coordinate)
            prediction_coords.append(prediction_coordinate)
    if not native_coords:
        return float("inf"), 0
    native_array = np.asarray(native_coords, dtype=np.float64)
    prediction_array = np.asarray(prediction_coords, dtype=np.float64)
    transformed = prediction_array @ rotation + translation
    differences = native_array - transformed
    value = float(np.sqrt(np.mean(np.sum(differences * differences, axis=1))))
    return value, int(len(native_array))


def _geometry_antigen_mapping(
    reference: "Antibody",
    prediction: "Antibody",
    native_model: Any,
    prediction_model: Any,
    targets: Mapping[int, str],
    candidates: Mapping[int, str],
    *,
    minimum_chain_identity: float,
    minimum_target_coverage: float,
    minimum_candidate_coverage: float,
    minimum_length_ratio: float,
    geometry_mapping_min_ca_pairs: int,
) -> dict[str, Any]:
    """Resolve a large symmetric antigen assignment after antibody superposition."""
    rotation, translation, antibody_pairs = _antibody_alignment_transform(
        reference, prediction
    )
    target_ids = list(targets)
    candidate_ids = list(candidates)
    costs = np.full((len(target_ids), len(candidate_ids)), np.inf, dtype=np.float64)
    identities = np.zeros_like(costs)
    pair_counts = np.zeros_like(costs, dtype=np.int64)
    match_metrics: list[list[dict[str, float]]] = []

    for row_index, native_index in enumerate(target_ids):
        metrics_row: list[dict[str, float]] = []
        native_chain_id = reference.antigen_chain_ids[native_index]
        for column_index, model_index in enumerate(candidate_ids):
            _, metrics = sequence_alignment_pairs(
                targets[native_index], candidates[model_index]
            )
            metrics_row.append(metrics)
            identity = float(metrics["assignment_score"])
            identities[row_index, column_index] = identity
            if (
                identity < minimum_chain_identity
                or float(metrics["target_coverage"]) < minimum_target_coverage
                or float(metrics["candidate_coverage"]) < minimum_candidate_coverage
                or float(metrics["length_ratio"]) < minimum_length_ratio
            ):
                continue
            model_chain_id = prediction.antigen_chain_ids[model_index]
            cost, pair_count = _chain_ca_rmsd_after_transform(
                native_model[native_chain_id],
                prediction_model[model_chain_id],
                rotation,
                translation,
            )
            pair_counts[row_index, column_index] = pair_count
            if pair_count >= int(geometry_mapping_min_ca_pairs) and np.isfinite(cost):
                costs[row_index, column_index] = cost
        match_metrics.append(metrics_row)

    assigned_pairs_matrix = _linear_sum_assignment(costs)
    if len(assigned_pairs_matrix) != len(target_ids) or any(
        not np.isfinite(costs[i, j]) for i, j in assigned_pairs_matrix
    ):
        raise ValueError("no complete finite geometry-based antigen assignment")
    mapping = {
        target_ids[i]: candidate_ids[j]
        for i, j in assigned_pairs_matrix
    }
    row_lookup = {target_id: i for i, target_id in enumerate(target_ids)}
    column_lookup = {candidate_id: j for j, candidate_id in enumerate(candidate_ids)}
    assigned_identities: dict[int, float] = {}
    assigned_rmsds: dict[int, float] = {}
    assigned_pairs: dict[int, int] = {}
    assigned_metrics: dict[int, dict[str, float | int]] = {}
    for target_id, candidate_id in mapping.items():
        i = row_lookup[target_id]
        j = column_lookup[candidate_id]
        assigned_identities[target_id] = float(identities[i, j])
        assigned_rmsds[target_id] = float(costs[i, j])
        assigned_pairs[target_id] = int(pair_counts[i, j])
        assigned_metrics[target_id] = _jsonable_metrics(match_metrics[i][j])
    return {
        "mapping": mapping,
        "identities": assigned_identities,
        "match_metrics": assigned_metrics,
        "post_antibody_alignment_chain_rmsd": assigned_rmsds,
        "paired_ca_counts": assigned_pairs,
        "antibody_alignment_ca_pairs": antibody_pairs,
        "total_geometry_cost": float(sum(assigned_rmsds.values())),
    }


def _mapping_chain_ids(
    reference: "Antibody",
    prediction: "Antibody",
    mapping: Mapping[int, int],
) -> dict[str, str]:
    return {
        reference.antigen_chain_ids[native_index]: prediction.antigen_chain_ids[model_index]
        for native_index, model_index in mapping.items()
    }


def _attach_mapping_diagnostics(
    result: dict[str, Any],
    reference: "Antibody",
    prediction: "Antibody",
    mapping: Mapping[int, int],
    *,
    method: str,
    sequence_diagnostics: Mapping[str, Any],
    candidate_results: Sequence[Mapping[str, Any]],
    candidates_tested: int,
    tie_count: int,
    geometry_resolution: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    mapping_dict = {int(key): int(value) for key, value in mapping.items()}
    chain_mapping = _mapping_chain_ids(reference, prediction, mapping_dict)
    diagnostics = {
        "method": method,
        "selected_mapping": mapping_dict,
        "selected_chain_mapping": chain_mapping,
        "candidate_count": len(sequence_diagnostics.get("assignments", [])),
        "candidates_tested": int(candidates_tested),
        "dockq_tie_count": int(tie_count),
        "sequence_assignment": dict(sequence_diagnostics),
        "candidate_results": list(candidate_results),
        "geometry_resolution": dict(geometry_resolution or {}),
    }
    result.update(
        {
            "dockq_antigen_mapping": mapping_dict,
            "dockq_antigen_chain_mapping": chain_mapping,
            "dockq_antigen_mapping_method": method,
            "dockq_antigen_mapping_candidate_count": int(diagnostics["candidate_count"]),
            "dockq_antigen_mapping_candidates_tested": int(candidates_tested),
            "dockq_antigen_mapping_tie_count": int(tie_count),
            "dockq_antigen_mapping_diagnostics": diagnostics,
            "dockq_antigen_mapping_diagnostics_json": json.dumps(
                diagnostics, sort_keys=True
            ),
        }
    )
    return result


def official_dockq(
    reference: "Antibody",
    prediction: "Antibody",
    *,
    antigen_mapping: Mapping[int, int] | None = None,
    dockq_python_path: str | Path | None = None,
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
    """Run symmetry-safe grouped antibody-antigen DockQ evaluation.

    Heavy and light chains are merged into one receptor and all protein/peptide
    antigen chains into one ligand, matching SABLE Figure 5.  When
    ``antigen_mapping`` is omitted, SABLE derives sequence-compatible one-to-one
    antigen assignments using the same chain alignment, identity/coverage
    thresholds, and near-optimal tolerance as Figure 5.  If multiple assignments
    remain, every feasible mapping is evaluated and the mapping with the highest
    grouped DockQ is retained.  Large permutation sets are resolved by minimizing
    antigen-chain C-alpha RMSD after antibody superposition, again matching the
    Figure 5 fallback.

    Passing ``antigen_mapping`` explicitly bypasses automatic assignment and
    evaluates that metadata-index mapping directly. ``capri_peptide=None``
    automatically enables DockQ's CAPRI-peptide thresholds when every selected
    native antigen chain is annotated as ``peptide``; pass a boolean to override
    this behavior.
    """
    native_model = reference.load_structure()
    prediction_model = prediction.load_structure()
    native_indices = _protein_antigen_indices(reference)
    model_indices = _protein_antigen_indices(prediction)
    if not native_indices:
        raise ValueError("no mapped protein/peptide antigen chains are available for DockQ")
    use_capri_peptide = _resolve_capri_peptide(reference, capri_peptide)

    if antigen_mapping is not None:
        mapping = _normalize_antigen_mapping(
            antigen_mapping, native_indices, model_indices
        )
        result = _fixed_mapping_dockq(
            reference,
            prediction,
            mapping,
            native_model=native_model,
            prediction_model=prediction_model,
            dockq_python_path=dockq_python_path,
            capri_peptide=use_capri_peptide,
        )
        return _attach_mapping_diagnostics(
            result,
            reference,
            prediction,
            mapping,
            method="explicit_mapping",
            sequence_diagnostics={"assignments": []},
            candidate_results=[],
            candidates_tested=1,
            tie_count=0,
        )

    targets, candidates = _antigen_assignment_sequences(
        reference, prediction, native_model, prediction_model
    )
    sequence_diagnostics = _enumerate_antigen_assignments(
        targets,
        candidates,
        minimum_chain_identity=minimum_chain_identity,
        minimum_target_coverage=minimum_target_coverage,
        minimum_candidate_coverage=minimum_candidate_coverage,
        minimum_length_ratio=minimum_length_ratio,
        mapping_identity_tolerance=mapping_identity_tolerance,
        max_assignments=max_antigen_mapping_permutations,
    )
    assignments = list(sequence_diagnostics.get("assignments", []))
    if not assignments and not sequence_diagnostics.get("truncated"):
        raise ValueError(
            "no complete one-to-one coverage-aware prediction-chain assignment was "
            "available for every protein/peptide antigen chain; diagnostics="
            + json.dumps(sequence_diagnostics, sort_keys=True)
        )

    candidate_results: list[dict[str, Any]] = []
    tie_count = 0
    geometry_resolution: dict[str, Any] | None = None

    if bool(sequence_diagnostics.get("truncated")):
        geometry_resolution = _geometry_antigen_mapping(
            reference,
            prediction,
            native_model,
            prediction_model,
            targets,
            candidates,
            minimum_chain_identity=minimum_chain_identity,
            minimum_target_coverage=minimum_target_coverage,
            minimum_candidate_coverage=minimum_candidate_coverage,
            minimum_length_ratio=minimum_length_ratio,
            geometry_mapping_min_ca_pairs=geometry_mapping_min_ca_pairs,
        )
        mapping = dict(geometry_resolution["mapping"])
        result = _fixed_mapping_dockq(
            reference,
            prediction,
            mapping,
            native_model=native_model,
            prediction_model=prediction_model,
            dockq_python_path=dockq_python_path,
            capri_peptide=use_capri_peptide,
        )
        return _attach_mapping_diagnostics(
            result,
            reference,
            prediction,
            mapping,
            method="geometry_hungarian_after_antibody_alignment",
            sequence_diagnostics=sequence_diagnostics,
            candidate_results=candidate_results,
            candidates_tested=1,
            tie_count=0,
            geometry_resolution=geometry_resolution,
        )

    if len(assignments) == 1:
        mapping = dict(assignments[0]["mapping"])
        result = _fixed_mapping_dockq(
            reference,
            prediction,
            mapping,
            native_model=native_model,
            prediction_model=prediction_model,
            dockq_python_path=dockq_python_path,
            capri_peptide=use_capri_peptide,
        )
        return _attach_mapping_diagnostics(
            result,
            reference,
            prediction,
            mapping,
            method="unique_sequence_mapping",
            sequence_diagnostics=sequence_diagnostics,
            candidate_results=candidate_results,
            candidates_tested=1,
            tie_count=0,
        )

    successful: list[tuple[float, int, dict[str, Any], dict[str, Any]]] = []
    for candidate_index, assignment in enumerate(assignments):
        mapping = dict(assignment["mapping"])
        record: dict[str, Any] = {
            "candidate_index": candidate_index,
            "mapping": mapping,
            "identities": dict(assignment["identities"]),
            "total_identity": float(assignment["total_identity"]),
        }
        try:
            candidate_dockq = _fixed_mapping_dockq(
                reference,
                prediction,
                mapping,
                native_model=native_model,
                prediction_model=prediction_model,
                dockq_python_path=dockq_python_path,
                capri_peptide=use_capri_peptide,
            )
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
        else:
            record["dockq"] = float(candidate_dockq["dockq"])
            record["dockq_irmsd"] = float(candidate_dockq["dockq_irmsd"])
            record["dockq_lrmsd"] = float(candidate_dockq["dockq_lrmsd"])
            record["dockq_fnat"] = float(candidate_dockq["dockq_fnat"])
            successful.append(
                (
                    float(candidate_dockq["dockq"]),
                    candidate_index,
                    assignment,
                    candidate_dockq,
                )
            )
        candidate_results.append(record)

    if not successful:
        raise ValueError(
            "DockQ failed for every near-optimal antigen-chain permutation; results="
            + json.dumps(candidate_results, sort_keys=True)
        )
    successful.sort(
        key=lambda item: (
            -item[0],
            -float(item[2]["total_identity"]),
            json.dumps(item[2]["mapping"], sort_keys=True),
        )
    )
    best_score, _, selected_assignment, result = successful[0]
    tied = [
        item
        for item in successful
        if abs(float(item[0]) - float(best_score)) <= float(dockq_mapping_tie_tolerance)
    ]
    tie_count = len(tied)
    mapping = dict(selected_assignment["mapping"])
    return _attach_mapping_diagnostics(
        result,
        reference,
        prediction,
        mapping,
        method="exhaustive_dockq_permutation_search",
        sequence_diagnostics=sequence_diagnostics,
        candidate_results=candidate_results,
        candidates_tested=len(assignments),
        tie_count=tie_count,
    )


__all__ = [
    "antigen_sequence_assignments",
    "official_dockq",
    "sequence_alignment_pairs",
]
