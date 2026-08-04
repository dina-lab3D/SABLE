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


def official_dockq(
    reference: "Antibody",
    prediction: "Antibody",
    *,
    antigen_mapping: Mapping[int, int] | None = None,
    dockq_python_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the official residue-paired, merged-interface Figure-5 DockQ workflow.

    Physical native/model chains are paired by their SABLE H/L roles and by
    protein/peptide antigen metadata order. Shared-chain scFvs are copied once,
    matching the Figure 5 implementation. ``antigen_mapping`` may map native
    antigen metadata indices to prediction antigen metadata indices.
    """
    native_model = reference.load_structure()
    prediction_model = prediction.load_structure()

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

    native_indices = [
        index
        for index, antigen_type in enumerate(reference.antigen_types)
        if is_aa_antigen(antigen_type)
    ]
    model_indices = [
        index
        for index, antigen_type in enumerate(prediction.antigen_types)
        if is_aa_antigen(antigen_type)
    ]
    mapping = {int(key): int(value) for key, value in dict(antigen_mapping or {}).items()}
    if not mapping:
        if len(native_indices) != len(model_indices):
            raise ValueError(
                "reference and prediction have different numbers of protein/peptide "
                "antigen chains; provide antigen_mapping"
            )
        mapping = dict(zip(native_indices, model_indices))

    native_antigen: list[str] = []
    for native_index in native_indices:
        if native_index not in mapping:
            raise ValueError(f"native antigen index {native_index} has no prediction mapping")
        model_index = mapping[native_index]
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
        results, _ = run_all(model, native, chain_map=merged_map)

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
    }


__all__ = ["official_dockq", "sequence_alignment_pairs"]
