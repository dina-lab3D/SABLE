from sable import SableDataset


# Assumes you already extracted a release tree under ~/data/sable/sable_v0.1.0
# or pass download=True with the published Zenodo record ID.
dataset = SableDataset(
    root="data",
    split="train",
    synthetic=False,
    non_redundant=True,
    version="0.2.0",
    download=True,
    record_id="21759053",
)

print(f"Loaded {len(dataset)} entries")

ab = dataset[0]
print("entry_id:", ab.entry_id)
print("pdb_id:", ab.pdb_id)
print("HCDR3:", ab.region_sequence("H", "CDR3"))
print("non-redundant:", ab.is_non_redundant)
print("synthetic:", ab.is_synthetic)
print("antigen types:", ab.antigen_types)

try:
    print("structure:", ab.structure_path)
    print("heavy residues:", len(ab.heavy_residues))
    print("light residues:", len(ab.light_residues))

except FileNotFoundError as exc:
    print("Structure not found in this local copy:", exc)
