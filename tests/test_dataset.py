from sable import SableDataset

train = SableDataset(
    root="data/sable",
    split="test",
    experimental=True,
    synthetic=False,
    non_redundant=True,
    has_antigen_only=True,
    has_aa_antigen_only=False,
    version="0.1.0",
    download=False,
    record_id="20809003",
)


print(len(train))
ab = train[7]
print(ab.entry_id)
print(ab.heavy_sequence)
print(ab.region_sequence("H", "CDR3"))
print(ab.chain_ids())
print(ab.iptm)
print(ab.is_scfv)
print(ab.antigen_names)
print(ab.antigen_chain_ids)
print(ab.has_antigen)


print(ab.cdrs_sequences)

print(ab.cdr_edit_distance(train[8], "H", 3))

print(ab.variable_region_seq_identity(train[8]))

print(ab.region_indices("H", "CDR2"))
print(ab.heavy_residues)
print(ab.light_residues)
print(ab.antigen_residues)
print(ab.antigen_aa_residues)
print(ab.has_aa_antigen)
# print(ab.heavy_ca_coords())
# print(ab.light_ca_coords())
# print(ab.antigen_ca_coords())
# print(ab.heavy_atom_coords())
# print(ab.light_atom_coords())
print(ab.antigen_atom_coords())

print(ab.region_sequence("H", "CDR3"))
print(ab.region_indices("H", "CDR3"))
print(ab.region_residues("H", "CDR3"))

