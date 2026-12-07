from __future__ import annotations

DATASET_NAME = "SABLE - Structural Antibody Benchmark for deep-Learning Evaluation"
DEFAULT_VERSION = "1.0.0"
ZENODO_RECORD_IDS = {"0.2.0": "21759053", DEFAULT_VERSION: "24538863"}
DEFAULT_ZENODO_RECORD_ID = ZENODO_RECORD_IDS[DEFAULT_VERSION]
DEFAULT_ZENODO_DOI = f"10.5281/zenodo.{DEFAULT_ZENODO_RECORD_ID}"
ALPHAFOLD_OUTPUT_NOTICES = ("OUTPUT_TERMS_OF_USE.md", "Legally Binding Terms of Use.txt")
RELEASE_PREFIX_TEMPLATE = "sable_v{version}"
REGIONS = ("FR1", "CDR1", "FR2", "CDR2", "FR3", "CDR3", "FR4")
CHAINS = ("H", "L")
CDRS = (1, 2, 3)
NA_VALUES = ["", "NA", "N/A", "NaN", "nan", "None", "none", "null", "NULL", "unknown", "Unknown", "UNKNOWN"]
ALLOWED_SPLITS = ["train", "test"]
ANTIGENS_TYPE_LIST = ["protein", "peptide", "nucleic-acid", "Hapten", "carbohydrate", "other"]
ANTIBODY_TYPE_LIST = ["fv", "nb", "light_only"]
SPLIT_CHAR = "|"
