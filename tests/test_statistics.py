from pathlib import Path

from sable.statistics import dataset_statistics, format_dataset_statistics


def test_dataset_statistics_from_example_metadata():
    path = Path(__file__).resolve().parents[1] / "data" / "sable_metadata_example.csv"
    report = dataset_statistics(path, prefer_parquet=False)

    assert report["total_entries"] > 0
    assert report["split_counts"]["train"] > 0
    assert report["experimental_entries"] > 0
    assert report["has_antigen_entries"] > 0
    assert "protein" in report["antigen_type_counts"]
    assert "Total entries" in format_dataset_statistics(report)
