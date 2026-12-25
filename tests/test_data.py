"""Loading, counting and dropping. The counts are what a report quotes, so they are tested."""
from __future__ import annotations

import json

import numpy as np
import pytest

from agpatho.data import FEATURES, gene_groups, load_source


def test_loads_both_classes(synthetic_raw):
    data, report = load_source(synthetic_raw, "run_1k")
    assert len(data) == 120
    assert set(data.label) == {0, 1}
    assert report.files_read == 2
    assert not report.files_missing


def test_report_accounts_for_every_record(synthetic_raw):
    """Scored, deduped and usable must reconcile, or the data-flow table is fiction."""
    _, report = load_source(synthetic_raw, "run_1k")
    for label in (0, 1):
        assert report.scored[label] == 60
        assert report.after_dedup[label] == 60
        assert report.after_dropna[label] == 60


def test_missing_feature_drops_the_row_and_is_counted(synthetic_raw):
    path = synthetic_raw / "json2" / "alphagenome_ctl_results.json"
    records = json.loads(path.read_text())
    key = next(iter(records))
    records[key]["gene_lfc"] = None
    path.write_text(json.dumps(records))

    data, report = load_source(synthetic_raw, "run_1k")
    assert len(data) == 119
    assert report.after_dropna[0] == 59
    assert report.incomplete_by_feature["gene_lfc"] == 1


def test_nan_is_treated_as_missing(synthetic_raw):
    """The 2025 writer emitted bare NaN tokens; they must not become a usable value."""
    path = synthetic_raw / "json2" / "alphagenome_pos_results.json"
    text = path.read_text()
    records = json.loads(text)
    key = next(iter(records))
    records[key]["splice"] = "__NAN__"
    path.write_text(json.dumps(records).replace('"__NAN__"', "NaN"))

    data, report = load_source(synthetic_raw, "run_1k")
    assert len(data) == 119
    assert report.incomplete_by_feature["splice"] == 1
    assert not data[list(FEATURES)].isna().any().any()


def test_duplicate_ids_are_merged_not_double_counted(synthetic_raw):
    """A variant scored twice is one row, and the report says so."""
    ctl = synthetic_raw / "json2" / "alphagenome_ctl_results.json"
    records = json.loads(ctl.read_text())
    first = next(iter(records))
    records["extra"] = dict(records[first])
    ctl.write_text(json.dumps(records))

    data, report = load_source(synthetic_raw, "run_1k")
    assert report.scored[0] == 61
    assert len(data[data.label == 0]) == 61  # distinct ids, so both survive

    records[first]["_meta"] = dict(records[first]["_meta"])
    ctl.write_text(json.dumps({first: records[first]}))
    data, report = load_source(synthetic_raw, "run_1k")
    assert report.scored[0] == 1
    assert report.after_dedup[0] == 1


def test_missing_files_are_reported_not_ignored(tmp_path):
    data, report = load_source(tmp_path, "run_1k")
    assert data.empty
    assert len(report.files_missing) == 2


def test_unknown_source_raises():
    with pytest.raises(KeyError):
        load_source(".", "no_such_run")


def test_gene_groups_cover_every_row(synthetic_frame):
    groups = gene_groups(synthetic_frame)
    assert len(groups) == len(synthetic_frame)
    assert not any(value is None or value != value for value in groups)


def test_rows_without_a_gene_get_their_own_group(synthetic_frame):
    """Pooling ungrouped rows together would hide them inside one fold."""
    frame = synthetic_frame.copy()
    frame.loc[frame.index[:4], "nearest_gene"] = np.nan
    groups = gene_groups(frame)
    assert len(set(groups[:4])) == 4
