import pandas as pd
import pytest

from classrobust import UsageError
from classrobust.sampling import select_indices
from classrobust.store import Run, find_runs

ROWS = pd.DataFrame({
    "index": [0, 1, 2], "label": [3, 5, 3], "clean_pred": [3, 4, 3],
    "broken_at": [8.0, 0.0, float("nan")], "broken_by": ["apgd-t", "clean", ""], "adv_pred": [5, 4, 3],
})


def test_rows_survive_a_round_trip(tmp_path):
    run = Run.open_or_create(tmp_path / "m" / "fast", {"seed": 0})
    assert not run.has_chunk(0)
    run.write_chunk(0, ROWS)
    assert run.has_chunk(0)
    (found,) = find_runs(tmp_path)
    pd.testing.assert_frame_equal(found.images(), ROWS)


def test_resuming_keeps_sessions_but_refuses_other_settings(tmp_path):
    Run.open_or_create(tmp_path, {"seed": 0, "eps": [8.0]}).add_session({"device": "cpu"})
    assert len(Run.open_or_create(tmp_path, {"seed": 0, "eps": [8.0]}).manifest["sessions"]) == 1
    with pytest.raises(UsageError, match="eps"):
        Run.open_or_create(tmp_path, {"seed": 0, "eps": [4.0]})


def test_duplicate_images_are_refused(tmp_path):
    run = Run.open_or_create(tmp_path, {})
    run.write_chunk(0, ROWS)
    run.write_chunk(1, ROWS)
    with pytest.raises(UsageError, match="twice"):
        run.images()


def test_select_indices():
    labels = [1, 0, 1, 1, 0, 0]
    assert select_indices(labels).tolist() == [0, 1, 2, 3, 4, 5]
    assert select_indices(labels, first_n=2).tolist() == [0, 1]
    assert select_indices(labels, per_class=2).tolist() == [0, 1, 2, 4]
    for bad in ({"per_class": 4}, {"first_n": 7}, {"per_class": 1, "first_n": 1}):
        with pytest.raises(UsageError):
            select_indices(labels, **bad)
