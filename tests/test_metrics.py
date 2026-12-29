import math

import pandas as pd
import pytest

from classrobust import metrics

NAN = float("nan")


def images(rows):
    return pd.DataFrame(rows, columns=["label", "broken_at", "broken_by"]).assign(index=range(len(rows)))


def test_wilson_matches_reference_values():
    # Newcombe (1998), Table I, Wilson score method without continuity correction.
    assert metrics.wilson(81, 263) == pytest.approx((0.2553, 0.3662), abs=1e-4)
    assert metrics.wilson(15, 148) == pytest.approx((0.0624, 0.1605), abs=1e-4)
    assert metrics.wilson(0, 20) == pytest.approx((0.0, 0.1611), abs=1e-4)


def test_summary_counts_by_class_and_epsilon():
    table = metrics.summarize(images([
        (0, 0.0, "clean"), (0, 4.0, "apgd-ce"), (0, 8.0, "apgd-t"), (0, NAN, ""),
        (3, 8.0, "apgd-ce"), (3, 8.0, "apgd-ce"),
    ]), [8.0, 4.0]).set_index(["class", "eps"])

    assert table.loc["airplane", "correct"].tolist() == [3, 2, 1]
    assert table.loc["airplane", "accuracy"].tolist() == [0.75, 0.5, 0.25]
    # One of the four was already wrong, so survival is out of the other three.
    assert table.loc[("airplane", 8.0), "survival"] == pytest.approx(1 / 3)
    assert table.loc["cat", "correct"].tolist() == [2, 2, 0]
    assert table.loc["overall", "correct"].tolist() == [5, 4, 1]
    assert set(table.index.get_level_values("class")) == {"overall", "airplane", "cat"}


def test_survival_is_undefined_when_no_image_was_correct():
    table = metrics.summarize(images([(0, 0.0, "clean")]), [8.0])
    assert table["survival"].map(math.isnan).all()


def test_square_gain_ignores_larger_epsilons():
    data = images([(0, 4.0, "square"), (0, 8.0, "square"), (0, 4.0, "apgd-t"), (0, NAN, "")])
    assert metrics.square_gain(data, 4) == 0.25
    assert metrics.square_gain(data, 8) == 0.5


def test_weakest_overall_uses_the_whole_curve():
    # Neither class keeps anything at 8, but cats are lost earlier.
    data = images([(3, 1.0, ""), (3, 2.0, ""), (4, 4.0, ""), (4, 8.0, "")])
    assert metrics.weakest_overall(metrics.summarize(data, [1.0, 2.0, 4.0, 8.0])) == "cat"


def test_mistaken_for_counts_only_images_broken_so_far():
    data = images([(3, 0.0, "clean"), (3, 4.0, ""), (3, 4.0, ""), (3, 8.0, ""), (5, NAN, "")])
    data["adv_pred"] = [4, 5, 5, 6, 5]
    (row,) = metrics.mistaken_for(data, 4).to_dict("records")
    assert row == {"class": "cat", "broken": 3, "taken_for": "dog", "share": pytest.approx(2 / 3)}
