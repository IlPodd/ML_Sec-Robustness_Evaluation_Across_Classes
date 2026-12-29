import numpy as np
import pytest

from classrobust import UsageError, frontiers
from classrobust.frontiers import Norm

LABELS = np.repeat(np.arange(10), 4)


def test_count_weakest_orders_by_number_of_models():
    per_class = np.ones((3, 10))
    per_class[0, 4] = per_class[1, 3] = per_class[2, 3] = 0
    assert frontiers.count_weakest(per_class) == "cat 2, deer 1"


def test_average_weakest_reports_how_sure_it_is():
    standing = np.ones((2, 40), dtype=bool)
    standing[:, LABELS == 3] = False
    clear = frontiers.average_weakest(standing, LABELS)
    assert (clear["class"], clear["accuracy"], clear["confidence"]) == ("cat", 0, 1)

    # Cat and deer both keep half of their images: either may come out weakest.
    standing[:, (LABELS == 3) | (LABELS == 4)] = [True, True, False, False] * 2
    tie = frontiers.average_weakest(standing, LABELS)
    assert tie["class"] == "cat" and 0.4 < tie["confidence"] < 0.9
    assert tie["low"] < 0.5 < tie["high"]


def test_ranking_swaps_separates_clear_flips_from_noise():
    budgets = range(1, 17)
    a = np.repeat([3.0, 12.0], 200)  # weaker at small budgets, stronger at large ones
    b = np.full(400, 8.0)
    c = b.copy()
    c[0], c[1] = 4.0, 12.0  # differs from b on two images only
    norm = Norm("Linf", ["a", "b", "c"], np.stack([a, b, c]), 60)
    assert frontiers.ranking_swaps(norm, budgets) == (3, 2, 3)


def test_shared_failures_against_chance():
    broken = np.zeros((2, 40), dtype=bool)
    broken[:, ::4] = True  # both models fail on the same quarter of every class
    observed, expected = frontiers.shared_failures(broken, LABELS)
    assert observed.tolist() == [0.75, 0, 0.25]
    assert expected == pytest.approx([0.5625, 0.375, 0.0625])


def test_load_drops_models_without_robustness(tmp_path):
    good, bad = np.full(40, 100.0), np.zeros(40)
    arrays = {}
    for n in frontiers.REFERENCE:
        arrays |= {f"{n}/frontier": np.stack([good, bad]), f"{n}/models": np.array(["good", "bad"]),
                   f"{n}/eps_max": 50.0}
    np.savez(tmp_path / "reference_cifar10.npz", **arrays)
    np.savez(tmp_path / "cifar10_eval_1000.npz", y=LABELS)
    labels, norms, excluded = frontiers.load(tmp_path)
    assert excluded == ["bad"]
    assert [n.name for n in norms] == ["Linf", "L2", "L1", "L0"]
    assert all(n.models == ["good"] for n in norms)
    assert norms[0].cap == 50 * 255 and norms[1].cap == 50


def test_a_changed_download_is_refused(tmp_path, monkeypatch):
    (tmp_path / "remote").mkdir()
    for name in frontiers.FILES:
        (tmp_path / "remote" / name).write_bytes(b"something else")
    monkeypatch.setattr(frontiers, "URL", (tmp_path / "remote").as_uri() + "/")
    with pytest.raises(UsageError, match="not the expected file"):
        frontiers.download(tmp_path / "local")
    assert not list((tmp_path / "local").iterdir())
