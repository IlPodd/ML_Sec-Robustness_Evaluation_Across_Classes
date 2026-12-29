"""These run the real AutoAttack, on a linear model whose robustness is known exactly."""

import json

import pandas as pd
import pytest
import torch
from torch import nn

from classrobust import CLASSES, attack, cli

DIM = 3 * 32 * 32


class Linear(nn.Module):
    """Ten random directions; for a linear model the smallest breaking eps has a closed form."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(DIM, 10)
        g = torch.Generator().manual_seed(0)
        self.fc.weight.data = torch.randn(10, DIM, generator=g) / 10
        self.fc.bias.data = torch.zeros(10)

    def forward(self, x):
        return self.fc((x - 0.5).flatten(1))

    @torch.no_grad()
    def breaking_eps(self, x, y):
        """Smallest L-inf radius (x255) that changes the class, ignoring pixel clipping."""
        z, w = self(x), self.fc.weight
        margin = z.gather(1, y[:, None]) - z
        reach = (w[y][:, None] - w[None]).abs().sum(-1)
        return (margin / reach).masked_fill(reach == 0, float("inf")).amin(1) * 255


@pytest.fixture(scope="module")
def problem():
    g = torch.Generator().manual_seed(1)
    # Pixels stay away from 0 and 1, so that clipping never limits an attack.
    x = 0.3 + 0.4 * torch.rand(60, 3, 32, 32, generator=g)
    model = Linear().eval()
    y = model(x).argmax(1)
    y[:5] = (y[:5] + 1) % 10  # five images misclassified before any attack
    return model, x, y


def run(problem, preset, eps, **kw):
    model, x, y = problem
    args = {"batch_size": 16, "device": "cpu", "seed": 0} | kw
    return attack.attack_images(model, x, y, range(len(y)), eps, attack.PRESETS[preset], **args)


@pytest.mark.parametrize("preset", ["fast", "standard"])
def test_finds_the_exact_breaking_epsilon(problem, preset):
    model, x, y = problem
    exact = model.breaking_eps(x, y)
    grid = [float(v) for v in torch.quantile(exact[5:], torch.tensor([0.25, 0.5, 0.75]))]
    rows = run(problem, preset, grid)

    assert (rows["broken_at"][:5] == 0).all() and (rows["broken_by"][:5] == "clean").all()
    for radius, found in zip(exact[5:].tolist(), rows["broken_at"][5:]):
        # Skip images sitting on a grid point, where float rounding decides.
        if min(abs(radius - e) / e for e in grid) < 0.02:
            continue
        expected = next((e for e in grid if e > radius), None)
        assert pd.isna(found) if expected is None else found == expected
    assert rows["broken_at"].isna().any(), "the test needs some survivors"


def test_minimum_finds_the_exact_breaking_epsilon(problem):
    model, x, y = problem
    seen = {}
    rows = run(problem, "minimum", [1.0], on_broken=lambda i, adv, eps: seen.update({i[0]: (adv, eps)}))
    exact = model.breaking_eps(x, y)[5:].double().numpy()
    assert (rows["broken_at"][:5] == 0).all()
    ratio = rows["broken_at"][5:].to_numpy() / exact
    assert 0.9999 < ratio.min() and ratio.max() < 1.01
    assert (rows["broken_by"][5:] == "fmn").all() and (rows["adv_pred"] != rows["label"]).all()
    # The images handed back really are that close, and really are misclassified.
    assert sorted(seen) == list(range(5, 60))
    for i, (adv, eps) in seen.items():
        assert model(adv).argmax(1) != y[i]
        assert (adv - x[i]).abs().max() * 255 == pytest.approx(eps, rel=1e-3)


def test_minimum_leaves_unbreakable_images_alone():
    class Constant(nn.Module):
        def forward(self, x):
            return torch.tensor([[1.0, 0, 0]]) + 0 * x.flatten(1)[:, :1]

    rows = attack.attack_images(Constant(), torch.rand(3, 3, 4, 4), torch.zeros(3, dtype=torch.long), range(3),
                                [1.0], attack.PRESETS["minimum"], 2, "cpu")
    assert rows["broken_at"].isna().all() and (rows["broken_by"] == "").all()


def test_adv_pred_is_wrong_exactly_for_broken_images(problem):
    rows = run(problem, "fast", [2.0, 0.5])
    assert ((rows["adv_pred"] != rows["label"]) == rows["broken_at"].notna()).all()
    assert ((rows["broken_by"] == "") == rows["broken_at"].isna()).all()


def test_same_seed_same_result(problem):
    pd.testing.assert_frame_equal(run(problem, "fast", [1.0]), run(problem, "fast", [1.0]))


def test_perturbations_outside_the_threat_model_are_refused():
    x = torch.full((1, 3, 2, 2), 0.5)
    attack._check_adversarial(x + 0.03, x, 8 / 255)
    for bad in (x + 0.04, x * float("nan")):
        with pytest.raises(RuntimeError):
            attack._check_adversarial(bad, x, 8 / 255)
    with pytest.raises(RuntimeError):
        attack._check_adversarial(x + 0.51, x, 1.0)


def test_command_line_end_to_end(problem, tmp_path, monkeypatch, capsys):
    """Run, interrupt, resume and report, with only the two downloads replaced."""
    model, x, y = problem
    monkeypatch.setattr("robustbench.data.load_cifar10", lambda **kw: (x, y))
    monkeypatch.setattr("robustbench.utils.load_model", lambda *a, **kw: model)
    out, rep = tmp_path / "results", tmp_path / "report"
    argv = ["run", "--models", "A", "B", "--eps", "2", "1", "--attacks", "fast",
            "--chunk-size", "25", "--batch-size", "16", "--device", "cpu", "--out", str(out)]
    cli.main(argv)
    assert "eps 1/255, apgd-ce on 25 images..." in capsys.readouterr().out
    part = out / "A" / "fast" / "parts" / "00001.csv"
    before = part.read_text()

    part.unlink()
    report = ["report", "--results", str(out), "--attacks", "fast", "--out", str(rep)]
    cli.main(report)
    assert "A is incomplete**: 35 of 60" in (rep / "report.md").read_text()

    cli.main(argv)
    assert part.read_text() == before
    sessions = {m: json.loads((out / m / "fast" / "run.json").read_text())["sessions"] for m in "AB"}
    assert len(sessions["A"]) == 2 and len(sessions["B"]) == 1

    cli.main(report)
    assert "incomplete" not in (rep / "report.md").read_text()
    table = pd.read_csv(rep / "summary.csv")
    assert set(table["class"]) <= {"overall", *CLASSES}
    assert table.query("`class` == 'overall' and eps == 0")["correct"].tolist() == [55, 55]
    for name in ("overall", "class_curves", "class_intervals"):
        assert (rep / f"{name}.png").stat().st_size > 10_000

    capsys.readouterr()
    with pytest.raises(SystemExit) as stop:
        cli.main([*argv, "--seed", "1"])
    assert stop.value.code == 2 and "seed" in capsys.readouterr().err
