"""A tiny CLIP with random weights: these check the adapter, not the published models."""

import json

import open_clip
import pandas as pd
import pytest
import torch
from open_clip.model import CLIP, CLIPTextCfg, CLIPVisionCfg

from classrobust import cli, clip


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    model = CLIP(
        embed_dim=16,
        vision_cfg=CLIPVisionCfg(layers=1, width=32, head_width=16, patch_size=16, image_size=64),
        text_cfg=CLIPTextCfg(width=32, heads=2, layers=1),
    ).eval()
    # A wrong mean or std must show up, so these differ from the defaults.
    model.visual.image_mean, model.visual.image_std = (0.4, 0.5, 0.6), (0.2, 0.3, 0.4)
    return model


@pytest.fixture(scope="module")
def images():
    return torch.rand(12, 3, 32, 32, generator=torch.Generator().manual_seed(1))


def test_logits_match_open_clip(tiny, images):
    texts = [clip.PROMPT.format(n) for n in clip.NAMES]
    tokens = open_clip.get_tokenizer("ViT-B-32")(texts)
    big = torch.nn.functional.interpolate(images, (64, 64), mode="bicubic", align_corners=False)
    mean = torch.tensor(tiny.visual.image_mean)[:, None, None]
    std = torch.tensor(tiny.visual.image_std)[:, None, None]
    with torch.no_grad():
        expected, _ = tiny.get_logits((big - mean) / std, tokens)
        got = clip.ZeroShot(tiny, tokens)(images)
    assert got.shape == (12, 10)
    torch.testing.assert_close(got, expected, atol=1e-4, rtol=1e-4)


def test_which_names_mean_clip():
    assert clip.is_clip("clip-b32") and clip.is_clip("hf-hub:org/model")
    assert not clip.is_clip("Wang2023Better_WRN-28-10")


def test_command_line_with_clip(tiny, images, tmp_path, monkeypatch, capsys):
    asked = []

    def create_model(model, pretrained=None, **kw):
        asked.append((model, pretrained, kw["require_pretrained"]))
        return tiny

    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    monkeypatch.setattr("open_clip.create_model", create_model)
    monkeypatch.setattr("open_clip.get_tokenizer", lambda name: tokenizer)
    with torch.no_grad():
        y = clip.load("clip-b32")(images).argmax(1)
    monkeypatch.setattr("robustbench.data.load_cifar10", lambda **kw: (images, y))
    out, rep = tmp_path / "results", tmp_path / "report"
    argv = ["run", "--models", "clip-b32", "hf-hub:org/other", "--attacks", "minimum", "--eps", "0.5",
            "64", "--device", "cpu", "--out", str(out)]
    cli.main(argv)
    assert asked[1:] == [("ViT-B-32", "laion2b_s34b_b79k", True), ("hf-hub:org/other", None, True)]
    config = json.loads((out / "hf-hub_org_other" / "minimum" / "run.json").read_text())["config"]
    assert config["model"] == "hf-hub:org/other" and config["prompt"] == clip.PROMPT

    cli.main(["report", "--results", str(out), "--attacks", "minimum", "--eps", "0.5", "--out", str(rep)])
    assert "ε = 0.5/255" in (rep / "report.md").read_text()
    assert pd.read_csv(rep / "summary.csv")["model"].unique().tolist() == ["clip-b32", "hf-hub:org/other"]

    capsys.readouterr()
    for extra, message in ((["--prompt", "a cat"], "--prompt"), (["--prompt", "a {}"], "prompt")):
        with pytest.raises(SystemExit):
            cli.main([*argv, *extra])
        assert message in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["report", "--results", str(out), "--attacks", "minimum", "--eps", "3", "--out", str(rep)])
    assert "only 0.5, 64" in capsys.readouterr().err
