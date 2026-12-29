"""The `check` command, on tiny models with random weights saved in Hugging Face format."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from classrobust import UsageError, attack, check, cli, page

NAMES = ["cat, tabby", "dog", "tree frog"]


def save_model(path, names=NAMES, **processor):
    from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor

    torch.manual_seed(0)
    config = ViTConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
                       image_size=32, patch_size=8, id2label=dict(enumerate(names)),
                       label2id={n: i for i, n in enumerate(names)}, initializer_range=0.5)
    ViTForImageClassification(config).save_pretrained(path)
    # An unusual mean and std, so that a mistake in either one shows up.
    ViTImageProcessor(**{"size": {"height": 32, "width": 32}, "image_mean": [0.4, 0.5, 0.6],
                         "image_std": [0.2, 0.3, 0.4]} | processor).save_pretrained(path)
    return str(path)


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return save_model(tmp_path_factory.mktemp("model"))


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    root = tmp_path_factory.mktemp("images")
    rng = np.random.default_rng(0)
    for name in ("Tabby", "dog", "tree_frog"):
        (root / name / "more").mkdir(parents=True)
        for i in range(6):
            where = root / name / ("more" if i % 2 else "") / f"{i}.png"
            Image.fromarray(rng.integers(0, 256, (40, 50, 3), dtype=np.uint8)).save(where)
        (root / name / "notes.txt").write_text("not an image")
    return root


def test_find_images(folder, tmp_path):
    found = check.find_images(folder, 4, seed=0)
    assert {k: len(v) for k, v in found.items()} == {"Tabby": 4, "dog": 4, "tree_frog": 4}
    assert found == check.find_images(folder, 4, seed=0) != check.find_images(folder, 4, seed=1)
    with pytest.raises(UsageError, match="two subfolders"):
        check.find_images(folder / "dog", 4, seed=0)
    (tmp_path / "bad.png").write_bytes(b"no")
    with pytest.raises(UsageError, match="bad.png"):
        check.open_image(tmp_path / "bad.png")


def test_match_labels():
    assert check.match_labels(["Tabby", "tree_frog", "1"], NAMES) == {"Tabby": 0, "tree_frog": 2, "1": 1}
    assert check.match_labels(["a", "b"], NAMES, {"a": "dog", "b": 2}) == {"a": 1, "b": 2}
    assert check.match_labels(["n02", "dog"], NAMES, codes=["n01", "n03", "n02"]) == {"n02": 2, "dog": 1}
    # A class called "1" wins over class number 1.
    assert check.match_labels(["1", "0"], ["1", "0"]) == {"1": 0, "0": 1}
    for folders, names, message in ((["dogs"], NAMES, "similar: dog"), (["crane"], ["crane", "crane"], "several"),
                                    (["cat", "tabby"], NAMES, "all mean"), (["7"], NAMES, "not a class")):
        with pytest.raises(UsageError, match=message):
            check.match_labels(folders, names)


@pytest.mark.parametrize("processor", [{}, {"do_normalize": False}])
def test_same_logits_as_transformers(tmp_path, folder, processor):
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    name = save_model(tmp_path, **processor)
    image = check.open_image(folder / "dog" / "0.png")
    ours = check.load_huggingface(name, image)
    x = ours.pixels(image)[None]
    with torch.no_grad():
        expected = AutoModelForImageClassification.from_pretrained(name).eval()(
            **AutoImageProcessor.from_pretrained(name)(image, return_tensors="pt")).logits
        got = ours.model.eval()(x)
    assert 0 <= x.min() and x.max() <= 1
    torch.testing.assert_close(got, expected, atol=1e-3, rtol=1e-3)


def test_timm_models_get_imagenet_names(tmp_path, folder):
    import timm
    from transformers import TimmWrapperConfig, TimmWrapperForImageClassification

    # As published on Hugging Face: without class names in the file.
    cfg = timm.get_pretrained_cfg("resnet18.a3_in1k").to_dict()
    config = TimmWrapperConfig.from_dict({"architecture": "resnet18", "num_classes": 1000, "pretrained_cfg": cfg})
    TimmWrapperForImageClassification(config).save_pretrained(tmp_path)
    loaded = check.load_huggingface(str(tmp_path), check.open_image(folder / "dog" / "0.png"))
    assert loaded.names[0].startswith("tench") and loaded.codes[497] == "n03028079"
    folders = ["n03028079", "monastery"]
    assert check.match_labels(folders, loaded.names, codes=loaded.codes) == {"n03028079": 497, "monastery": 663}


def test_unsupported_preprocessing_is_refused(tmp_path, folder):
    name = save_model(tmp_path, do_rescale=False)
    with pytest.raises(UsageError, match="not supported"):
        check.load_huggingface(name, check.open_image(folder / "dog" / "0.png"))


def test_corruptions_are_valid_images_and_repeatable():
    x = torch.rand(2, 3, 48, 48, generator=torch.Generator().manual_seed(0))
    for name in check.CORRUPTIONS:
        y = check.corrupt(name, x, 0)
        assert y.shape == x.shape and 0 <= y.min() and y.max() <= 1 and (y - x).abs().mean() > 0.01
        assert torch.equal(y, check.corrupt(name, x, 0))


# APGD-DLR needs three classes and APGD-T four: just enough, and too few.
@pytest.mark.parametrize("preset, n_classes", [("original", 3), ("original", 2), ("fast", 4), ("fast", 3), ("minimum", 2)])
def test_attacks_work_with_few_classes(preset, n_classes):
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 8 * 8, n_classes)).requires_grad_(False)
    x = 0.4 + 0.2 * torch.rand(8, 3, 8, 8)
    y, seen = net(x).argmax(1), []
    rows = attack.attack_images(net, x, y, range(8), [60.0], attack.attacks_for(preset, n_classes), 8, "cpu",
                                on_broken=lambda i, adv, eps: seen.extend(i) or (net(adv).argmax(1) != y[i]).all())
    assert sorted(seen) == rows.index[rows["broken_at"].notna()].tolist() != []


def test_fisher_matches_the_tea_tasting_table():
    assert page.p_weaker(1, 4, 3, 4) == pytest.approx(17 / 70)
    assert page.p_weaker(4, 4, 3, 4) == pytest.approx(1)


def result(names=("a, first", "b", "c"), n=40, eps=(1.0, 2.0)):
    """Class 0 fails under noise, class 1 is attacked first, class 2 is taken for class 0."""
    label = np.repeat([0, 1, 2], n)
    d = pd.DataFrame({"path": "x", "label": label, "clean_pred": label})
    d.loc[d.index[-30:], "clean_pred"] = 0
    for c in check.CORRUPTIONS:
        d[c] = d["clean_pred"]
    d.loc[:29, "noise"] = 1
    d["broken_at"] = np.where(d["clean_pred"] != label, 0, np.where(label == 1, 1.0, 2.0))
    d["broken_by"], d["adv_pred"] = "apgd-ce", 2 - label // 2
    return check.Result(list(names), d, list(eps), ("apgd-ce",), {}, (32, 32))


def test_findings_name_the_planted_problems():
    found = dict(page.findings(result()))
    assert found["Weak even without changes: c"] == "10 of 40 correct, against 100% for the other classes."
    assert found["Most harmful everyday change: noise"].startswith("It breaks 33%")
    assert found["Classes hit clearly harder than the others"] == "Noise: a (10 of 40 survive)."
    assert "0 of 40 survive, against 100%" in found["Easiest to attack: b"]
    assert found["Most common mistake: c taken for a"].startswith("30 of 40")


def test_findings_from_smallest_perturbations():
    r = result()
    r.attacks = ("fmn",)
    broken = r.images["broken_at"] > 0
    r.images.loc[broken, "broken_at"] = np.where(r.images["label"] == 1, 0.3, 1.7)[broken]
    found = dict(page.findings(r))
    assert any("ε = 1.7/255" in title for title in found)
    r.images.loc[r.images.index[:40], "broken_at"] = np.linspace(1.5, 3, 40)
    r.images.loc[r.images.index[40:60], "broken_at"] = np.nan  # some images never break
    assert page.median_eps(r.images) == pytest.approx(r.images["broken_at"][broken].fillna(9).median())


def test_requirements_are_parsed_and_checked():
    r = result()
    required = check.parse_requirements(["unchanged=30", "noise=20", "attack@1=50"], r.eps)
    assert required == {"unchanged": 0.3, "noise": 0.2, 1.0: 0.5}
    assert check.unmet(r, required) == ["unchanged: c 25%, below 30%", "attack at 1/255: b 0%, below 50%",
                                        "attack at 1/255: c 25%, below 50%"]
    for bad in ("noise", "noise=x", "noise=nan", "noise=101", "fog=3", "attack@3=5"):
        with pytest.raises(UsageError, match="cannot use --require"):
            check.parse_requirements([bad], r.eps)


def test_findings_do_not_blame_a_class_for_noise():
    r = result(n=3)
    r.images["clean_pred"] = r.images["label"]
    r.images.loc[0, "clean_pred"] = 1
    assert not any("Weak" in title for title, _ in page.findings(r))


def test_table_stops_once_no_image_survives():
    text = page.render(result(eps=(1.0, 2.0, 4.0, 8.0)), "m", {})
    assert "ε = 2/255" in text and "ε = 4/255" not in text and "larger attacks" in text
    assert "larger attacks" not in page.render(result(), "m", {})


def test_names_cannot_inject_html():
    text = page.render(result(names=("<img src=x onerror=a()>", '"><script>b()</script>', "c")), "<b>m</b>", {})
    for bad in ("<img src=x", "<script>b", "<b>m"):
        assert bad not in text
    text = page.summary(result(names=("<img src=x>", "[a](b)", "c")), "m", [])
    assert "<img" not in text and "[a](b)" not in text


def test_command_line(model, folder, tmp_path, capsys):
    argv = ["check", model, str(folder), "--device", "cpu", "--eps", "1", "64", "--out", str(tmp_path)]
    cli.main(argv)
    text, table = (tmp_path / "report.html").read_text(), pd.read_csv(tmp_path / "images.csv")
    assert len(table) == 18 and set(table["label"]) == set(NAMES)
    assert "Under attack" in text and "data:image/png" in text and "http" not in text
    # Another program's view of the same thing: the predictions of the plain pipeline.
    from transformers import pipeline
    top = [r[0]["label"] for r in pipeline("image-classification", model=model, device="cpu")(
        [str(folder / p) for p in table["path"]])]
    assert table["clean_pred"].tolist() == top

    cli.main([*argv, "--no-examples", "--per-class", "2"])
    assert "data:image" not in (tmp_path / "report.html").read_text()
    cli.main([*argv, "--attacks", "none"])
    assert "Under attack" not in (tmp_path / "report.html").read_text()
    assert "broken_at" not in pd.read_csv(tmp_path / "images.csv")

    summary = (tmp_path / "summary.md").read_text()
    assert "18 images" in summary and "not met" not in summary
    with pytest.raises(SystemExit) as stop:
        cli.main([*argv, "--attacks", "none", "--require", "unchanged=100", "blur=0"])
    assert "unchanged: " in stop.value.code and "blur" not in stop.value.code  # a string means exit code 1
    assert "not met" in (tmp_path / "summary.md").read_text()

    capsys.readouterr()
    (tmp_path / "l.json").write_text(json.dumps({"dog": "wolf"}))
    with pytest.raises(SystemExit):
        cli.main([*argv, "--labels", str(tmp_path / "l.json")])
    assert "'wolf' is not a class" in capsys.readouterr().err


def test_command_line_with_clip(folder, tmp_path, monkeypatch):
    import open_clip
    from open_clip.model import CLIP, CLIPTextCfg, CLIPVisionCfg

    torch.manual_seed(0)
    tiny = CLIP(16, CLIPVisionCfg(layers=1, width=32, head_width=16, patch_size=16, image_size=32),
                CLIPTextCfg(width=32, heads=2, layers=1))
    tiny.visual.image_mean, tiny.visual.image_std = (0.4, 0.5, 0.6), (0.2, 0.3, 0.4)
    tiny.visual.preprocess_cfg = {"size": (32, 32), "mean": (0.4, 0.5, 0.6), "std": (0.2, 0.3, 0.4)}
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    monkeypatch.setattr("open_clip.create_model", lambda *a, **kw: tiny)
    monkeypatch.setattr("open_clip.get_tokenizer", lambda name: tokenizer)
    cli.main(["check", "clip-b32", str(folder), "--attacks", "none", "--device", "cpu", "--out", str(tmp_path)])
    assert set(pd.read_csv(tmp_path / "images.csv")["label"]) == {"Tabby", "dog", "tree frog"}
