"""``classrobust check``: test any image classifier on a folder of images."""

from __future__ import annotations

import difflib
import io
import json
import re
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torch import nn
from torchvision.transforms import Compose, Normalize
from torchvision.transforms.functional import gaussian_blur, normalize, to_pil_image, to_tensor

from . import UsageError, clip
from .attack import attack_images, attacks_for, predict
from .metrics import robust_at
from .minimum import GRADIENTS

SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# --- Images -----------------------------------------------------------------------------

def find_images(root: Path, per_class: int, seed: int) -> dict[str, list[Path]]:
    """Up to ``per_class`` random images from each subfolder of ``root``."""
    if not root.is_dir():
        raise UsageError(f"{root} is not a folder")
    rng = np.random.default_rng(seed)  # the first files are often near-duplicates
    found = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        files = sorted(p for p in folder.rglob("*")
                       if p.suffix.lower() in SUFFIXES and not p.name.startswith("."))
        if files:
            chosen = rng.permutation(len(files))[:per_class]
            found[folder.name] = [files[i] for i in sorted(chosen)]
    if len(found) < 2:
        raise UsageError(f"{root} needs at least two subfolders with images, one per class; "
                         f"found {len(found)}")
    return found


def open_image(path: Path) -> Image.Image:
    try:
        with Image.open(path) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError) as err:
        raise UsageError(f"cannot read {path}: {err}") from err


# --- Models -----------------------------------------------------------------------------

@dataclass
class Classifier:
    """A model that takes pixels in [0, 1], so that attacks can be limited to valid images."""

    model: nn.Module
    names: list[str]  # class name of each output
    pixels: object  # PIL image -> tensor in [0, 1] at the model's input size
    codes: list[str] | None = None  # another name for each output, such as "n01440764"


class _HuggingFace(nn.Module):
    def __init__(self, model: nn.Module, mean, std):
        super().__init__()
        self.model, self.mean, self.std = model, mean, std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(normalize(x, self.mean, self.std)).logits


def _split(transform: Compose):
    """Separate the final normalization, which has to happen inside the attacked model."""
    *first, last = transform.transforms
    if not isinstance(last, Normalize):
        raise UsageError("this model prepares its images in a way that is not supported")
    return Compose(first), torch.as_tensor(last.mean).tolist(), torch.as_tensor(last.std).tolist()


def _processor_parts(processor):
    if hasattr(processor, "val_transforms"):  # timm models
        return _split(processor.val_transforms)
    if getattr(processor, "do_normalize", False):
        mean, std = list(processor.image_mean), list(processor.image_std)
    else:
        mean, std = [0.0] * 3, [1.0] * 3
    return (lambda im: processor(im, do_normalize=False, return_tensors="pt")["pixel_values"][0]), mean, std


def load_huggingface(name: str, sample: Image.Image) -> Classifier:
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    try:
        processor = AutoImageProcessor.from_pretrained(name)
        model = AutoModelForImageClassification.from_pretrained(name).float()
    except (OSError, ValueError, ImportError) as err:
        raise UsageError(f"cannot load {name} as an image classification model: {err}") from err
    pixels, mean, std = _processor_parts(processor)

    # Moving the normalization must not change what the model sees.
    ours, theirs = pixels(sample), processor(sample, return_tensors="pt")["pixel_values"][0]
    if (ours.shape != theirs.shape or ours.shape[0] != 3 or ours.min() < -1e-6 or ours.max() > 1 + 1e-6
            or (normalize(ours, mean, std) - theirs).abs().max() > 1e-3):
        raise UsageError(f"{name} prepares its images in a way that is not supported")
    names = [str(model.config.id2label[i]) for i in range(len(model.config.id2label))]
    if len(names) < 2 or getattr(model.config, "problem_type", None) == "multi_label_classification":
        raise UsageError(f"{name} does not choose one class among several")
    names, codes = _readable(names, model.config)
    # Resizing can overshoot by a rounding error.
    return Classifier(_HuggingFace(model, mean, std), names, lambda im: pixels(im).clamp(0, 1), codes)


def _readable(names: list[str], config) -> tuple[list[str], list[str]]:
    """Readable names, and a second name for each: for ImageNet, the code of its image folder."""
    from timm.data import ImageNetInfo, infer_imagenet_subset

    subset = infer_imagenet_subset({"num_classes": len(names)})
    if subset:
        info = ImageNetInfo(subset)
        described = [info.index_to_description(i) for i in range(len(names))]
        codes = [info.index_to_label_name(i) for i in range(len(names))]
        same = np.mean([n in (c, d) or n.split(",")[0] == d.split(",")[0]
                        for n, c, d in zip(names, codes, described)])
        tag = str((getattr(config, "pretrained_cfg", None) or {}).get("tag") or "")
        if same > 0.9 or (names[0] == "LABEL_0" and re.search(r"in\d+k", tag)):
            return described, codes
    return names, names


def load_clip(name: str, folders: list[str]) -> Classifier:
    from open_clip.transform import PreprocessCfg, image_transform_v2

    names = [f.replace("_", " ") for f in folders]
    model = clip.load(name, names=names)
    transform = image_transform_v2(PreprocessCfg(**model.visual.preprocess_cfg), is_train=False)
    pixels, *_ = _split(transform)
    return Classifier(model, names, pixels)


# --- Labels -----------------------------------------------------------------------------

def _plain(text: str) -> str:
    return re.sub(r"[\s_\-]+", " ", text).strip().lower()


def match_labels(folders: list[str], names: list[str], given: dict | None = None,
                 codes: list[str] | None = None) -> dict[str, int]:
    """Model output for each folder, by name, by one of its synonyms, by code or by number."""
    index: dict[str, set[int]] = {}
    for i, name in enumerate(names):
        code = [_plain(codes[i])] if codes else []
        for alias in {_plain(name), *code, *(_plain(part) for part in name.split(","))}:
            index.setdefault(alias, set()).add(i)

    given = given or {}
    matched, problems = {}, []
    for folder in folders:
        wanted = str(given.get(folder, folder))
        hits = index.get(_plain(wanted), set())
        if not hits and wanted.isdecimal() and int(wanted) < len(names):
            hits = {int(wanted)}
        if len(hits) == 1:
            matched[folder] = next(iter(hits))
        elif hits:
            problems.append(f"'{wanted}' is the name of several classes: {sorted(hits)}")
        else:
            near = difflib.get_close_matches(_plain(wanted), index, n=3)
            problems.append(f"'{wanted}' is not a class of the model"
                            + (f"; similar: {', '.join(near)}" if near else ""))
    for i in sorted(set(matched.values())):
        same = [f for f, j in matched.items() if j == i]
        if len(same) > 1:
            problems.append(f"folders {', '.join(same)} all mean '{names[i]}'")
    if problems:
        more = f"\n  ... and {len(problems) - 10} more" if len(problems) > 10 else ""
        raise UsageError("folders and model classes do not match:\n  " + "\n  ".join(problems[:10])
                         + more + "\nRename the folders, or pass --labels with a JSON object such as "
                         '{"my_folder": "model class"}. Class numbers work too.')
    return matched


# --- Corruptions ------------------------------------------------------------------------

def _noise(x, rng):
    return x + 0.12 * torch.randn(x.shape, generator=rng)


def _blur(x, rng):
    sigma = 2 * x.shape[-1] / 224  # the same blur, relative to the picture, at any input size
    return gaussian_blur(x, 2 * int(4 * sigma + 0.5) + 1, sigma)


def _contrast(x, rng):
    mean = x.mean((-2, -1), keepdim=True)
    return (x - mean) * 0.3 + mean


def _jpeg(x, rng):
    out = []
    for image in x:
        buffer = io.BytesIO()
        to_pil_image(image).save(buffer, "JPEG", quality=18)
        out.append(to_tensor(Image.open(buffer)))
    return torch.stack(out)


# Strengths of level 2 of 5 in ImageNet-C (Hendrycks and Dietterich, 2019).
CORRUPTIONS = {"noise": _noise, "blur": _blur, "low contrast": _contrast, "JPEG": _jpeg}


def corrupt(name: str, x: torch.Tensor, seed: int) -> torch.Tensor:
    return CORRUPTIONS[name](x, torch.Generator().manual_seed(seed)).clamp(0, 1)


# --- The check --------------------------------------------------------------------------

@dataclass
class Example:
    """An image and its adversarial version, both in [0, 1]."""

    position: int
    eps: float
    before: torch.Tensor
    after: torch.Tensor


@dataclass
class Result:
    names: list[str]
    images: pd.DataFrame  # path, label, clean_pred, one column per corruption, attack columns
    eps: list[float]  # empty without attacks
    attacks: tuple[str, ...]
    examples: dict[int, Example]  # first broken image of each class
    size: tuple[int, int]

    def correct(self) -> pd.DataFrame:
        """One column per condition, saying which images are still classified correctly."""
        d = self.images
        table = {"unchanged": d["clean_pred"] == d["label"]}
        table |= {c: d[c] == d["label"] for c in CORRUPTIONS}
        table |= {e: robust_at(d, e) for e in self.eps}
        return pd.DataFrame(table)


def evaluate(classifier: Classifier, x, y, paths, eps, preset, batch_size, device, seed) -> Result:
    model = classifier.model.to(device).eval().requires_grad_(False)
    clean = predict(model, x, batch_size, device)
    images = pd.DataFrame({"path": paths, "label": y.tolist(), "clean_pred": clean.tolist()})
    print(f"  unchanged: {(clean == y).float().mean():.1%} correct", flush=True)
    for name in CORRUPTIONS:
        images[name] = predict(model, corrupt(name, x, seed), batch_size, device).tolist()
        print(f"  {name}: {(images[name] == images['label']).mean():.1%} correct", flush=True)

    attacks, examples = (), {}
    if preset == "none":
        eps = []
    else:
        with torch.no_grad():
            attacks = attacks_for(preset, model(x[:1].to(device)).shape[1])
        _announce_cost(model, x, batch_size, device, int((clean == y).sum()), attacks)

        def keep(positions, x_adv, size):
            for i, adv in zip(positions, x_adv.cpu()):
                examples.setdefault(int(y[i]), Example(i, size, x[i], adv))

        rows = attack_images(model, x, y, range(len(y)), eps, attacks, batch_size, device, seed,
                             progress=True, on_broken=keep)
        images[["broken_at", "broken_by", "adv_pred"]] = rows[["broken_at", "broken_by", "adv_pred"]]
    return Result(classifier.names, images, sorted(eps), attacks, examples, tuple(x.shape[-2:]))


def _announce_cost(model, x, batch_size, device, n, attacks) -> None:
    """Time one gradient, since an attack is hundreds of them, and say what to expect."""
    steps = sum({"apgd-ce": 100, "apgd-dlr": 100, "apgd-t": 900, "fmn": GRADIENTS}.get(a, 0) for a in attacks)
    batch = x[:batch_size].to(device)
    for _ in range(2):  # the first call is slower
        start = time.time()
        probe = batch.clone().requires_grad_()
        (grad,) = torch.autograd.grad(model(probe).logsumexp(1).sum(), probe)
        grad.sum().item()
        seconds = time.time() - start
    minutes = seconds / len(batch) * n * steps / 60
    amount = f"about {max(1, round(minutes))} min"
    if attacks == ("fmn",):
        print(f"  attacks: {amount} on {device}", flush=True)
        return
    slow = " FAB and Square come on top." if {"fab-t", "square"} & set(attacks) else ""
    print(f"  attacks: up to {amount} per epsilon on {device}, much less if images break early.{slow}",
          flush=True)


def parse_requirements(texts: list[str], eps: list[float]) -> dict:
    """``["blur=30", "attack@1=10"]`` to minimum accuracies per condition of `Result.correct`."""
    known = {"unchanged": "unchanged", "noise": "noise", "blur": "blur", "contrast": "low contrast",
             "jpeg": "JPEG", **{f"attack@{e:g}": e for e in eps}}
    out = {}
    for text in texts:
        what, _, value = text.partition("=")
        try:
            percent = float(value)
        except ValueError:
            percent = -1
        if what not in known or not 0 <= percent <= 100:
            raise UsageError(f"cannot use --require {text}. Write WHAT=PERCENT, where WHAT is one of "
                             + ", ".join(known))
        out[known[what]] = percent / 100
    return out


def unmet(result: Result, required: dict) -> list[str]:
    """One line for each class below a required accuracy."""
    correct, label = result.correct(), result.images["label"]
    out = []
    for condition, least in required.items():
        name = condition if isinstance(condition, str) else f"attack at {condition:g}/255"
        for c, value in correct[condition].groupby(label).mean().items():
            if value < least:
                out.append(f"{name}: {result.names[c]} {value:.0%}, below {least:.0%}")
    return out


def run_check(args) -> list[str]:
    """Write the report; return the requirements that were not met."""
    from .page import render, summary

    eps = [] if args.attacks == "none" else sorted(set(args.eps))
    required = parse_requirements(args.require, eps)  # before any slow work

    files = find_images(args.images, args.per_class, args.seed)
    folders = list(files)
    given = None
    if args.labels:
        try:
            given = json.loads(args.labels.read_text())
        except (OSError, ValueError) as err:
            raise UsageError(f"cannot read {args.labels}: {err}") from err
        if not isinstance(given, dict):
            raise UsageError(f"{args.labels} must hold a JSON object")

    if clip.is_clip(args.model):
        if given:
            raise UsageError("CLIP takes its classes from the folder names; --labels does not apply")
        classifier = load_clip(args.model, folders)
        label = {f: i for i, f in enumerate(folders)}
    else:
        classifier = load_huggingface(args.model, open_image(files[folders[0]][0]))
        label = match_labels(folders, classifier.names, given, classifier.codes)

    paths = [p for f in folders for p in files[f]]
    y = torch.tensor([label[f] for f in folders for _ in files[f]])
    x = torch.stack([classifier.pixels(open_image(p)) for p in paths])
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{args.model}: {len(y)} images, {len(folders)} classes, on {device}", flush=True)

    result = evaluate(classifier, x, y, [str(p.relative_to(args.images)) for p in paths],
                      eps, args.attacks, args.batch_size, device, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    named = result.images.copy()
    for column in named.columns.intersection(["label", "clean_pred", "adv_pred", *CORRUPTIONS]):
        named[column] = [result.names[i] for i in named[column]]
    named.to_csv(args.out / "images.csv", index=False)
    if args.no_examples:
        result.examples.clear()
    software = {p: version(p) for p in ("classrobust", "torch", "transformers", "autoattack")}
    (args.out / "report.html").write_text(
        render(result, args.model, {"seed": args.seed, "device": device, **software}), encoding="utf-8")
    failures = unmet(result, required)
    (args.out / "summary.md").write_text(summary(result, args.model, failures), encoding="utf-8")
    print(f"Written to {args.out / 'report.html'}")
    return failures
