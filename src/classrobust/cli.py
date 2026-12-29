"""Command line: ``check`` tests your own model on your own images. ``run`` attacks CIFAR-10
models, ``report`` summarises them, ``frontiers`` analyses published attack results."""

from __future__ import annotations

import argparse
import math
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from . import UsageError

DEFAULT_MODELS = [
    "Peng2023Robust",
    "Wang2023Better_WRN-70-16",
    "Wang2023Better_WRN-28-10",
    "Bai2023Improving_edm",
    "Cui2023Decoupled_WRN-28-10",
]


def _positive(kind):
    def parse(text):
        value = kind(text)
        if not (math.isfinite(value) and value > 0):
            raise argparse.ArgumentTypeError(f"must be positive, got {text}")
        return value
    return parse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="classrobust", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    presets = ["standard", "fast", "original", "minimum"]

    chk = sub.add_parser("check", help="test a model on a folder of images and write an HTML report")
    chk.add_argument("model", help="Hugging Face image classification model (ORG/NAME or a local folder), "
                                   "or a CLIP name as in `run`, which needs no matching labels")
    chk.add_argument("images", type=Path, help="folder with one subfolder of images per class")
    chk.add_argument("--labels", type=Path, metavar="FILE",
                     help="JSON object from folder names to the model's class names or numbers")
    chk.add_argument("--per-class", type=_positive(int), default=20, metavar="N",
                     help="images per class at most, chosen at random (default: 20)")
    chk.add_argument("--eps", nargs="+", type=_positive(float), default=[0.25, 0.5, 1.0, 2.0, 4.0],
                     metavar="E", help="attack sizes in units of 1/255 (default: 0.25 0.5 1 2 4)")
    chk.add_argument("--attacks", choices=["none", *presets], default="minimum",
                     help="`none` tests only noise, blur, contrast and compression, and is quick on a "
                          "CPU (default: minimum)")
    chk.add_argument("--require", nargs="+", default=[], metavar="WHAT=PERCENT",
                     help="fail (exit code 1) if any class is below this accuracy: unchanged=60, noise=, "
                          "blur=, contrast=, jpeg= or attack@1= for an attack at 1/255")
    chk.add_argument("--no-examples", action="store_true", help="leave your images out of the report")
    chk.add_argument("--batch-size", type=_positive(int), default=32)
    chk.add_argument("--seed", type=int, default=0)
    chk.add_argument("--device", help="default: cuda if available, else cpu")
    chk.add_argument("--out", type=Path, default=Path("check_report"))

    run = sub.add_parser("run", help="attack models and store one row per image (resumable)")
    run.add_argument("--models", nargs="+", default=DEFAULT_MODELS, metavar="NAME",
                     help="RobustBench CIFAR-10 Linf names, CLIP short names (clip-b32, clip-b32-tecoa4, "
                          "clip-b32-fare4, clip-l14, clip-l14-fare2) or hf-hub:ORG/NAME for another "
                          "open_clip model (default: the five models of the 2024 study)")
    run.add_argument("--prompt", metavar="TEXT",
                     help="CLIP only: sentence per class, with {} for the class name")
    run.add_argument("--eps", nargs="+", type=_positive(float), default=[8.0], metavar="E",
                     help="perturbation sizes in units of 1/255 (default: 8)")
    run.add_argument("--attacks", choices=presets, default="standard")
    size = run.add_mutually_exclusive_group()
    size.add_argument("--per-class", type=_positive(int), metavar="N",
                      help="first N test images of each class (default: whole test set)")
    size.add_argument("--first-n", type=_positive(int), metavar="N",
                      help="first N test images, whatever their class")
    run.add_argument("--batch-size", type=_positive(int), default=128)
    run.add_argument("--chunk-size", type=_positive(int), default=256,
                     help="images between two saves (default: 256)")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--device", help="default: cuda if available, else cpu")
    run.add_argument("--out", type=Path, default=Path("results"))
    run.add_argument("--data-dir", default="data")
    run.add_argument("--model-dir", default="models")

    rep = sub.add_parser("report", help="write tables and figures from stored runs")
    rep.add_argument("--results", type=Path, default=Path("results"))
    rep.add_argument("--attacks", choices=presets, default="standard")
    rep.add_argument("--eps", type=_positive(float), metavar="E",
                     help="epsilon of the tables (default: the largest of the runs)")
    rep.add_argument("--out", type=Path, default=Path("report"))

    fro = sub.add_parser("frontiers", help="per-class analysis of the published Adversarial "
                                           "Frontiers data (20 models, no GPU)")
    fro.add_argument("--data-dir", type=Path, default=Path("data/frontiers"))
    fro.add_argument("--out", type=Path, default=Path("docs/frontiers"))
    return parser


def cmd_check(args) -> None:
    from .check import run_check

    failures = run_check(args)
    if failures:
        raise SystemExit("classrobust: requirements not met\n  " + "\n  ".join(failures))


def cmd_run(args) -> None:
    # Imported here so that `report` and `--help` do not wait for PyTorch.
    import torch
    from robustbench.data import load_cifar10
    from robustbench.utils import load_model

    from . import clip
    from .attack import PRESETS, attack_images
    from .metrics import robust_at
    from .sampling import select_indices
    from .store import Run

    prompt = args.prompt or clip.PROMPT
    if prompt.count("{}") != 1:
        raise UsageError("--prompt must contain {} once, where the class name goes")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    x, y = load_cifar10(data_dir=args.data_dir)
    indices = select_indices(y, args.per_class, args.first_n)
    x, y = x[indices], y[indices]
    eps = sorted(set(args.eps))
    n_chunks = math.ceil(len(indices) / args.chunk_size)

    for name in args.models:
        # Everything that changes the results is in `config`; resuming with other values fails.
        folder = name.replace(":", "_").replace("/", "_")
        run = Run.open_or_create(args.out / folder / args.attacks, {
            "model": name, "dataset": "cifar10", "norm": "Linf", "eps": eps,
            "attacks": args.attacks, "per_class": args.per_class, "first_n": args.first_n,
            "n_images": len(indices), "chunk_size": args.chunk_size, "seed": args.seed,
            **({"prompt": prompt} if clip.is_clip(name) else {}),
        })
        todo = [c for c in range(n_chunks) if not run.has_chunk(c)]
        if not todo:
            print(f"{name}: already complete")
            continue
        if clip.is_clip(name):
            model = clip.load(name, prompt)
        else:
            model = load_model(name, model_dir=args.model_dir, dataset="cifar10", threat_model="Linf")
        # The attacks need gradients of the input only.
        model = model.to(device).eval().requires_grad_(False)
        run.add_session({
            "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "device": torch.cuda.get_device_name() if device.startswith("cuda") else device,
            "batch_size": args.batch_size,
            "parameters": sum(p.numel() for p in model.parameters()),
            "python": platform.python_version(),
            **{p: version(p) for p in ("classrobust", "torch", "robustbench", "autoattack",
                                       "open_clip_torch")},
        })
        print(f"{name}: {len(todo)} of {n_chunks} chunks to do on {device}", flush=True)
        for c in todo:
            start = time.time()
            part = slice(c * args.chunk_size, (c + 1) * args.chunk_size)
            rows = attack_images(model, x[part], y[part], indices[part], eps,
                                 PRESETS[args.attacks], args.batch_size, device, args.seed,
                                 progress=True)
            run.write_chunk(c, rows)
            print(f"  chunk {c + 1}/{n_chunks}: {robust_at(rows, eps[-1]).mean():.1%} robust at "
                  f"{eps[-1]:g}/255 ({time.time() - start:.0f} s)", flush=True)
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()


def cmd_report(args) -> None:
    from .report import build

    print(build(args.results, args.out, args.attacks, args.eps))
    print(f"Written to {args.out}/")


def cmd_frontiers(args) -> None:
    from .frontiers import build

    print(build(args.data_dir, args.out))
    print(f"Written to {args.out}/")


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        {"check": cmd_check, "run": cmd_run, "report": cmd_report, "frontiers": cmd_frontiers}[args.command](args)
    except UsageError as err:
        parser.exit(2, f"classrobust: {err}\n")


if __name__ == "__main__":
    main()
