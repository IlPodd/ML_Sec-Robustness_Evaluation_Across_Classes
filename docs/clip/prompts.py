"""Do the favourite classes of a CLIP model depend on the sentence that describes them?

Classifies the whole CIFAR-10 test set, without attacks, with several sentences:
python docs/clip/prompts.py clip-b32 clip-b32-fare4 clip-b32-tecoa4 > docs/clip/prompts.csv
"""

import csv
import sys

import torch
from robustbench.data import load_cifar10
from torch.nn import functional as F

from classrobust import CLASSES, clip

PROMPTS = (clip.PROMPT, "a photo of a {}.", "a blurry photo of a {}.", "a low resolution photo of a {}.", "{}")


@torch.no_grad()
def main(models) -> None:
    x, y = load_cifar10()
    out = csv.writer(sys.stdout)
    out.writerow(["model", "names", "prompt", "class", "accuracy", "share_of_predictions"])
    for name in models:
        # (class names, sentence) -> one text vector per class
        texts = {}
        for label, names in (("short", clip.NAMES), ("cifar10", CLASSES)):
            for prompt in PROMPTS:
                model = clip.load(name, prompt, names)
                texts[label, prompt] = model.text
            texts[label, "average of all"] = F.normalize(sum(texts[label, p] for p in PROMPTS), dim=0)
        # The image vectors do not depend on the sentence, so they are computed once.
        model.text, model.scale, model.bias = torch.eye(model.text.shape[0]), torch.ones(()), torch.zeros(())
        images = torch.cat([model(b) for b in x.split(250)])
        for (label, prompt), text in texts.items():
            pred = (images @ text).argmax(1)
            for c, title in enumerate(CLASSES):
                out.writerow([name, label, prompt, title, f"{(pred[y == c] == c).float().mean():.4f}",
                              f"{(pred == c).float().mean():.4f}"])
        sys.stdout.flush()


if __name__ == "__main__":
    main(sys.argv[1:])
