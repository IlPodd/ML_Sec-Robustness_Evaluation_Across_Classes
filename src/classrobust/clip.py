"""CLIP models as zero-shot CIFAR-10 classifiers that AutoAttack can attack.

CLIP scores how well an image matches a sentence. With one sentence per class, the best
match is the predicted class. CLIP image encoders are also the "eyes" of many multimodal
language models, which is what makes their weak classes interesting.

The setup follows the CIFAR-10 evaluation in the Robust CLIP code (Schlarmann et al., ICML
2024): the same sentences, and an attack on the original 32x32 pixels, with the enlargement
to CLIP's input size inside the model. Perturbations are therefore comparable with those of
the RobustBench models.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import normalize, resize

PROMPT = "This is a photo of a {}"
NAMES = ("plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")

# Short name -> (open_clip model, open_clip weights). The three B/32 models share the same
# starting weights, so they differ only in the adversarial fine-tuning.
ALIASES = {
    "clip-b32": ("ViT-B-32", "laion2b_s34b_b79k"),
    "clip-b32-tecoa4": ("hf-hub:chs20/TeCoA4-ViT-B-32-laion2B-s34B-b79K", None),
    "clip-b32-fare4": ("hf-hub:chs20/FARE4-ViT-B-32-laion2B-s34B-b79K", None),
    # The size that LLaVA-1.5 builds on. About 15 times slower to attack than B/32.
    "clip-l14": ("ViT-L-14-quickgelu", "openai"),
    "clip-l14-fare2": ("hf-hub:chs20/fare2-clip", None),
}


def is_clip(name: str) -> bool:
    return name in ALIASES or name.startswith("hf-hub:")


class ZeroShot(nn.Module):
    """Logits of an open_clip model for a fixed set of sentences, for images in [0, 1]."""

    def __init__(self, clip: nn.Module, tokens: torch.Tensor):
        super().__init__()
        clip.eval()
        with torch.no_grad():
            text = clip.encode_text(tokens, normalize=True)
            bias = getattr(clip, "logit_bias", None)
            self.register_buffer("scale", clip.logit_scale.exp().detach().clone())
            self.register_buffer("bias", torch.zeros(()) if bias is None else bias.detach().clone())
        self.register_buffer("text", text.T.clone())
        # Only the image encoder is kept: the text side is constant from here on.
        self.visual = clip.visual
        size = clip.visual.image_size
        self.size = list(size) if isinstance(size, (tuple, list)) else [size, size]
        self.mean, self.std = list(clip.visual.image_mean), list(clip.visual.image_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = resize(x, self.size, InterpolationMode.BICUBIC, antialias=False)
        image = F.normalize(self.visual(normalize(x, self.mean, self.std)), dim=-1)
        return self.scale * image @ self.text + self.bias


def load(name: str, prompt: str = PROMPT, names=NAMES) -> ZeroShot:
    import open_clip

    model, weights = ALIASES.get(name, (name, None))
    clip = open_clip.create_model(model, pretrained=weights, require_pretrained=True)
    tokens = open_clip.get_tokenizer(model)([prompt.format(n) for n in names])
    return ZeroShot(clip, tokens)
