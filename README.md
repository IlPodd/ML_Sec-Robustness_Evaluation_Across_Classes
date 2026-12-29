# Robustness evaluation across classes

Average accuracy hides the classes that an image classifier fails on. This project finds them, with and without attacks, in two ways: a command to [check your own model](#check-your-own-model), and a study of whether adversarially robust classifiers protect all of their classes equally. The study attacks [RobustBench](https://robustbench.github.io) CIFAR-10 models with [AutoAttack](https://github.com/fra31/auto-attack) (L∞) and reports accuracy per class, with confidence intervals.

It began as a [2024 study](archive/) of five models on 500 images, where `cat` came out far weaker than the average suggests. This version replaces that study's hand-copied numbers with a reproducible pipeline, and asks the same question of 20 published models.

## Check your own model

Give it an image classifier from Hugging Face and a folder of images, one subfolder per class. It writes an HTML page saying which classes fail, what they are mistaken for, and how the model copes with noise, blur, low contrast, JPEG compression and adversarial attacks.

```bash
pip install git+https://github.com/IlPodd/ML_Sec-Robustness_Evaluation_Across_Classes.git
```

```bash
classrobust check timm/resnet18.a3_in1k path/to/images
```

This is the start of [the page](docs/check/report.html) for that model on 200 images of [Imagenette](https://github.com/fastai/imagenette), ten ImageNet classes. It took about ten minutes on four CPU cores. The model takes 8 of 20 churches for monasteries, and blur hides garbage trucks from it.

![Report of classrobust check](docs/check/report.png)

- **Model**: any single-label image classification model on Hugging Face, or a local folder in that format. CLIP names (see [below](#clip-models)) also work, and take the classes from your folder names.
- **Folders** must be named after the model's classes. ImageNet codes such as `n03028079` also work. For any other names, pass `--labels labels.json` with, for example, `{"my_folder": "model class"}`. The error message suggests similar names.
- **Cost**: the attack takes 180 gradients per image, so a few hundred images need a GPU, or patience with a small model. `--attacks none` skips it and takes seconds to minutes on a CPU. On Colab, use [`notebooks/check_colab.ipynb`](notebooks/check_colab.ipynb).
- **Weak classes are named only when chance is an unlikely explanation**, given the number of images. The default is 20 per class; `--per-class 50` finds smaller gaps.
- **The page contains up to three of your images** as examples of attacks. `--no-examples` leaves them out. Nothing is uploaded.

### In GitHub Actions

The same check can guard a model in your own repository. It fails when any class drops below the accuracy you ask for, and attaches the report to the run.

```yaml
- uses: actions/checkout@v6
- uses: IlPodd/ML_Sec-Robustness_Evaluation_Across_Classes@main
  with:
    model: my_model            # a folder in your repository, or a Hugging Face name
    images: validation_images  # one subfolder per class
    require: unchanged=60 blur=30
```

`require` accepts `unchanged`, `noise`, `blur`, `contrast`, `jpeg` and, with `attacks: minimum`, `attack@1` for an attack at 1/255. On the command line it is `--require`. With few images per class an accuracy moves by chance, so leave some room. Other inputs are listed in [`action.yml`](action.yml).

## Results on CIFAR-10 models

From a per-class analysis of the attack results released with [Adversarial Frontiers](https://github.com/pralab/adversarial-frontiers) (Scionis et al., 2026), covering 20 models and 1,000 test images. [Full report](docs/frontiers/report.md).

- **At the usual ε of 8/255 (L∞), `cat` is the weakest class in 16 of 17 models.** On average they keep 24% of the cats and 70% of the automobiles. The other three models resist almost nothing at this ε.
- **At other ε it is less clear-cut.** With small perturbations `dog` is about as weak as `cat`, and beyond about 10/255 so is `deer`.
- **Models fail on the same images.** A quarter of the images are broken in all of the ten best models; if they failed independently within each class, it would be 0.3%. The weakness seems to lie largely in the images, not only in the model.

![Images broken by number of models](docs/frontiers/shared_failures.png)

To reproduce this without a GPU, in about ten seconds:

```bash
pip install .
```

```bash
classrobust frontiers
```

**The CIFAR-10 attack pipeline below has not been run in full on real models yet**, so none of these results come from it.

## Attack CIFAR-10 models yourself

A GPU is needed in practice. On Colab, open [`notebooks/colab.ipynb`](https://colab.research.google.com/github/IlPodd/ML_Sec-Robustness_Evaluation_Across_Classes/blob/main/notebooks/colab.ipynb), which saves to your Drive. Elsewhere:

```bash
pip install .
```

```bash
classrobust run --models Wang2023Better_WRN-28-10
```

```bash
classrobust report
```

`run` downloads CIFAR-10 and the model weights, and stores results in `results/`. It saves after every chunk of images; repeat the same command to resume after an interruption. `report` writes `report.md`, `summary.csv` and three figures to `report/`.

## CLIP models

CLIP matches images with sentences, so one sentence per class turns it into a classifier. Its image encoders are the "eyes" of many multimodal language models. The question is whether they have the same weak classes. **This comparison has not been run yet**; [`notebooks/clip_colab.ipynb`](notebooks/clip_colab.ipynb) runs it on Colab.

| Name | Model |
|---|---|
| `clip-b32` | CLIP ViT-B/32 (LAION-2B), not trained to resist attacks |
| `clip-b32-tecoa4`, `clip-b32-fare4` | The same model after adversarial fine-tuning at 4/255, with [TeCoA](https://arxiv.org/abs/2212.07016) or [FARE](https://arxiv.org/abs/2402.12336) |
| `clip-l14`, `clip-l14-fare2` | CLIP ViT-L/14 (OpenAI), and after FARE at 2/255; about 15 times slower |
| `hf-hub:ORG/NAME` | Any other open_clip model on Hugging Face |

```bash
classrobust run --models clip-b32 clip-b32-fare4 --attacks minimum --eps 0.25 0.5 1 2 4 8 --per-class 100
```

```bash
classrobust report --attacks minimum --eps 2
```

- The attack changes the original 32×32 image and the model enlarges it, so ε means the same as for the CIFAR-10 models above. Results where the enlarged image is attacked are not comparable.
- Per-class results of CLIP also depend on the sentence. The default, "This is a photo of a {}", is the one used in the Robust CLIP code. Use `--prompt` to check that a conclusion does not hang on it.

## Options that matter

**Attacks** (`--attacks`):

| Preset | Attacks | Use |
|---|---|---|
| `standard` (default) | APGD-CE, APGD-T, FAB-T, Square | The RobustBench protocol |
| `fast` | APGD-CE, APGD-T | Sweeps over ε; skips the two slowest attacks |
| `minimum` | FMN with restarts | Finds the smallest ε for each image, so one run covers every ε. The default of `check` |
| `original` | APGD-CE, APGD-DLR | Comparison with the 2024 study; weaker, no targeted attack |

`minimum` is [FMN](https://arxiv.org/abs/2102.12827) (Pintor et al., 2021), repeated towards the five likeliest wrong classes, with 180 gradients per image in total. Compared with `fast`, which uses up to 1,000 per ε, it left as many images standing: 59 of 300 for both at 8/255 on a small adversarially trained CIFAR-10 network, and on an ImageNet ResNet-18 37 of 120 for both at 0.25/255, and 6 against 5 at 0.5/255. On large robust models it is untested, so use `standard` for numbers to compare with RobustBench.

**Images**: the whole test set by default (1,000 per class). `--per-class N` takes the first N of each class. `--first-n 500` gives the sample of the 2024 study. As a guide, the 95% interval for a class at 50% accuracy is about ±13 points with 50 images, ±7 with 200 and ±3 with 1,000.

**Perturbation sizes**: `--eps 1 2 3 4 5 6 7 8`, in units of 1/255. The default is 8.

**Cost**: in 2024, on an A100 with batches of 16, 500 images at ε = 8/255 took 20 minutes of FAB alone on a WideResNet-28-10, and 2 to 3.5 hours on the larger models. Time a small run (`--per-class 10`) before a full one, and raise `--batch-size` as far as memory allows.

## How it works

- **One attack run, per-image results.** Each row records the image, its class, the smallest ε that broke it, which attack did, and the class it was mistaken for. Overall and per-class figures all come from these rows.
- **Broken images are not attacked again** at larger ε, since the same adversarial example is still allowed there. This saves time and means accuracy can never rise with ε. In a sweep, accuracy at the largest ε can therefore come out slightly lower than with that ε alone.
- **Every adversarial example is checked** to be within ε and to have valid pixel values.
- **Clean errors and attack damage are kept apart.** In `summary.csv`, `accuracy` is over all images and `survival` only over those classified correctly without an attack.
- **Settings are recorded** in `run.json` with library versions. Resuming with different settings is refused.

## Checking against RobustBench

A full `standard` run at ε = 8/255 should land close to the published values (from RobustBench at the pinned commit):

| Model | Clean | AutoAttack |
|---|---|---|
| Peng2023Robust | 93.27% | 71.07% |
| Wang2023Better_WRN-70-16 | 93.25% | 70.69% |
| Bai2023Improving_edm | 95.23% | 68.06% |
| Cui2023Decoupled_WRN-28-10 | 92.16% | 67.73% |
| Wang2023Better_WRN-28-10 | 92.44% | 67.31% |

Any CIFAR-10 L∞ model in RobustBench can be passed to `--models`.

## Known limits

- Bai2023Improving_edm cannot be loaded without a GPU.
- Intervals cover the choice of test images, not the randomness of the attacks or of training.
- RobustBench loads its checkpoints with `torch.load`. Since PyTorch 2.6 this rejects files containing anything but plain weights. If a model fails with a `weights_only` error and you trust the file, set `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`; this lets the file run code on your machine.

## Credits

The minimum perturbations behind the results above were computed by Scionis, Melis, Pintor, Brau, Demontis, Fumera, Roli and Biggio, *Adversarial Frontiers: Minimum-Norm Attack Ensembles for Robustness Evaluation*, [arXiv:2607.19855](https://arxiv.org/abs/2607.19855), 2026, and released under the MIT license. `classrobust frontiers` downloads them from a fixed commit and checks their hash.

## License

[MIT](LICENSE). The demo page uses the Hanken Grotesk typeface, under the [SIL Open Font License](docs/site/hanken-grotesk-LICENSE.txt).

## Development

```bash
pip install -e '.[dev]'
```

```bash
pytest
```

The tests take about two minutes on a CPU and download nothing. They run the real AutoAttack on a linear model, for which the exact breaking ε of each image is known, compare the CLIP adapter with open_clip, and compare `check` with the Transformers pipeline.
