# Usage

The [README](../README.md) shows the shortest way to check a model. This page has the rest.

- [Check your own model](#check-your-own-model)
- [In GitHub Actions](#in-github-actions)
- [Attack CIFAR-10 models](#attack-cifar-10-models)
- [CLIP models](#clip-models)
- [Reproduce the analysis of 20 models](#reproduce-the-analysis-of-20-models)
- [Method](#method)
- [Known limits](#known-limits)
- [Development](#development)

## Check your own model

```bash
classrobust check timm/resnet18.a3_in1k path/to/images
```

The first argument is any single-label image classification model on Hugging Face, or a local folder in the same format. [CLIP names](#clip-models) also work, and take their classes from your folder names.

The second is a folder with one subfolder per class. Subfolders are named after the model's classes, or with ImageNet codes such as `n03028079`. For other names, write a file such as `{"my_folder": "model class"}` and pass it with `--labels labels.json`. When a name does not match, the error message suggests similar ones.

| Option | Effect |
|---|---|
| `--per-class 50` | Images used per class. The default is 20; more images reveal smaller gaps |
| `--attacks none` | Skips the attack, which is the slow part |
| `--eps 1 2 4` | Attack strengths shown in the table, in units of 1/255 |
| `--require unchanged=60 blur=30` | Exits with an error if any class is below these percentages |
| `--no-examples` | Leaves your images out of the report, which otherwise shows up to three |

The attack takes 180 gradients per image. The ResNet-18 above, on 200 images, took about ten minutes on four CPU cores. Larger models need a GPU, which [Colab](https://colab.research.google.com/github/IlPodd/ML_Sec-Robustness_Evaluation_Across_Classes/blob/main/notebooks/check_colab.ipynb) has. Nothing is uploaded.

## In GitHub Actions

The same check can run in the repository of a model. It fails when a class drops below the accuracy asked for, and attaches the report to the run.

```yaml
- uses: actions/checkout@v6
- uses: IlPodd/ML_Sec-Robustness_Evaluation_Across_Classes@main
  with:
    model: my_model            # a folder in the repository, or a Hugging Face name
    images: validation_images  # one subfolder per class
    require: unchanged=60 blur=30
```

`require` accepts `unchanged`, `noise`, `blur`, `contrast`, `jpeg` and, with `attacks: minimum`, `attack@1` for an attack at 1/255. With few images per class an accuracy moves by chance, so leave some room. The other inputs are listed in [`action.yml`](../action.yml).

## Attack CIFAR-10 models

`run` attacks models from [RobustBench](https://robustbench.github.io), and `report` turns the results into tables and figures per class. A GPU is needed in practice; the [Colab notebook](https://colab.research.google.com/github/IlPodd/ML_Sec-Robustness_Evaluation_Across_Classes/blob/main/notebooks/colab.ipynb) saves to your Drive.

```bash
classrobust run --models Wang2023Better_WRN-28-10
```

```bash
classrobust report
```

`run` downloads CIFAR-10 and the model weights. It saves after every chunk of images, so repeating the same command resumes an interrupted run.

### Options

**Attacks** (`--attacks`):

| Preset | Attacks | Use |
|---|---|---|
| `standard` (default) | APGD-CE, APGD-T, FAB-T, Square | The RobustBench protocol |
| `fast` | APGD-CE, APGD-T | Sweeps over ε; skips the two slowest attacks |
| `minimum` | FMN with restarts | Finds the smallest ε for each image, so one run covers every ε. The default of `check` |
| `original` | APGD-CE, APGD-DLR | Comparison with the 2024 study; weaker, no targeted attack |

`minimum` is [FMN](https://arxiv.org/abs/2102.12827) (Pintor et al., 2021), repeated towards the five likeliest wrong classes, with 180 gradients per image in total. Compared with `fast`, which uses up to 1,000 per ε, it left as many images standing: 59 of 300 for both at 8/255 on a small adversarially trained CIFAR-10 network, and on an ImageNet ResNet-18 37 of 120 for both at 0.25/255, and 6 against 5 at 0.5/255. On a large robust model, Wang2023Better_WRN-28-10, it left 67.2% of 500 images at 8/255, close to the 67.31% that RobustBench reports on 10,000, but the two attacks were not compared on the same images. Use `standard` for numbers to compare with RobustBench.

**Images**: the whole test set by default (1,000 per class). `--per-class N` takes the first N of each class. `--first-n 500` gives the sample of the 2024 study. As a guide, the 95% interval for a class at 50% accuracy is about ±13 points with 50 images, ±7 with 200 and ±3 with 1,000.

**Perturbation sizes**: `--eps 1 2 3 4 5 6 7 8`, in units of 1/255. The default is 8.

**Cost**: in 2024, on an A100 with batches of 16, 500 images at ε = 8/255 took 20 minutes of FAB alone on a WideResNet-28-10, and 2 to 3.5 hours on the larger models. Without a GPU, `minimum` took 1.5 to 2 hours for 500 images on GitHub's four-core machines. Time a small run (`--per-class 10`) before a full one, and raise `--batch-size` as far as memory allows.

### Checking against RobustBench

No full run has been made yet. A `standard` run at ε = 8/255 on the whole test set should land close to the values published by RobustBench:

| Model | Clean | AutoAttack |
|---|---|---|
| Peng2023Robust | 93.27% | 71.07% |
| Wang2023Better_WRN-70-16 | 93.25% | 70.69% |
| Bai2023Improving_edm | 95.23% | 68.06% |
| Cui2023Decoupled_WRN-28-10 | 92.16% | 67.73% |
| Wang2023Better_WRN-28-10 | 92.44% | 67.31% |

Any CIFAR-10 L∞ model in RobustBench can be passed to `--models`.

## CLIP models

CLIP matches images with sentences, so one sentence per class turns it into a classifier. Many multimodal language models see through its image encoder. [What came out](clip/README.md) of comparing three versions of it. [`notebooks/clip_colab.ipynb`](../notebooks/clip_colab.ipynb) runs the same comparison on Colab, with other models or more images.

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
- Per-class results of CLIP also depend on the sentence. The default, "This is a photo of a {}", is the one used in the Robust CLIP code. Use `--prompt` to try another.

## Reproduce the analysis of 20 models

```bash
classrobust frontiers
```

This downloads the attack results published with Adversarial Frontiers, checks their hash, and rewrites [`docs/frontiers`](frontiers/report.md). It takes about ten seconds and no GPU.

## Method

- **One attack run, per-image results.** Each row records the image, its class, the smallest ε that broke it, which attack did, and the class it was mistaken for. Overall and per-class figures all come from these rows.
- **Broken images are not attacked again** at larger ε, since the same adversarial example is still allowed there. This saves time and means accuracy can never rise with ε. In a sweep, accuracy at the largest ε can therefore come out slightly lower than with that ε alone.
- **Every adversarial example is checked** to be within ε and to have valid pixel values.
- **Clean errors and attack damage are kept apart.** In `summary.csv`, `accuracy` is over all images and `survival` only over those classified correctly without an attack.
- **Settings are recorded** in `run.json` with library versions. Resuming with different settings is refused.

## Known limits

- Bai2023Improving_edm cannot be loaded without a GPU.
- Intervals cover the choice of test images, not the randomness of the attacks or of training.
- RobustBench loads its checkpoints with `torch.load`. Since PyTorch 2.6 this rejects files containing anything but plain weights. If a model fails with a `weights_only` error and you trust the file, set `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`; this lets the file run code on your machine.

## Development

```bash
pip install -e '.[dev]'
```

```bash
pytest
```

The tests take about a minute on a CPU and download nothing. The attacks are run on a linear model whose exact breaking ε is known for every image. The CLIP adapter is compared with open_clip, and `check` with the Transformers pipeline.
