# Robustness evaluation across classes

In 2024 this repository held an exam project in machine learning security. It attacked five image classifiers with 500 pictures from CIFAR-10 and counted the results class by class. Cats came out by far the weakest. The numbers had been copied by hand, though, and [some were wrong](archive/).

The project has since been redone. It now asks the same question of 20 published models, and includes a command that finds the weak classes of any image classifier.

## Cats are still the weakest

![Accuracy per class as the attack gets stronger](docs/frontiers/strongest_and_weakest.png)

Of the 20 models, 17 hold up at the attack strength used in benchmarks (L∞, ε = 8/255). On average they keep 70% of the automobiles and 24% of the cats, and cat is the weakest class in 16 of them. The grey lines are the other eight classes.

They also fail on the same pictures. A quarter of the images are broken in all of the ten best models. If each model failed on different cats, dogs and so on, it would be 0.3%.

The attacks were computed by the authors of [Adversarial Frontiers](https://github.com/pralab/adversarial-frontiers) (Scionis et al., 2026) on 1,000 images. The analysis per class is this project's: [full report](docs/frontiers/report.md).

## Making CLIP robust moves the weak spot

CLIP is the image encoder behind many multimodal language models. It can be fine-tuned to resist attacks, but each of the two versions tested comes out with a favourite answer, even when nobody attacks it:

| Model | Accuracy | Cats recognised | Most frequent answer |
|---|---|---|---|
| CLIP ViT-B/32 | 93% | 81% | horse, 11% |
| after TeCoA | 68% | 94% | cat, 28% |
| after FARE | 73% | 37% | dog, 29% |

A balanced model would give each of the ten answers 10% of the time. Under attacks up to ε = 4/255, the favourite is also the class that holds out best. [Details and limits](docs/clip/README.md).

## Check a model

```bash
pip install git+https://github.com/IlPodd/ML_Sec-Robustness_Evaluation_Across_Classes.git
```

```bash
classrobust check timm/resnet18.a3_in1k path/to/images
```

The first argument is a classifier from Hugging Face, the second a folder with one subfolder per class. The result is an HTML page. For this ResNet-18 on 200 photos, it [says](docs/check/summary.md) that 8 of 20 churches are taken for monasteries, and that blur makes the model miss 9 of the 10 garbage trucks it had recognised.

![Accuracy per class of a ResNet-18, unchanged, after everyday changes and under attack](docs/check/table.png)

It also runs [on Colab](https://colab.research.google.com/github/IlPodd/ML_Sec-Robustness_Evaluation_Across_Classes/blob/main/notebooks/check_colab.ipynb) and [in GitHub Actions](docs/usage.md#in-github-actions). A class is called weak only when chance is an unlikely explanation.

## Still open

The part that attacks CIFAR-10 models directly has not been run in full. On 500 images, Wang2023Better_WRN-28-10 keeps 67% at ε = 8/255 (95% interval 63 to 71%), and RobustBench reports 67.31% on 10,000. A full run with the standard attacks is the next step.

[Usage and method](docs/usage.md) covers the options, the attacks and the known limits. The code is under the [MIT license](LICENSE).
