# Does CLIP have the same weak classes?

[CLIP](https://arxiv.org/abs/2103.00020) matches images with sentences, so one sentence per class turns it into a classifier. Many multimodal language models see through its image encoder. This compares CLIP ViT-B/32 with two versions of it that were fine-tuned to resist attacks at 4/255, [TeCoA](https://arxiv.org/abs/2212.07016) and [FARE](https://arxiv.org/abs/2402.12336), all on CIFAR-10.

## Without an attack

The 10,000 test images, with the sentence "This is a photo of a {}":

| Model | All classes | Cats | Dogs | Deer | Most frequent answer |
|---|---|---|---|---|---|
| CLIP | 93% | 81% | 93% | 93% | horse, 11% |
| CLIP after TeCoA | 68% | 94% | 64% | 39% | cat, 28% |
| CLIP after FARE | 73% | 37% | 99% | 57% | dog, 29% |

Every class has as many images as the others, so a balanced model would give each answer 10% of the time. The original is close to that. Each fine-tuned version has a favourite: TeCoA says "cat" too often, so it finds nearly all the cats and misses many images of other classes. FARE says "dog", and its cats are lost to it.

The favourite does not come from the wording. With four different sentences around the class name, TeCoA always prefers "cat" (28 to 30%) and FARE "dog" (27 to 35%). With the bare class name and no sentence, TeCoA still prefers "cat", but FARE prefers "bird". All the numbers are in [`prompts.csv`](prompts.csv).

## Under attack

500 images, 50 per class, attacked with the `minimum` preset. The [generated report](report.md) has every class and strength.

| Model | ε = 0.5/255 | 2/255 | 8/255 | Cats at 2/255 | Dogs at 2/255 |
|---|---|---|---|---|---|
| CLIP | 39% | 0% | 0% | 0% | 0% |
| CLIP after TeCoA | 65% | 51% | 6% | 84% | 52% |
| CLIP after FARE | 69% | 53% | 3% | 12% | 98% |
| Wang2023Better_WRN-28-10, for comparison | 92% | 89% | 67% | 78% | 78% |

Up to 4/255, the strongest class of each fine-tuned model is the one it answers most often anyway. At 8/255 almost nothing is left of either.

## Limits

- With 50 images per class, an accuracy under attack is uncertain by up to 14 points either way. The gaps between cats and dogs above are far larger, but the order of the classes in between is not settled.
- Only one sentence was used under attack.
- This is one size of CLIP and one training run of each method. It does not show that TeCoA prefers cats in general.
- `minimum` can miss some successful attacks, so the accuracies under attack may be slightly too high.

## Reproduce

The [CLIP comparison](../../.github/workflows/clip.yml) and [CLIP prompts](../../.github/workflows/clip-prompts.yml) workflows run it on GitHub's machines, in about two hours without a GPU. The attack results are in [`results`](results/), one row per image:

```bash
classrobust report --results docs/clip/results --attacks minimum --eps 2 --out docs/clip
```
