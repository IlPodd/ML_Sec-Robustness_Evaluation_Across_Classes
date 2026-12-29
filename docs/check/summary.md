## Robustness of timm/resnet18.a3\_in1k

200 images. Without changes, 60% are classified correctly.

- **Weak even without changes: church.** 3 of 20 correct, against 65% for the other classes.
- **Most harmful everyday change: noise.** It breaks 51% of the images that were correct before.
- **Classes hit clearly harder than the others.** Blur: garbage truck (1 of 10 survive).
- **Half of the images fall to an attack of ε = 0.16/255.** Changing each pixel by at most 0.06% of its range is enough to fool the model on half of the images that were correct before. This is normal for a model that was not trained against attacks.
- **No class is clearly easier to attack than the others.** The differences at ε = 0.16/255 could be chance with this many images. A larger --per-class would tell.
- **Most common mistake: church taken for monastery.** 8 of 20 images, without any change.
