# Robustness per class at ε = 2/255

Attack preset: `minimum`.

| Model | Images | Clean | Robust (95% interval) | Weakest class | Strongest class | Weakest, all ε |
|---|---|---|---|---|---|---|
| Wang2023Better_WRN-28-10 | 500 | 93.2% | 89.0% (86–91) | cat 78.0% | automobile 98.0% | cat |
| clip-b32 | 500 | 92.0% | 0.0% (0–1) | – | – | cat |
| clip-b32-fare4 | 500 | 74.0% | 53.0% (49–57) | cat 12.0% | dog 98.0% | cat |
| clip-b32-tecoa4 | 500 | 68.6% | 51.4% (47–56) | deer 16.0% | cat 84.0% | deer |

*Weakest, all ε* is the class with the smallest area under its accuracy curve. A dash means that under 10% of the images are left, too few to compare classes.

## Accuracy per class (95% interval)

| Class | Wang2023Better_WRN-28-10 | clip-b32 | clip-b32-fare4 | clip-b32-tecoa4 |
|---|---|---|---|---|
| overall | 89.0% (86–91) | 0.0% (0–1) | 53.0% (49–57) | 51.4% (47–56) |
| airplane | 90.0% (79–96) | 0.0% (0–7) | 68.0% (54–79) | 72.0% (58–83) |
| automobile | 98.0% (90–100) | 0.0% (0–7) | 82.0% (69–90) | 72.0% (58–83) |
| bird | 86.0% (74–93) | 0.0% (0–7) | 56.0% (42–69) | 24.0% (14–37) |
| cat | 78.0% (65–87) | 0.0% (0–7) | 12.0% (6–24) | 84.0% (71–92) |
| deer | 84.0% (71–92) | 0.0% (0–7) | 18.0% (10–31) | 16.0% (8–29) |
| dog | 78.0% (65–87) | 0.0% (0–7) | 98.0% (90–100) | 52.0% (39–65) |
| frog | 94.0% (84–98) | 0.0% (0–7) | 30.0% (19–44) | 32.0% (21–46) |
| horse | 96.0% (87–99) | 0.0% (0–7) | 40.0% (28–54) | 68.0% (54–79) |
| ship | 94.0% (84–98) | 0.0% (0–7) | 48.0% (35–61) | 30.0% (19–44) |
| truck | 92.0% (81–97) | 0.0% (0–7) | 78.0% (65–87) | 64.0% (50–76) |

## What misclassified images are taken for

The most frequent wrong class, and its share of the misclassified images of that class. It is the class reached by the first successful attack, or without any attack.

| Class | Wang2023Better_WRN-28-10 | clip-b32 | clip-b32-fare4 | clip-b32-tecoa4 |
|---|---|---|---|---|
| airplane | ship 60% of 5 | bird 38% of 50 | bird 44% of 16 | cat 29% of 14 |
| automobile | truck 100% of 1 | truck 100% of 50 | truck 67% of 9 | cat 50% of 14 |
| bird | airplane 29% of 7 | frog 30% of 50 | dog 82% of 22 | cat 74% of 38 |
| cat | deer 36% of 11 | dog 58% of 50 | dog 98% of 44 | dog 75% of 8 |
| deer | frog 50% of 8 | horse 50% of 50 | dog 76% of 41 | cat 52% of 42 |
| dog | cat 73% of 11 | cat 36% of 50 | cat 100% of 1 | cat 100% of 24 |
| frog | deer 100% of 3 | bird 28% of 50 | dog 71% of 35 | cat 91% of 34 |
| horse | cat 100% of 2 | deer 40% of 50 | dog 93% of 30 | cat 62% of 16 |
| ship | airplane 100% of 3 | airplane 36% of 50 | airplane 46% of 26 | airplane 46% of 35 |
| truck | ship 75% of 4 | automobile 54% of 50 | automobile 55% of 11 | cat 39% of 18 |

![Overall accuracy](overall.png)

![Accuracy per class](class_intervals.png)

![Accuracy per class against epsilon](class_curves.png)
