# Original 2024 study

The notebook, spreadsheet and slides as first published, except for a personal detail removed from the slides. They are kept for reference; use the `classrobust` package for new results.

The main finding stands: `cat` is by far the weakest class, and `automobile` and `truck` are among the strongest. Do not reuse individual numbers, because results were copied by hand:

- In the notebook, Wang2023Better_WRN-28-10 at ε = 3/255 has an overall accuracy of 91.2%. The spreadsheet says 86.1%, which is also what its per-class values add up to.
- Some per-class accuracies cannot occur with that number of images, such as 86.2% on 47 horses (Bai2023, ε = 4/255).
- The accuracy of Bai2023 rises with ε for two classes in the notebook.
- The spreadsheet names class 8 as the most resilient with a 10% drop. The class with that drop is 9 (`truck`).
- There are only 40 to 57 images per class, so most differences between classes, and between models, are within the statistical error.
- FAB was run at ε = 8/255 only, and the targeted and Square attacks of the standard AutoAttack suite were not run.
- The slides conclude that model size does not affect robustness. RobustBench reports 70.69% for Wang2023Better with a WRN-70-16 and 67.31% with a WRN-28-10, trained with the same method.
