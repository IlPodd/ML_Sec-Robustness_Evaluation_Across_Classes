"""Per-class adversarial robustness evaluation of RobustBench CIFAR-10 models."""

CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


class UsageError(ValueError):
    """A mistake in how the tool was called; shown without a traceback."""
