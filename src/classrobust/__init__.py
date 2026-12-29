"""Per-class robustness evaluation of image classifiers."""

CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


class UsageError(ValueError):
    """A mistake in how the tool was called; shown without a traceback."""
