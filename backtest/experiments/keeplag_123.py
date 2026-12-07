"""#123 item 1 confirmation on the lean frame (2026-12-02): keep rows whose only NaN is a lag column.

Independent of the capture walk-forward that found the effect (docs/analysis/2026-12-02-131-123-hygiene-sims.md):
different frame (lean, data/), last winter's folds. Run with ``--folds Jan26 Mar26 --seeds 1 2``.
"""

from backtest.arms import Arm
from backtest.experiments.hygiene_131_123 import relaxed_dropna

ARMS = [
    Arm("base"),
    Arm("keeplag", patch=lambda fold, weather: relaxed_dropna("lag")),
]
