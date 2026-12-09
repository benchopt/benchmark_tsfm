"""Chronos-2 solver for the TSFM benchmark (local inference).

Directly supports:
  - forecasting : zero-shot via ``predict_quantiles``

Additionally provides:
  - ``time_embed_batch``: encoder embeddings of the context patches, which the
    base solver mean-pools for classification.

Model loading is done in ``set_objective`` (untimed). The inference is shared
with the Chronos-3 solver: see :class:`benchmark_utils.chronos.ChronosSolver`.

References
----------
    https://github.com/amazon-science/chronos-forecasting
"""

from chronos import Chronos2Pipeline

from benchmark_utils.chronos import ChronosSolver


class Solver(ChronosSolver):
    """Chronos-2 zero-shot solver.

    Parameters
    ----------
    version : str
        Checkpoint: "2" (the leaderboard Chronos-2) or "2-small".
    cross_learning : bool
        Share information across the series of a batch.
    """

    name = "Chronos2"

    parameters = {
        "version": ["2"],
    }

    @property
    def model_id(self):
        version = str(self.version)
        return "amazon/chronos-2" if version == "2" else f"autogluon/chronos-{version}"

    def load_model(self, device, dtype):
        return Chronos2Pipeline.from_pretrained(
            self.model_id, device_map=device, dtype=dtype
        )
