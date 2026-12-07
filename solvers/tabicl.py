"""TabICL-v2 solver for UCR/UEA classification and forecasting.

TabICL is a tabular foundation model that predicts by in-context learning
(ICL) in a single forward pass. See :mod:`benchmark_utils.tabular_fm` for how
time series are cast to tables.

References:
    https://github.com/soda-inria/tabicl
    https://huggingface.co/tabicl
"""

from tabicl import TabICLClassifier, TabICLRegressor

from benchmark_utils.tabular_fm import TabularFMSolver


class Solver(TabularFMSolver):
    """TabICL-v2 in-context learning solver."""

    name = "TabICL-v2"

    parameters = {
        # Checkpoint release, for both the classifier and the regressor.
        "version": ["v2-20260212"],
    }

    @staticmethod
    def predict_quantiles(model, X, levels):
        return model.predict(X, output_type="quantiles", alphas=levels)

    def make_classifier(self, device):
        return TabICLClassifier(
            checkpoint_version=f"tabicl-classifier-{self.version}.ckpt",
            n_estimators=self.n_estimators,
            device=device,
            verbose=False,
        )

    def make_regressor(self):
        return TabICLRegressor(
            checkpoint_version=f"tabicl-regressor-{self.version}.ckpt",
            n_estimators=self.n_estimators,
        )
