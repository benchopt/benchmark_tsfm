"""TiRex-2 solver for the TSFM benchmark (local inference).

Directly supports:
  - forecasting : zero-shot via ``ForecastModel.forecast``

As fev-bench's TiRex-2 entry, the targets of a window are forecast jointly,
with ``hist_covars`` as past covariates and ``future_covars`` as future
covariates. Horizons beyond the model's ``future_len`` are rolled out on
the median forecast.

References
----------
    https://github.com/NX-AI/tirex-2
"""

from collections.abc import Sequence

import torch
from tirex2 import TimeseriesType, load_model

from benchmark_utils.base_solver import BaseTSFMSolver
from benchmark_utils.covariates import Covariates


class Solver(BaseTSFMSolver):
    """NX-AI TiRex-2 zero-shot solver.

    Parameters
    ----------
    version : str
        "2", or the leaderboard checkpoints trained without their benchmark's
        data: "2-fevbench" and "2-gifteval-zs" (8192-step context, 928-step
        horizon), the ``NX-AI/TiRex-<version>`` checkpoint.
    """

    name = "TiRex2"

    requirements = ["pip::tirex-2"]

    sampling_strategy = "run_once"

    parameters = {
        "version": ["2"],
    }

    @property
    def supported_tasks(self):
        return {"forecasting"}

    @property
    def model_id(self) -> str:
        return f"NX-AI/TiRex-{self.version}"

    def load_model(self, device, dtype):
        # TiRex-2 compiles some layers: run them eagerly where compiling fails.
        torch._dynamo.config.suppress_errors = True
        return load_model(self.model_id, device=torch.device(device).type)

    @property
    def quantile_levels(self) -> tuple[float, ...]:
        return tuple(self.model.model.quantiles.tolist())

    def forecast_batch(
        self,
        inputs: list[torch.Tensor],
        covariates: Sequence[Covariates],
        prediction_length: int,
    ) -> list[torch.Tensor]:
        series = []
        for inp, cov in zip(inputs, covariates):
            series.append(
                TimeseriesType(
                    target=inp.float().T,
                    past_covariates=None
                    if cov.hist_covars is None
                    else torch.as_tensor(cov.hist_covars[0], dtype=torch.float32).T,
                    future_covariates=None
                    if cov.future_covars is None
                    else torch.as_tensor(cov.future_covars[0], dtype=torch.float32).T,
                )
            )
        median = self.quantile_levels.index(0.5)
        steps = []
        done = 0
        while done < prediction_length:
            step = min(self.model.future_len, prediction_length - done)
            # Each forecast is (V, Q, step)
            out = self.model.forecast(series, prediction_length=step)
            steps.append(out)
            done += step
            if done < prediction_length:
                series = [
                    TimeseriesType(
                        target=torch.cat([ts.target, f[:, median].cpu()], dim=-1),
                        # Past-only covariates are unknown over the forecast.
                        past_covariates=None
                        if ts.past_covariates is None
                        else torch.nn.functional.pad(
                            ts.past_covariates, (0, step), value=torch.nan
                        ),
                        future_covariates=ts.future_covariates,
                    )
                    for ts, f in zip(series, out)
                ]
        return [
            torch.cat([s[i].cpu() for s in steps], dim=-1).permute(2, 0, 1)
            for i in range(len(inputs))
        ]
