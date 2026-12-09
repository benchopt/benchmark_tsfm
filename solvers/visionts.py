"""VisionTS and VisionTS++ zero-shot forecasting.

Both render the history as an image, one column per period, and let a visual
masked autoencoder (MAE) reconstruct its masked right part, which is read
back as the forecast. Weights are loaded in set_objective (untimed); no
training is performed and covariates are not used.

``version`` selects the model:

- ``"1"``: VisionTS, the ImageNet MAE as released by Meta, never trained on
  time series. Channels are forecast independently, and the forecast is a
  point forecast, returned as the single quantile 0.5.
- ``"++"``: VisionTS++, the MAE further pretrained on time series. It
  returns the nine quantiles 0.1 to 0.9, as the model gives them: they are
  not sorted. Channels are forecast independently unless
  ``multivariate=True``, which draws the channels of a series as stacked
  sub-images forecast jointly, in chunks of at most ``max_variates`` so each
  channel keeps a row of 16-pixel patches. Upstream gives no rule for wide
  series, and on a synthetic check the error grew with the channels per
  image, hence the default.

The period is the dataset's ``seasonality``, or 1 when it exceeds
``context_length``. As upstream, the history is cut to ``context_length``
rounded to a whole number of periods, missing values are filled with the
last observed one, and the settings of each model are those of its demo.
Histories of equal length are batched together.

References:
    https://github.com/Keytoyze/VisionTS
    https://github.com/HALF111/VisionTSpp
"""

import numpy as np
import torch
import visionts.model
from huggingface_hub import hf_hub_download
from visionts import VisionTS, VisionTSpp

from benchmark_utils.base_solver import BaseTSFMSolver
from benchmark_utils.forecasting_constants import CANONICAL_QUANTILE_LEVELS

MAE_URL = "https://dl.fbaipublicfiles.com/mae/visualize/mae_visualize_vit_{}.pth"
VISIONTSPP_REPO = "Lefei/VisionTSpp"

# VisionTSpp.update_config calls np.ceil, but visionts 1.0.1 never imports numpy.
if not hasattr(visionts.model, "np"):
    visionts.model.np = np


def fill_missing(x):
    """A (T, C) array with each gap filled by the last observed value.

    Leading gaps take the first observed value, all-missing channels are 0.
    """
    x = np.array(x, dtype=np.float32)
    missing = ~np.isfinite(x)
    if not missing.any():
        return x
    rows = np.arange(len(x))[:, None]
    last = np.maximum.accumulate(np.where(missing, -1, rows), axis=0)
    first = np.argmin(missing, axis=0)  # 0 for an all-missing channel
    source = np.where(last < 0, first, last)
    x = np.take_along_axis(np.where(missing, 0.0, x), source, axis=0)
    return x.astype(np.float32)


class Solver(BaseTSFMSolver):
    name = "VisionTS"
    requirements = ["pip::visionts>=1.0.1"]

    parameters = {
        "version": ["1", "++"],
        "size": ["base"],
        "context_length": [1000],
        "multivariate": [False],
    }

    max_variates = 14  # 224-pixel image / 16-pixel patches
    batch_size = 256  # images per forward pass, one per chunk of channels

    @property
    def _version(self):
        # ``-s VisionTS[version=1]`` on the command line gives the integer 1.
        return str(self.version)

    @property
    def supported_tasks(self):
        return {"forecasting"}

    @property
    def model_id(self):
        return f"VisionTS{'++' if self._version == '++' else ''}-{self.size}"

    @property
    def quantile_levels(self):
        return CANONICAL_QUANTILE_LEVELS if self._version == "++" else (0.5,)

    def load_model(self, device, dtype):
        # The MAE runs in float32 regardless of the requested dtype. The
        # weights are loaded here: upstream only prints a message when its own
        # loading fails, and goes on with a randomly initialised model.
        arch = f"mae_{self.size}"
        match self._version:
            case "1":
                model = VisionTS(arch, load_ckpt=False)
                state = torch.hub.load_state_dict_from_url(
                    MAE_URL.format(self.size), map_location="cpu", weights_only=True
                )["model"]
            case "++":
                model = VisionTSpp(
                    arch, load_ckpt=False, quantile=True, clip_input=True, color=True
                )
                path = hf_hub_download(VISIONTSPP_REPO, f"visiontspp_{self.size}.ckpt")
                state = torch.load(path, map_location="cpu", weights_only=True)
                # The median head is stored as the first of the quantile heads.
                state = {
                    k.replace("decoder_pred_1", "decoder_pred"): v
                    for k, v in state["model"].items()
                }
            case _:
                raise ValueError(f"Unsupported VisionTS version {self._version!r}")
        model.vision_model.load_state_dict(state, strict=True)
        return model.to(device).eval()

    def _periodicity(self):
        period = int(self.meta.get("seasonality") or 1)
        return period if 1 <= period <= self.context_length else 1

    def _predict(self, x, prediction_length, periodicity):
        """(B, T, V) histories to (B, H, V, Q) quantiles."""
        if self._version == "++":
            self.model.update_config(
                context_len=x.shape[1],
                pred_len=prediction_length,
                periodicity=periodicity,
                num_patch_input=7,
                padding_mode="constant",
            )
            median, others = self.model(x, fp64=True)
            # The eight other heads are 0.1 to 0.4, then 0.6 to 0.9.
            quantiles = [*others[:4], median, *others[4:]]
        else:
            self.model.update_config(
                context_len=x.shape[1],
                pred_len=prediction_length,
                periodicity=periodicity,
            )
            quantiles = [self.model(x, fp64=True)]
        return torch.stack(quantiles, dim=-1).float().cpu()

    def forecast_batch(self, inputs, covariates, prediction_length):
        """Return one (horizon, channels, quantiles) tensor per input history."""
        periodicity = self._periodicity()
        context = max(1, round(self.context_length / periodicity)) * periodicity
        joint = self._version == "++" and self.multivariate
        width = self.max_variates if joint else 1
        device = next(self.model.parameters()).device

        # Each history is cut into chunks of channels forecast in one image;
        # chunks of equal shape make a batch.
        groups = {}
        for i, inp in enumerate(inputs):
            x = inp.numpy()
            if not x.size:
                raise ValueError("VisionTS history is empty")
            x = torch.from_numpy(fill_missing(x[-context:]))
            for start in range(0, x.shape[1], width):
                chunk = x[:, start : start + width]
                groups.setdefault(tuple(chunk.shape), []).append((i, start, chunk))

        outputs = [
            torch.empty(prediction_length, x.shape[1], len(self.quantile_levels))
            for x in inputs
        ]
        for (_, n_variates), chunks in groups.items():
            for b in range(0, len(chunks), self.batch_size):
                batch = chunks[b : b + self.batch_size]
                x = torch.stack([chunk for _, _, chunk in batch]).to(device)
                with torch.inference_mode():
                    pred = self._predict(x, prediction_length, periodicity)
                for (i, start, _), p in zip(batch, pred):
                    outputs[i][:, start : start + n_variates] = p
        if not all(torch.isfinite(out).all() for out in outputs):
            raise ValueError("VisionTS produced non-finite forecasts")
        return outputs
