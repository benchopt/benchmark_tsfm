"""EEG classification datasets of Open EEG Bench.

The datasets are pre-windowed by braindecode and hosted on the Hugging Face
Hub. Each window is returned as a (T, C) array in µV. The subjects are drawn
at random between train and test, all of them, so a solver that needs a
validation set takes it from the training subjects.

Data contract output
--------------------
X_train  : List[np.ndarray (T, C)]   one array per window
y_train  : np.ndarray (N,) int
X_test   : List[np.ndarray (T, C)]
y_test   : np.ndarray (M,) int
task     : "classification"
n_classes : int
ch_names : List[str]   electrode names, in the channel order of the arrays
sfreq    : float       sampling frequency in Hz

References:
    https://github.com/braindecode/OpenEEGBench
"""

import numpy as np

# The hub extra is imported here, so benchopt sees it missing and installs it
import huggingface_hub  # noqa: F401
import zarr  # noqa: F401
from benchopt import BaseDataset
from braindecode.datasets import BaseConcatDataset

from benchmark_utils.eeg import split_subjects

# Pinned revision and classes of each dataset, as in
# ``open_eeg_bench.default_configs.datasets`` (v0.6.0).
DATASETS = {
    # Mental arithmetic vs rest, 36 subjects.
    "arithmetic_zyma2019": dict(
        revision="8359206e7e1b3d1f068033348e291d6677be1920",
        n_classes=2,
    ),
    # BCI Competition IV 2a, 4-class motor imagery, 9 subjects.
    "bcic2a": dict(
        revision="3585206f74463e787688a0f4afd12605c9be700c",
        n_classes=4,
    ),
    # PhysioNet, 4-class motor imagery, 109 subjects.
    "physionet": dict(
        revision="3c9cf8b242ca49550a43028bde3c6db3f1353b51",
        n_classes=4,
    ),
    # BCI Competition 2020-3, 5-class imagined speech, 15 subjects.
    "bcic2020-3": dict(
        revision="8e2addefed44280be79b0c29bb09cc4c723cf18d",
        n_classes=5,
    ),
    # FACED, 9-class emotion recognition, 123 subjects (class 4 has no window).
    "faced": dict(
        revision="18c73355fc71c055e92828384da85bb49bc6e3c0",
        n_classes=9,
    ),
    # ISRUC, 5-class sleep staging, 90 subjects, with the channel names that
    # Open EEG Bench gives its models.
    "isruc-sleep": dict(
        revision="beda68130bc3a84c8e6abf11c527d7c5ff941616",
        n_classes=5,
    ),
    # Mumtaz 2016, major depressive disorder vs healthy, 64 subjects.
    "mdd_mumtaz2016": dict(
        revision="53cd9de1af5f09209d8a0f4fe20aa325c6a5fedb",
        n_classes=2,
    ),
}


class Dataset(BaseDataset):
    """Open EEG Bench classification dataset.

    Parameters
    ----------
    dataset_name : str
        Name of the dataset on the braindecode Hub, a key of ``DATASETS``.
    train_ratio : float
        Fraction of the subjects in the training set.
    debug : bool
        If True, keep only 20 training and 20 test windows.
    """

    name = "OpenEEG"
    # Read by the solvers' skip without loading the data.
    task = "classification"

    requirements = ["pip::braindecode[hub]"]

    parameters = {
        "dataset_name": list(DATASETS),
        "train_ratio": [0.8],
        "debug": [False],
    }

    prepare_cache_ignore = ("train_ratio", "debug")

    @property
    def meta(self):
        """Attributes read by the solvers' skip without loading the data."""
        return {
            "n_classes": DATASETS[self.dataset_name]["n_classes"],
            "multivariate": True,
            "modality": "eeg",
        }

    def prepare(self):
        self._load()

    def _load(self):
        return BaseConcatDataset.pull_from_hub(
            f"braindecode/{self.dataset_name}",
            preload=True,
            revision=DATASETS[self.dataset_name]["revision"],
        )

    def get_data(self):
        windows = self._load()
        metadata = windows.get_metadata().reset_index(drop=True)

        X, y = [], []
        for _, idx in metadata.groupby("subject").groups.items():
            X.append([np.asarray(windows[i][0], dtype=np.float32).T for i in idx])
            y.append(metadata["target"].to_numpy()[idx].tolist())
        seed = self.get_seed(use_dataset=True, use_repetition=True)
        data = split_subjects(X, y, self.train_ratio, seed)
        if self.debug:
            rng = np.random.default_rng(0)
            for split in ("train", "test"):
                keep = rng.choice(len(data[f"y_{split}"]), size=20, replace=False)
                data[f"X_{split}"] = [data[f"X_{split}"][i] for i in keep]
                data[f"y_{split}"] = data[f"y_{split}"][keep]

        recording = windows.datasets[0]
        raw = getattr(recording, "raw", None)
        info = (raw if raw is not None else recording.windows).info
        return dict(
            **data,
            task=self.task,
            metrics=["accuracy", "balanced_accuracy", "f1_weighted"],
            n_classes=DATASETS[self.dataset_name]["n_classes"],
            ch_names=list(info["ch_names"]),
            sfreq=float(info["sfreq"]),
        )
