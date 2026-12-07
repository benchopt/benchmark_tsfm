"""UCR Archive time series classification dataset.

Uses tslearn to download and load any UCR/UEA dataset by name.
Each time series is returned as a (T, C) numpy array; labels are integers.

Data contract output
--------------------
X_train : List[np.ndarray (T, C)]   one array per training sample
y_train : np.ndarray (N,) int       class labels
X_test  : List[np.ndarray (T, C)]
y_test  : np.ndarray (M,) int
task    : "classification"
metrics : ["accuracy", "balanced_accuracy", "f1_weighted"]
n_classes : int
"""

import json

import numpy as np
import pooch
from benchopt import BaseDataset, config
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tslearn.datasets import UCR_UEA_datasets

# Dataset table of timeseriesclassification.com, covering UCR and UEA.
TABLE_URL = "https://timeseriesclassification.com/JSON/datasetTable.json"


def _fetch_table():
    # The live table grows with the archive, so its hash is not pinned.
    return pooch.retrieve(
        TABLE_URL, known_hash=None, path=config.get_data_path(key="UCR")
    )


class Dataset(BaseDataset):
    """UCR Archive classification dataset.

    Parameters
    ----------
    dataset_name : str
        Name of a UCR/UEA dataset (e.g. "ECG5000", "GunPoint").
    debug : bool
        If True, keep only the first 20 training samples for fast testing.
    """

    name = "UCR"
    # Read by the solvers' skip without loading the data.
    task = "classification"

    requirements = ["pip::tslearn", "pip::pooch"]

    parameters = {
        "dataset_name": ["ECG5000"],
        "debug": [False],
    }

    prepare_cache_ignore = ("debug",)

    @property
    def meta(self):
        """Attributes read by the solvers' skip without loading the data."""
        with open(_fetch_table()) as f:
            table = {d["Dataset"]: d for d in json.load(f)}
        # tslearn spells the NonInvasiveFetalECG datasets "Fatal".
        entry = table.get(self.dataset_name.replace("Fatal", "Fetal"))
        meta = {}
        if entry is not None:
            meta = {
                "n_classes": int(entry["Number_of_classes"]),
                "multivariate": entry["Multivariate_flag"] == "1",
            }
        return meta

    def prepare(self):
        UCR_UEA_datasets().load_dataset(self.dataset_name)
        _fetch_table()

    def get_data(self):
        loader = UCR_UEA_datasets()
        X_tr, y_tr, X_te, y_te = loader.load_dataset(self.dataset_name)

        # tslearn returns (N, T, C) — already the right layout.
        X_tr = np.asarray(X_tr, dtype=np.float32)
        X_te = np.asarray(X_te, dtype=np.float32)

        # Encode string labels to consecutive integers.
        le = LabelEncoder()
        y_tr_enc = le.fit_transform(y_tr).astype(np.int64)
        y_te_enc = le.transform(y_te).astype(np.int64)

        if self.debug:
            X_tr, _, y_tr_enc, _ = train_test_split(
                X_tr,
                y_tr_enc,
                train_size=20,
            )
            X_te, _, y_te_enc, _ = train_test_split(
                X_te,
                y_te_enc,
                train_size=20,
            )

        # One (T, C) array per series, without the trailing NaN rows that
        # tslearn adds to pad the variable-length datasets.
        X_train, X_test = (
            [x[: np.flatnonzero(~np.isnan(x).all(axis=1))[-1] + 1] for x in X]
            for X in (X_tr, X_te)
        )

        return dict(
            X_train=X_train,
            y_train=y_tr_enc,
            X_test=X_test,
            y_test=y_te_enc,
            task=self.task,
            metrics=["accuracy", "balanced_accuracy", "f1_weighted"],
            n_classes=int(len(le.classes_)),
        )
