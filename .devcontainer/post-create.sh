#!/usr/bin/env bash
set -euo pipefail

# onCreateCommand runs in a non-login shell where conda isn't initialized.
source /opt/conda/etc/profile.d/conda.sh

# Dedicated conda-forge env, made the default for terminals (VS Code picks it
# via python.defaultInterpreterPath). The image's base env has a too-new
# Python (bencheval needs < 3.14) and Anaconda-only packages that block
# changing it; `benchopt install` also requires an activated conda env.
conda create -y -n tsfm --override-channels -c conda-forge python=3.13 pip
conda activate tsfm
echo "conda activate tsfm" >> ~/.bashrc

# benchopt from git until 1.10.1 (min_benchopt_version) is on PyPI.
pip install git+https://github.com/benchopt/benchopt.git pre-commit
pre-commit install
benchopt sync-skills

# The first pass can wrongly report freshly installed packages as missing
# (stale import cache in the same process); a second run sees them.
benchopt install -y || benchopt install -y
