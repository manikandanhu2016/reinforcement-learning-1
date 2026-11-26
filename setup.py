# ==========================================================
# setup.py
# ----------------------------------------------------------
# Description:
#   Package definition. Installs the rl_agents and rlcarla packages
#   in editable mode (pip install -e .) with the Python dependencies.
#   The CARLA Python API is installed separately (see docs/INSTALL.md).
# ==========================================================
from setuptools import setup, find_packages

setup(
    name        = "rlcarla",
    version     = "0.2.0",
    description = "DQL-E: entropy-regularized diffusion Q-learning for autonomous driving in CARLA 0.9.16",
    packages    = find_packages(exclude=["legacy*", "tests*", "tools*", "docs*", "assets*"]),
    install_requires = [
        "gymnasium",
        "numpy",
        "torch",
        "pygame",
        "opencv-python",
        "tensorboard",
    ],
    python_requires = ">=3.10",
)
