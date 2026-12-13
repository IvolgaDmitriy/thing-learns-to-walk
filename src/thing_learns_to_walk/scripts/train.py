"""Use mjlab's training CLI, configuration overrides and distributed launcher."""

import os
import sys

from mjlab.scripts.train import main as mjlab_train


def main():
    if sys.platform == "darwin":
        # mjlab selects GPU 0 by default. An empty device list selects its CPU launcher.
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    mjlab_train()


if __name__ == "__main__":
    main()
