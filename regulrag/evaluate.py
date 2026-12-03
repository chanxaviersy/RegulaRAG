"""Entry point for running the evaluation from the command line."""

from __future__ import annotations

import sys

from regulrag.cli import main

if __name__ == "__main__":
    sys.exit(main(["evaluate", *sys.argv[1:]]))
