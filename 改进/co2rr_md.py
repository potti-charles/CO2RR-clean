#!/usr/bin/env python3
"""Entry point for the DeepSeek-first CO2RR Markdown converter."""

from __future__ import annotations

import sys

from co2rr_md.pipeline import main


if __name__ == "__main__":
    sys.exit(main())
