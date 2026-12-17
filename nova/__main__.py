"""Allows ``python -m nova``."""

import sys

from .cli import main

sys.exit(main())
