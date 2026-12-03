"""Allow ``python -m part_removal``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
