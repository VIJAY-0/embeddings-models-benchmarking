"""Backward-compatible entry point. The implementation lives in the `embedding_bench` package.

Equivalent to:  python -m embedding_bench [options]
"""

import sys

from embedding_bench.cli import main

if __name__ == "__main__":
    sys.exit(main())
