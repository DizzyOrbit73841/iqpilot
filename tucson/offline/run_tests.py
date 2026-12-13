"""Run once from <tree>/artifacts/package_sources/iqdbc with PYTHONPATH=<tree>:<cwd>."""

import sys

from stubs import offline

if __name__ == "__main__":
  with offline():
    import pytest

    # Run once in this process so the stand-ins are in place before collection.
    raise SystemExit(pytest.main(["-q", "-p", "no:cacheprovider", "-o", "addopts=", *sys.argv[1:]]))  # noqa: TID251
