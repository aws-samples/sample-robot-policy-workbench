"""A packages tree for the tests: the repository's packages plus the fixture models under tests/fixtures/models (a
locomotion bundle, which robots-sim does not ship). Symlinks, so nothing large is copied."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"


def packages_with_fixtures(dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    for kind in (ROOT / "packages").iterdir():
        if kind.is_dir() and kind.name != "models":
            (dest / kind.name).symlink_to(kind)
    models = dest / "models"
    models.mkdir()
    for m in list((ROOT / "packages" / "models").iterdir()) + list((FIXTURES / "models").iterdir()):
        if m.is_dir():
            (models / m.name).symlink_to(m)
    return dest


def use_fixture_packages(tmp: Path) -> Path:
    """Point the catalog at the tree (``PACKAGES_DIR``) and drop its cache; returns the tree."""
    from robots_sim_api import catalog

    root = packages_with_fixtures(tmp / "packages")
    os.environ["PACKAGES_DIR"] = str(root)
    catalog._CACHE.update(at=0.0, data=None)
    return root


# one tree per test session: the API tests point PACKAGES_DIR at it
import atexit  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402

_TMP = Path(tempfile.mkdtemp(prefix="robots-sim-packages-"))
atexit.register(shutil.rmtree, _TMP, True)
TREE = packages_with_fixtures(_TMP / "packages")
