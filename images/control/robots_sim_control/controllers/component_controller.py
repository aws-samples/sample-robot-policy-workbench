"""A control stack from a folder: a component of kind ``controller`` (design §5.13).

The run's bundle is fetched and checked (``component_source``), its requirements installed, and its entrypoint
``module:function`` called in this process, the way a packaged stack's ``main()`` runs. It uses the same base API
(``robots_sim_control.controllers.base``: ``Episode``, ``Robot``; ``arm.ArmIO`` for an arm) and claims the episode's end.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from .base import Episode, log


def main() -> int:
    import yaml

    from robots_sim_contracts.component import MANIFEST, check_loaded

    from .. import component_source as cs

    root = cs.fetch(os.environ["COMPONENT_BUNDLE"], Path(tempfile.mkdtemp(prefix="component-")))
    cs.install_requirements(root)
    check_loaded(yaml.safe_load((root / MANIFEST).read_text()), robot=os.environ.get("ROBOT", ""),
                 entry=os.environ["COMPONENT_ENTRY"], runtime=os.environ.get("COMPONENT_RUNTIME", "default"))
    for p in (root / ".deps", root):
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    log(f"component {os.environ['COMPONENT_BUNDLE'][:8]}: {os.environ['COMPONENT_ENTRY']}")
    try:
        rc = cs.load_factory(root, os.environ["COMPONENT_ENTRY"])()
    except Exception as e:  # noqa: BLE001 - the episode fails with the component's error
        Episode(ready=False).claim("failed", reason=f"component raised {e!r}"[:300])
        raise
    return int(rc or 0)


if __name__ == "__main__":
    raise SystemExit(main())
