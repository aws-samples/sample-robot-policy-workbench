"""robots-sim contracts: package schemas, task instances, ground-truth scoring, audits. Dependency-free (PyYAML optional)."""
from .packages import (  # noqa: F401
    PackageError,
    catalog,
    check_compatible,
    load_controller,
    load_robot,
    load_scene,
    load_task,
)

__version__ = "0.1.0"
