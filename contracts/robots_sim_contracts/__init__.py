"""robots-sim contracts: package schemas, task instances, ground-truth scoring, audits. Dependency-free (PyYAML optional)."""
from . import solution_user_agent  # noqa: F401  (first: tags the AWS SDK calls of everything that imports contracts)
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
