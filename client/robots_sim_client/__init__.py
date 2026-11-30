"""rs: the command line and Python SDK of robots-sim (the same calls, as functions, for a notebook)."""
from robots_sim_contracts import solution_user_agent  # noqa: F401  (AWS Solution user-agent token on every SDK call)
from .api import Client, RsError

__all__ = ["Client", "RsError"]
