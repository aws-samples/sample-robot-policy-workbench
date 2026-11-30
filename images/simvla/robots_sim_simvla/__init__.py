try:  # the image copies contracts' hook next to this file (Dockerfile); absent in a source checkout
    from . import solution_user_agent  # noqa: F401  (AWS Solution user-agent token on every SDK call)
except ImportError:
    pass
