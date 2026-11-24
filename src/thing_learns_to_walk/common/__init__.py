"""Shared environment modifications used by the hand walking tasks."""

# mjlab discovers this project's task factories on import. Finish that discovery
# before directly importing a common submodule that those factories also use.
import mjlab  # noqa: F401
