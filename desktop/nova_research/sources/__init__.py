"""
Signal source profiles — auto-registration on import.

Each sub-module in this package defines a :class:`SourceProfile` and
registers it with the global signal registry.  Importing this package
triggers registration of all known sources.
"""

# Import source modules to trigger auto-registration.
# Add new sources here as they are implemented.
from nova_research.sources import finapres  # noqa: F401
