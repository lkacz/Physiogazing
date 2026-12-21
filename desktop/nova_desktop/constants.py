"""Centralised constants for the NOVA desktop application."""

# Cache limits
SESSION_CACHE_MAX_ENTRIES = 100
PARSED_CACHE_MAX_ENTRIES = 50

# Manual edit undo/redo stack limit (per session)
MAX_UNDO_STACK_SIZE = 500

# Auto-save
AUTO_SAVE_INTERVAL_MS = 2000

# Window defaults
DEFAULT_WINDOW_WIDTH = 1400
DEFAULT_WINDOW_HEIGHT = 900

# Worker
WORKER_CANCEL_TIMEOUT_MS = 5000
MAX_WORKER_THREADS = 8

# Plot
DOT_SIZE = 4
SCATTER_HIDE_THRESHOLD = 5000  # hide per-point dots when sample count exceeds this
