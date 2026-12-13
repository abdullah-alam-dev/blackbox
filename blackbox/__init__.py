"""BLACK BOX - the flight recorder for AI apps."""

from .faithfulness import check as check_faithfulness
from .store import Store
from .tracer import (
    Trace,
    Tracer,
    current_trace,
    disable,
    enable,
    get_tracer,
    record,
    record_chunks,
    span,
    trace,
)

__version__ = "0.1.0"

__all__ = [
    "Store", "Trace", "Tracer", "check_faithfulness", "current_trace", "disable", "enable",
    "get_tracer", "record", "record_chunks", "span", "trace", "__version__",
]
