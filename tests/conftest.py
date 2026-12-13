import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import blackbox  # noqa: E402
from blackbox.store import Store  # noqa: E402


@pytest.fixture
def tracer():
    t = blackbox.enable(store=Store(":memory:"), app_version="test")
    yield t
    blackbox.disable()


@pytest.fixture(autouse=True)
def _no_global_tracer_leak():
    yield
    blackbox.disable()
