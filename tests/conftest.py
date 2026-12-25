"""Every test sees the same random numbers, whether it runs alone or after others."""
import copy

import pytest

_start = {}


@pytest.fixture(autouse=True)
def same_random_numbers(request):
    """A file-wide `rng` starts each test from its seed. Shared between tests, it gave a test other numbers when another ran before it."""
    rng = getattr(request.module, "rng", None)
    if hasattr(rng, "bit_generator"):
        rng.bit_generator.state = copy.deepcopy(_start.setdefault(request.module.__name__, copy.deepcopy(rng.bit_generator.state)))
