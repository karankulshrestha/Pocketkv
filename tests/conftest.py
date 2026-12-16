"""Storage backend coverage shared by direct I/O and end-to-end tests."""
import os

import pytest

from pocketkv.store.native import DEFAULT_BACKEND, NATIVE_BACKEND


BACKENDS = [DEFAULT_BACKEND]
if NATIVE_BACKEND != DEFAULT_BACKEND and os.getenv("POCKETKV_TEST_URING") == "1":
    BACKENDS.append(NATIVE_BACKEND)


@pytest.fixture(params=BACKENDS)
def backend(request):
    return request.param


@pytest.fixture
def native_backend():
    if NATIVE_BACKEND not in BACKENDS:
        pytest.skip("set POCKETKV_TEST_URING=1 to test native Linux I/O")
    return NATIVE_BACKEND
