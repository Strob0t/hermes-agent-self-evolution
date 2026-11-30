import logging

import pytest


@pytest.fixture(autouse=True)
def _restore_evolution_logger():
    # main() adds a stderr handler to "evolution"; keep it out of the other tests.
    log = logging.getLogger("evolution")
    saved = (list(log.handlers), log.propagate, log.level)
    yield
    log.handlers[:] = saved[0]
    log.propagate, log.level = saved[1], saved[2]
