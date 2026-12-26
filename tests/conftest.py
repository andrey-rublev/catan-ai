"""Skip browser tests on machines without Playwright's Chromium."""
from collections.abc import Generator

import pytest


@pytest.fixture
def python_rollouts(monkeypatch: pytest.MonkeyPatch) -> None:
    """For tests that watch the Python search at work. The compiled library deals and plays without calling it."""
    from catan.rl import native

    monkeypatch.setattr(native, "_LIB", None)


def _skip_without_browser() -> Generator[None, object, object]:
    try:
        return (yield)
    except Exception as exc:
        if type(exc).__module__.startswith("playwright.") and "Executable doesn't exist" in str(exc):
            pytest.skip("Install Playwright Chromium")
        raise


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup() -> Generator[None, object, object]:
    return (yield from _skip_without_browser())


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call() -> Generator[None, object, object]:
    return (yield from _skip_without_browser())
