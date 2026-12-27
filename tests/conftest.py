import pytest

from lawbench_agent import tasks as tasks_module
from lawbench_agent.agents import base
from lawbench_agent.corpus import Corpus
from lawbench_agent.tasks import load_bank
from tests import sample


@pytest.fixture(autouse=True)
def no_repeats(monkeypatch):
    """A request to a model API that fails is not repeated, so a test sees each failure once. Tests about repeating set their own numbers."""
    monkeypatch.setattr(base, "RETRIES", 0)
    monkeypatch.setattr(base, "BACKOFF", 0.0)


@pytest.fixture(scope="session")
def corpus():
    return Corpus.load()


@pytest.fixture(scope="session")
def bank():
    """The real question bank shipped with the package."""
    return load_bank()


@pytest.fixture
def mini(tmp_path, monkeypatch):
    """A two-task bank on disk that the package reads instead of the real one (also from the command line)."""
    q, docs = sample.write_bank(tmp_path / "bank")
    monkeypatch.setattr(tasks_module, "QUESTIONS_DIR", q)
    monkeypatch.setattr(tasks_module, "DOCUMENTS_DIR", docs)
    return load_bank()
