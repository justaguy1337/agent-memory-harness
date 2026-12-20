import pytest

from context import assembler
from memory import ingest, recall
from tests.fakes import FakeEncoder


@pytest.fixture(autouse=True)
def in_tmp_dir(tmp_path, monkeypatch):
    """state/, traces/, workspace/ and notes/ are cwd-relative, so each test gets its own."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture(autouse=True)
def offline_tokenizer(monkeypatch):
    """tiktoken downloads its vocabulary on first use; tests must not touch the network."""
    monkeypatch.setattr(assembler, "_encoder", FakeEncoder)


real_ingest = ingest.ingest
real_recall = recall.recall


@pytest.fixture(autouse=True)
def no_memory(monkeypatch):
    """Loop tests script exact LLM queues; memory tests restore `real_ingest` and `real_recall`."""
    monkeypatch.setattr(ingest, "ingest", lambda *args, **kwargs: None)
    monkeypatch.setattr(recall, "recall", lambda *args, **kwargs: [])
