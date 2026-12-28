import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from marginmind.agents import Context  # noqa: E402
from marginmind.analytics import Guardrails  # noqa: E402
from marginmind.data import prepare  # noqa: E402
from marginmind.rag import DocumentIndex  # noqa: E402


@pytest.fixture(scope="session")
def df():
    return prepare(pd.read_csv(ROOT / "sample_data" / "sales.csv"))[0]


@pytest.fixture(scope="session")
def index():
    i = DocumentIndex()
    i.add("pricing_policy.pdf", (ROOT / "sample_data" / "pricing_policy.pdf").read_bytes())
    return i


@pytest.fixture
def make_ctx(df, index):
    return lambda llm=None, idx=index: Context(df, Guardrails(), idx, llm)
