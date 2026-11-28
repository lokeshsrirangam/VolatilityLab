"""Keep application-level API tests away from a user's paper account."""
import os
import tempfile
from pathlib import Path


_test_storage = Path(tempfile.mkdtemp(prefix="volatilitylab-pytest-"))
os.environ["VOLATILITYLAB_PAPER_DB_PATH"] = str(_test_storage / "paper_trading.sqlite3")
