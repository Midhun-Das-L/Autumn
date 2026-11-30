import os
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Configure the app *before* it is imported: temp DB, demo mode (no API key).
_tmp = tempfile.mkdtemp(prefix="autumn-test-")
os.environ["AUTUMN_DB"] = os.path.join(_tmp, "test.db")
os.environ["ANTHROPIC_API_KEY"] = ""
os.environ["AUTUMN_CHAT_RATE"] = "1000"
os.environ["VOYAGE_API_KEY"] = ""
os.environ["AUTUMN_EMBEDDER"] = "hashing"
os.environ["AUTUMN_ADMIN_TOKEN"] = "test-admin-token-1234567890"


@pytest.fixture(scope="session")
def server_url():
    import uvicorn

    from app.main import app

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="on")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=5)
