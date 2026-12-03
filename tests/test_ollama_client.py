"""OllamaModel against a local fake server that speaks the /api/chat protocol."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from llmscreen import OllamaModel


class Handler(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.seen.append(body)
        reply = {"message": {"role": "assistant", "content": '{"decision": "KEEP"}'}}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def test_ollama_request_and_response():
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        model = OllamaModel("qwen3:14b", url=f"http://127.0.0.1:{server.server_port}")
        assert model("system text", "user text") == '{"decision": "KEEP"}'
        body = Handler.seen[-1]
        assert body["model"] == "qwen3:14b" and body["format"] == "json"
        assert body["messages"][0] == {"role": "system", "content": "system text"}
        assert body["options"]["seed"] == 42 and body["options"]["temperature"] == 0.1
    finally:
        server.shutdown()


def test_ollama_unreachable_returns_empty():
    model = OllamaModel("x", url="http://127.0.0.1:9", timeout=0.5)
    assert model("s", "p", retries=1) == ""
