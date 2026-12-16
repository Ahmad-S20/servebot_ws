import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from servebot_voice.llm_helper import LlmHelper, SHORT_PROMPT, normalize_code


def test_normalize_code():
    assert normalize_code('go 7') == 'go:7'
    assert normalize_code('Go seven') == 'go:7'
    assert normalize_code('go table 12') == 'go:12'
    assert normalize_code('stop') == 'stop'
    assert normalize_code(' Home.') == 'home'
    assert normalize_code('none') == 'none'
    for bad in ['', 'go', 'go to the kitchen', 'go_back_to_kitchen', '{"action": "stop"}',
                'table:7}=userlander']:
        assert normalize_code(bad) == 'bad', bad


def fake_post(answer, seen=None):
    def post(url, path, body, timeout):
        if seen is not None:
            seen.append((path, body))
        if isinstance(answer, Exception):
            raise answer
        return {'response': answer}
    return post


def test_ask_returns_a_code():
    seen = []
    h = LlmHelper(post=fake_post('go 3\n', seen))
    assert h.ask('go through tab 3') == 'go:3'
    path, body = seen[0]
    assert path == '/api/generate' and body['model'] == 'qwen2.5:1.5b'
    assert body['system'] == SHORT_PROMPT and body['prompt'] == 'go through tab 3'
    assert body['stream'] is False and body['options']['temperature'] == 0


def test_ask_never_raises():
    assert LlmHelper(post=fake_post(OSError('refused'))).ask('x') == 'error'
    assert LlmHelper(post=fake_post(TimeoutError())).ask('x') == 'error'
    assert LlmHelper(post=fake_post('banana')).ask('x') == 'bad'


def test_preload_and_unload():
    seen = []
    h = LlmHelper(post=fake_post('none', seen))
    assert h.preload() and h.unload()
    assert [b['keep_alive'] for _, b in seen] == ['5m', 0]
    # the preload reads the same prompt with the same options as a question, so the model
    # is loaded once and the prompt is already read when the real question comes
    h.ask('x')
    pre, ask = seen[0][1], seen[2][1]
    assert pre['system'] == ask['system'] == SHORT_PROMPT
    assert pre['options'] == ask['options'] == seen[1][1]['options']
    assert LlmHelper(post=fake_post(OSError())).unload() is False
    assert LlmHelper(post=fake_post(OSError())).preload() is False


def test_against_a_real_http_server():
    """The same HTTP calls as Ollama's /api/generate, on a local fake server."""
    got = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            got.append(body)
            out = json.dumps({'response': 'go 5'}).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = HTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        h = LlmHelper(url='http://127.0.0.1:%d' % srv.server_address[1], timeout=3)
        assert h.ask('table number five please') == 'go:5'
        assert h.preload()
        assert got[0]['prompt'] == 'table number five please'
    finally:
        srv.shutdown()
    assert LlmHelper(url='http://127.0.0.1:1', timeout=1).ask('x') == 'error'   # nothing listens
