import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from servebot_voice.llm_helper import (CHAT_OPTIONS, LlmHelper, OPTIONS, SHORT_PROMPT, clean_reply,
                                       normalize_code, persona)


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


# ---------------------------------------------------------------- stage 3: chat
def chat_post(answer, seen=None):
    def post(url, path, body, timeout):
        if seen is not None:
            seen.append((path, body))
        if isinstance(answer, Exception):
            raise answer
        return {'message': {'role': 'assistant', 'content': answer}}
    return post


def test_clean_reply():
    assert clean_reply("Sure! I'm happy to help.\n\nWould you like anything else?") == \
        "Sure! I'm happy to help."
    assert clean_reply('**Hello** there! \U0001F60A How are you?') == 'Hello there! How are you?'
    assert clean_reply("Robot: I'm fine, thanks! And you? Great to see") == "I'm fine, thanks! And you?"
    assert clean_reply('First full sentence. Second one that is cut') == 'First full sentence.'
    assert clean_reply('no end') == 'no end.'
    assert clean_reply('') == ''
    assert len(clean_reply('x' * 400)) <= 224                     # one very long word: still cut
    assert len(clean_reply('word ' * 100)) <= 224


def test_chat_sends_personality_history_and_sentence():
    seen = []
    h = LlmHelper(post=chat_post("I'm doing great!", seen), name='Jarvis')
    out = h.chat([('hello', 'Hi there!')], 'how are you', 'staff')
    assert out == "I'm doing great!"
    path, body = seen[0]
    assert path == '/api/chat' and body['model'] == 'qwen2.5:1.5b' and body['stream'] is False
    roles = [m['role'] for m in body['messages']]
    assert roles == ['system', 'user', 'assistant', 'user']
    assert 'You are Jarvis' in body['messages'][0]['content']
    assert 'staff' in body['messages'][0]['content'].splitlines()[-1]
    assert body['messages'][-1] == {'role': 'user', 'content': 'how are you'}
    assert body['options'] == CHAT_OPTIONS and body['keep_alive'] == '5m'


def test_the_start_of_the_personality_is_the_same_for_everyone():
    a, b = persona('ServeBot', 'customer'), persona('ServeBot', 'staff')
    cut = a.rindex('Right now')
    assert a[:cut] == b[:b.rindex('Right now')]             # so Ollama can keep what it read


def test_chat_never_raises():
    assert LlmHelper(post=chat_post(OSError('refused'))).chat([], 'hi') is None
    assert LlmHelper(post=chat_post(TimeoutError())).chat([], 'hi') is None
    assert LlmHelper(post=chat_post('')).chat([], 'hi') is None
    assert LlmHelper(post=lambda *a: {'oops': 1}).chat([], 'hi') is None


def test_chat_preload_uses_the_same_context_as_everything_else():
    seen = []
    h = LlmHelper(post=chat_post('ok', seen))
    assert h.preload_chat('customer') and h.unload()
    pre = seen[0][1]
    assert pre['messages'][0]['content'] == persona('ServeBot', 'customer')
    assert pre['options']['num_ctx'] == CHAT_OPTIONS['num_ctx'] == OPTIONS['num_ctx'] \
        == seen[1][1]['options']['num_ctx']                    # a different size would reload the model
    assert LlmHelper(post=chat_post(OSError())).preload_chat() is False


# ---- stage 3b: Ollama's own timing, and the longer load time
def test_stats_text_in_plain_words():
    from servebot_voice.llm_helper import stats_text
    reply = {'load_duration': 6_100_000_000, 'prompt_eval_count': 270, 'prompt_eval_duration': 9_800_000_000,
             'eval_count': 2, 'eval_duration': 400_000_000}
    assert stats_text(reply) == 'model load 6.1 s, read 270 tokens in 9.8 s, wrote 2 tokens in 0.4 s (5.0 per s)'
    assert stats_text({'load_duration': 1_000_000_000}) == 'model load 1.0 s'
    assert stats_text({}) == '' and stats_text(None) == '' and stats_text('x') == ''


def test_preload_chat_keeps_ollama_timing():
    from servebot_voice.llm_helper import LlmHelper
    seen = {}

    def post(url, path, body, timeout):
        seen['timeout'] = timeout
        return {'message': {'content': 'x'}, 'load_duration': 2_000_000_000,
                'prompt_eval_count': 100, 'prompt_eval_duration': 3_000_000_000}
    h = LlmHelper(post=post)
    assert h.load_timeout == 90.0
    assert h.preload_chat('customer') is True
    assert seen['timeout'] == 90.0
    assert h.last_stats == 'model load 2.0 s, read 100 tokens in 3.0 s'


def test_failed_load_returns_false():
    from servebot_voice.llm_helper import LlmHelper

    def post(url, path, body, timeout):
        raise OSError('refused')
    h = LlmHelper(post=post)
    assert h.preload_chat('staff') is False and h.preload() is False


def test_the_personality_knows_who_built_it_and_does_not_recommend():
    text = persona('Jarvis', 'customer')
    assert 'built by Ahmed and Yahya' in text
    assert 'what to recommend' in text and 'Never make up facts' in text
    assert 'You do not choose dishes' in text


def test_warm_up_loads_once_and_frees_the_model_with_the_same_context():
    seen = []

    def post(url, path, body, timeout):
        seen.append((path, body, timeout))
        return {'response': 'h', 'load_duration': 44_000_000_000, 'eval_count': 1,
                'eval_duration': 100_000_000}
    h = LlmHelper(post=post)
    assert h.warm_up() is True
    path, body, timeout = seen[0]
    assert path == '/api/generate' and body['keep_alive'] == 0           # freed again at once
    assert body['options']['num_ctx'] == OPTIONS['num_ctx']              # no second load later
    assert body['options']['num_predict'] == 1 and timeout == 90.0
    assert 'model load 44.0 s' in h.last_stats


def test_warm_up_never_raises():
    def boom(*a):
        raise OSError('refused')
    assert LlmHelper(post=boom).warm_up() is False
