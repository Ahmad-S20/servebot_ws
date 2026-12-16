"""ServeBot voice, stage 2: ask the local language model (Ollama) what a sentence means.

No ROS in this file. The model answers with ONE short line:
    go 7 | stop | home | none
and ask() turns that into a code: "go:7", "stop", "home", "none", "bad" (could not read the
answer) or "error" (Ollama is not running, or too slow).

The rules in voice_logic.py check the answer before the robot moves (the number must really be
in the sentence, no "don't", "stop" never comes from the model).

Ollama must be running:  sudo systemctl start ollama
"""
import json
import re
import urllib.request

try:
    from servebot_voice.voice_logic import NUMBER_WORDS
except ImportError:                      # started as a plain script
    from voice_logic import NUMBER_WORDS

# The prompt that won the benchmark on Dec 16 (testing/llm_benchmark.py, "short").
SHORT_PROMPT = """You control a restaurant waiter robot.
Read what the customer said and answer with ONE line only:
go N     (go to table N, only when a table number is said)
stop
home
none     (for everything else)
The text comes from speech recognition, so some words can be wrong.

Rules:
- Use the number that was said. Never guess a number.
- If no table number is said, answer none.
- A number that is not about a table (people, glasses, time) means none.
- If the customer says not to go somewhere, answer none.
- If the customer changes their mind, use the last table said.

Examples:
bring this to table number 5 please -> go 5
head over to table 9 -> go 9
stop -> stop
wait, hold on -> stop
come back home -> home
good evening, nice place -> none
we are 4 people -> none
two waters please -> none
which table is free -> none
what time do you close -> none
don't go to table 2 -> none
table 1, no table 4 -> go 4"""


def normalize_code(text):
    """Read the short answer: go 7 / go seven / go table 7 / stop / home / none."""
    w = re.findall(r"[a-z]+|\d+", text.lower())
    if not w:
        return 'bad'
    if w[0] == 'go' and len(w) > 1:
        n = w[1] if w[1] != 'table' or len(w) < 3 else w[2]
        if n.isdigit():
            return 'go:%d' % int(n)
        if n in NUMBER_WORDS:
            return 'go:%d' % NUMBER_WORDS[n]
        return 'bad'
    return {'stop': 'stop', 'home': 'home', 'none': 'none'}.get(w[0], 'bad')


def http_post(url, path, body, timeout):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


# The same options for every request. Ollama RELOADS the model when the options change (for
# example the context size), so loading it with other options than the questions use would
# make the first answer wait for a second load.
OPTIONS = {'temperature': 0, 'num_predict': 8, 'num_ctx': 1024, 'stop': ['\n']}


class LlmHelper:
    def __init__(self, model='qwen2.5:1.5b', url='http://127.0.0.1:11434', timeout=8.0,
                 load_timeout=20.0, post=http_post):
        self.model = model
        self.url = url
        self.timeout = timeout            # seconds one answer may take
        self.load_timeout = load_timeout  # seconds loading the model may take
        self.post = post

    def ask(self, sentence):
        """Returns go:N, stop, home, none, bad, or error."""
        body = {'model': self.model, 'system': SHORT_PROMPT, 'prompt': sentence, 'stream': False,
                'keep_alive': '5m', 'options': dict(OPTIONS)}
        try:
            reply = self.post(self.url, '/api/generate', body, self.timeout)
            return normalize_code(str(reply.get('response', '')).strip())
        except Exception:                # Ollama off, too slow, model missing ...
            return 'error'

    def preload(self):
        """Load the model AND read the long prompt while the staff member is still speaking.

        The first question otherwise waits for the model to read the whole prompt (about 4 s on
        the Pi). Ollama keeps what it read, so the real question after this one is fast.
        True if Ollama answered."""
        body = {'model': self.model, 'system': SHORT_PROMPT, 'prompt': 'good evening',
                'stream': False, 'keep_alive': '5m', 'options': dict(OPTIONS)}
        try:
            self.post(self.url, '/api/generate', body, self.load_timeout)
            return True
        except Exception:
            return False

    def unload(self):
        """Free the memory (about 1.3 GB) as soon as the model is not needed."""
        return self._keep_alive(0)

    def _keep_alive(self, value):
        try:
            self.post(self.url, '/api/generate',
                      {'model': self.model, 'keep_alive': value, 'options': dict(OPTIONS)},
                      self.load_timeout)
            return True
        except Exception:
            return False
