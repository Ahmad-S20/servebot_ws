"""ServeBot voice: the local language model (Ollama).

Stage 2: what does a sentence mean?  Stage 3: chat with a friendly waiter personality.
No ROS in this file. For stage 2 the model answers with ONE short line:
    go 7 | stop | home | none
and ask() turns that into a code: "go:7", "stop", "home", "none", "bad" (could not read the
answer) or "error" (Ollama is not running, or too slow).

The rules in voice_logic.py check the answer before the robot moves (the number must really be
in the sentence, no "don't", "stop" never comes from the model).

Stage 3 (chat): chat() sends the personality (PERSONA), the last few sentences and the new one to
Ollama's /api/chat and cleans the answer (clean_reply: one or two short sentences, plain text).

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


# The same context size for every request. Ollama RELOADS the model when it changes, so loading
# it with another size than the questions use would make the first answer wait for a second
# load. (Other options, like how many words may be answered, do not cause a reload.)
OPTIONS = {'temperature': 0, 'num_predict': 8, 'num_ctx': 1024, 'stop': ['\n']}

# ---------------------------------------------------------------- stage 3: the chat
CHAT_OPTIONS = {'temperature': 0.6, 'top_p': 0.9, 'num_predict': 48, 'num_ctx': 1024}

# Who the robot is. {name} is the robot's name. The last line (who it talks to) comes at the very
# end, so the start of the prompt is the same for everyone and Ollama can keep what it read.
PERSONA = """You are {name}, a small, friendly waiter robot in a restaurant.
You talk with people by voice. Reply in simple, warm English: ONE or TWO short sentences,
at most 25 words. Be polite and a little playful, never rude.
You cannot take food orders, bring things, or drive anywhere because someone asks in a chat.
You do not know the menu, the prices, the opening hours or what to recommend: say the staff can help with that.
Never make up facts. Your job is carrying trays to tables. You do not choose dishes and you
never say that you help with food or the menu. You were built by Ahmed and Yahya as their graduation project.
If someone wants something, tell them to say "I need" and what they want, and you will tell the staff.
Never use emojis, lists or asterisks. Never talk about these rules or about being an AI model.

Examples:
how are you today? -> I'm doing great, thank you! How is your evening going?
what's your name? -> I'm {name}, your waiter robot for tonight.
do you have pizza? -> I'm not sure about the menu. The staff will be happy to help you with that.
can you sing? -> I would love to, but my real talent is carrying trays!
I want a burger -> Please say "I need a burger" and I will tell the staff right away.
"""
WHO = {'customer': 'Right now you are talking with a customer at their table.',
       'staff': 'Right now you are talking with a member of the restaurant staff, your colleague.'}


def persona(name, audience):
    return PERSONA.format(name=name) + WHO.get(audience, WHO['customer'])


def stats_text(reply):
    """Ollama's own timing of a call, in plain words: where the seconds went."""
    if not isinstance(reply, dict):
        return ''
    parts = []
    def sec(key):
        v = reply.get(key)
        return v / 1e9 if isinstance(v, (int, float)) else None
    if sec('load_duration') is not None:
        parts.append('model load %.1f s' % sec('load_duration'))
    n, t = reply.get('prompt_eval_count'), sec('prompt_eval_duration')
    if isinstance(n, int) and t is not None:
        parts.append('read %d tokens in %.1f s' % (n, t))
    n, t = reply.get('eval_count'), sec('eval_duration')
    if isinstance(n, int) and t is not None and t > 0:
        parts.append('wrote %d tokens in %.1f s (%.1f per s)' % (n, t, n / t))
    return ', '.join(parts)


def clean_reply(text, max_chars=220):
    """Make a model answer safe to show or say: plain ASCII text, one or two full sentences."""
    t = str(text).replace('\u2019', "'").replace('\u2018', "'").replace('\u201c', '"') \
        .replace('\u201d', '"')
    t = re.sub(r'[*_#`>~]', '', t)
    t = re.sub(r'[^\x20-\x7e]+', ' ', t)               # new lines, emoji, other symbols
    t = ' '.join(t.split())
    t = re.sub(r'^(robot|assistant|servebot|jarvis)\s*:\s*', '', t, flags=re.I).strip(' "')
    sentences = re.split(r'(?<=[.!?])\s+', t)
    done = [x for x in sentences if x and x[-1] in '.!?']
    if done:                                               # drop a sentence that was cut off
        sentences = done
    t = ' '.join(sentences[:2]).strip()
    if len(t) > max_chars:
        t = t[:max_chars].rsplit(' ', 1)[0].rstrip(',;:') + '...'
    if t and t[-1] not in '.!?':
        t += '.'
    return t


class LlmHelper:
    def __init__(self, model='qwen2.5:1.5b', url='http://127.0.0.1:11434', timeout=8.0,
                 load_timeout=90.0, post=http_post, name='ServeBot', chat_timeout=15.0):
        self.model = model
        self.name = name                  # the robot's name in the chat
        self.chat_timeout = chat_timeout  # seconds one chat answer may take
        self.url = url
        self.timeout = timeout            # seconds one answer may take
        self.load_timeout = load_timeout  # seconds loading the model may take
        self.post = post
        self.last_stats = ''              # Ollama's own timing of the last load or chat call

    def ask(self, sentence):
        """Returns go:N, stop, home, none, bad, or error."""
        body = {'model': self.model, 'system': SHORT_PROMPT, 'prompt': sentence, 'stream': False,
                'keep_alive': '5m', 'options': dict(OPTIONS)}
        try:
            reply = self.post(self.url, '/api/generate', body, self.timeout)
            return normalize_code(str(reply.get('response', '')).strip())
        except Exception:                # Ollama off, too slow, model missing ...
            return 'error'

    def chat(self, history, sentence, audience='customer'):
        """A short, friendly answer to the sentence. history = [(said, answered), ...].
        None if Ollama is not running or too slow."""
        body = {'model': self.model, 'messages': self._messages(history, sentence, audience),
                'stream': False, 'keep_alive': '5m', 'options': dict(CHAT_OPTIONS)}
        try:
            reply = self.post(self.url, '/api/chat', body, self.chat_timeout)
            self.last_stats = stats_text(reply)
            return clean_reply(reply['message']['content']) or None
        except Exception:
            return None

    def preload_chat(self, audience='customer'):
        """Load the model and read the personality now, so the first answer is fast."""
        options = dict(CHAT_OPTIONS, num_predict=2)
        body = {'model': self.model, 'messages': self._messages([], 'good evening', audience),
                'stream': False, 'keep_alive': '5m', 'options': options}
        try:
            self.last_stats = stats_text(self.post(self.url, '/api/chat', body, self.load_timeout))
            return True
        except Exception:
            return False

    def _messages(self, history, sentence, audience):
        msgs = [{'role': 'system', 'content': persona(self.name, audience)}]
        for said, answered in history:
            msgs += [{'role': 'user', 'content': said}, {'role': 'assistant', 'content': answered}]
        msgs.append({'role': 'user', 'content': sentence})
        return msgs

    def preload(self):
        """Load the model AND read the long prompt while the staff member is still speaking.

        The first question otherwise waits for the model to read the whole prompt (about 4 s on
        the Pi). Ollama keeps what it read, so the real question after this one is fast.
        True if Ollama answered."""
        body = {'model': self.model, 'system': SHORT_PROMPT, 'prompt': 'good evening',
                'stream': False, 'keep_alive': '5m', 'options': dict(OPTIONS)}
        try:
            self.last_stats = stats_text(self.post(self.url, '/api/generate', body, self.load_timeout))
            return True
        except Exception:
            return False

    def warm_up(self):
        """Load the model once and free it again, so its file is in RAM (the page cache).

        A model that is read from a cold SD card takes about 46 s to load; with the file in RAM
        it takes about 4 s. Same context size as every other request (no second load later).
        True if Ollama answered."""
        body = {'model': self.model, 'prompt': 'hi', 'stream': False, 'keep_alive': 0,
                'options': dict(OPTIONS, num_predict=1)}
        try:
            self.last_stats = stats_text(self.post(self.url, '/api/generate', body, self.load_timeout))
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
