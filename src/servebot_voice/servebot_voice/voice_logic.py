"""ServeBot voice: what the robot does with a sentence it heard.

No ROS and no microphone in this file, so it is easy to test.
Stage 1: stop words, the robot's name, command rules, chat mode on/off.
Stage 2: "Jarvis, help" turns the language model on for a short time. The next sentence
goes to the model if the rules cannot read it. When the robot starts to move, the model
is off again.
Stage 3: chat. Every sentence in chat mode becomes a "chat_text" event (the node answers it
with the language model). A customer asking for something ("I need ketchup") becomes a
"request" event for the staff, found by rules, so it works even if the model is off.

The robot has a mode:
    off        hears nothing
    stop_only  only stop words count (the robot is driving)
    command    stopped: "ServeBot, go to table three" is a command
    chat       talking mode (the language model answers)

How a sentence is handled:
    1. stop words always work, for anyone, with no name
    2. in stop_only mode nothing else counts
    3. in command mode a sentence without the robot's name is ignored
    4. with the name: a clear command is done, the name alone starts chat,
       a command the rules cannot read becomes "not_understood"
"""
import difflib
import re
import time

# ---------------------------------------------------------------- settings
# The robot answers to these names (not decided yet). Whisper often changes a made-up name,
# so add the spellings it really writes. Change them with: --ros-args -p names:="['jarvis']"
NAME_MATCH = 0.82                 # 1.0 = exactly the name; lower accepts more spellings
# Whisper wrote 'Jarvis' as 'Dorvis' and 'Dorvus' on the Pi. Any short start + a vowel + 'rv' + i or u
# + 's' counts (dorvis, dorvus, darvis, jervis ...), only with the name jarvis. Not 'serves',
# 'curves', 'nervous' or 'doris'.
JARVIS_LOOKALIKE = re.compile(r'^[a-z]{1,2}[aeiou]rv[iu]s$')
NAMES = ['jarvis', 'servebot', 'servable']
STOP_WORDS = ['stop', 'wait', 'halt', 'freeze', 'hold on', 'stub', 'cancel']
HOME_WORDS = ['kitchen', 'home', 'base']
HOME_VERBS = ['go', 'back', 'return', 'come']
NEGATIONS = ["don't", 'dont', 'not', 'never', 'cancel', 'no', 'nope']
CHAT_WORDS = ['chat', 'talk', 'llm', 'conversation', 'speak', 'chad']   # 'chad' = how Whisper writes 'chat' sometimes
HELP_WORDS = ['help']
COMMANDISH = ['go', 'take', 'bring', 'deliver', 'send', 'move', 'drive', 'table', 'tab',
              'tables', 'kitchen', 'home', 'return', 'come', 'number']
EXIT_PHRASES = ["that's all", 'thats all', 'that is all', 'thank you', 'thanks', 'goodbye',
                'bye', 'never mind', 'nevermind', 'no thanks', 'stop chatting',
                'stop talking', 'chat off', 'end chat']
NUMBER_WORDS = {'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6,
                'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10, 'eleven': 11, 'twelve': 12}
YES_WORDS = ['yes', 'yeah', 'yep', 'confirm', 'correct', 'okay', 'ok', 'sure', 'do it',
             'go ahead']
NO_WORDS = ['no', 'nope', 'wrong', 'negative']        # "cancel" is already a stop word
MODES = ('off', 'stop_only', 'command', 'chat')
# stage 3: things a customer can ask for. The words must be said with a request phrase
# ("I need ...", "can I have ...", "bring me ...") or with "please". Add your own items here.
REQUEST_PHRASES = ['i need', 'we need', 'i want', 'we want', "i'd like", 'i would like',
                   'we would like', 'can i have', 'could i have', 'may i have', 'can we have',
                   'could we have', 'bring me', 'bring us', 'get me', 'get us',
                   'can you bring', 'could you bring', 'can you get', 'could you get',
                   'please bring', 'call the', 'call a', 'call someone']
REQUEST_ITEMS = {                 # word said -> how the robot says it
    'ketchup': 'ketchup', 'catsup': 'ketchup', 'mayo': 'mayonnaise', 'mayonnaise': 'mayonnaise',
    'mustard': 'mustard', 'sauce': 'sauce', 'napkin': 'napkins', 'napkins': 'napkins',
    'tissue': 'tissues', 'tissues': 'tissues', 'water': 'water', 'ice': 'ice',
    'bill': 'the bill', 'check': 'the bill', 'menu': 'the menu', 'fork': 'a fork',
    'spoon': 'a spoon', 'knife': 'a knife', 'plate': 'a plate', 'glass': 'a glass',
    'cup': 'a cup', 'straw': 'a straw', 'straws': 'straws', 'salt': 'salt', 'pepper': 'pepper',
    'bread': 'bread', 'tea': 'tea', 'coffee': 'coffee', 'juice': 'juice', 'refill': 'a refill',
    'waiter': 'a waiter', 'staff': 'someone from the staff', 'manager': 'the manager'}
REQUEST_FILLER = ['a', 'an', 'the', 'some', 'more', 'another', 'one', 'please', 'any', 'extra',
                  'my', 'our', 'little']
NOT_A_REQUEST = ['to', 'moment', 'minute', 'minutes', 'second', 'seconds', 'sec', 'time', 'break',
                 'think']                  # "I need a moment", "I want to know ..."
# stage 3c: two questions the robot answers by rules, so the answer is always true and instant.
BUILT_BY = 'I was built by Ahmed and Yahya as a graduation project.'
BUILDER_VERBS = ['built', 'made', 'created', 'designed', 'programmed', 'developed', 'invented',
                 'build', 'make', 'create', 'design', 'program', 'develop']
BUILDER_NOUNS = ['creator', 'creators', 'maker', 'makers', 'builder', 'builders', 'developer',
                 'developers', 'designer', 'designers', 'programmer', 'programmers', 'inventor']
RECOMMEND_WORDS = ['recommend', 'recommends', 'recommended', 'recommendation', 'recommendations',
                   'suggest', 'suggests', 'suggestion', 'suggestions']
RECOMMEND_PHRASES = ["what's good", 'what is good', "what's popular", 'what is popular',
                     'most popular', 'best dish', 'best thing', 'chef special', "today's special",
                     'special of the day']
RECOMMEND_REPLY = "I'm not sure about the menu. The staff can help you, and I'll let them know."
CHAT_TIMEOUT = 20.0               # seconds of silence that end chat mode
HELP_TIMEOUT = 30.0               # safety: the model goes off after this many quiet seconds
                                  # (counted from "model ready", restarts after each answer)
CLOSE_PHRASES = ['close', 'dismiss', 'never mind', 'nevermind', 'forget it']   # "Jarvis, close"
LOAD_ALLOWANCE = 90.0             # seconds the model may need to load (cold SD card: 46-50 s) before the help or chat time starts
CONFIRM_TIMEOUT = 10.0            # seconds to say "yes" when confirm is on
# ------------------------------------------------------------------------


def words(text):
    return re.findall(r"[a-z']+|\d+", text.lower().replace('’', "'"))


def has_phrase(tokens, phrase):
    p = words(phrase)
    return any(tokens[i:i + len(p)] == p for i in range(len(tokens) - len(p) + 1))


def has_stop(tokens):
    return any(has_phrase(tokens, w) for w in STOP_WORDS)


def find_request(tokens):
    """Does a customer ask for something? None, or {'items': [...]} (items can be empty:
    "I need help" is a request for the staff without a known item)."""
    if any(w in NEGATIONS for w in tokens):
        return None
    items = []
    for t in tokens:
        name = REQUEST_ITEMS.get(t)
        if name and name not in items:
            items.append(name)
    asked = False
    for phrase in REQUEST_PHRASES:
        p = words(phrase)
        for i in range(len(tokens) - len(p) + 1):
            if tokens[i:i + len(p)] == p:
                rest = [t for t in tokens[i + len(p):] if t not in REQUEST_FILLER]
                if rest and rest[0] not in NOT_A_REQUEST:
                    asked = True
    if items and (asked or 'please' in tokens):
        return {'items': items}
    return {'items': []} if asked else None


def asks_who_built_it(tokens):
    """"Who built you?", "who made this robot", "who is your creator". ("who made this" alone can
    be about the food, so it needs "you" or "robot".)"""
    if any(w in NEGATIONS for w in tokens):
        return False
    if 'who' in tokens and any(v in tokens for v in BUILDER_VERBS) \
            and ('you' in tokens or 'robot' in tokens):
        return True
    return 'your' in tokens and any(n in tokens for n in BUILDER_NOUNS)


def asks_for_a_recommendation(tokens):
    """"What do you recommend?", "any suggestions", "what's popular here". The robot does not know
    the menu, so the staff answer this."""
    if any(w in NEGATIONS for w in tokens):
        return False
    return any(w in RECOMMEND_WORDS for w in tokens) \
        or any(has_phrase(tokens, p) for p in RECOMMEND_PHRASES)


# What the robot says without asking the language model (instant, and always the same)
GREETING = {'customer': 'Hello! Let me know if you need anything.', 'staff': "Hi! I'm listening."}
FAREWELL = "You're welcome! Call me if you need anything."
NOT_ALLOWED = 'Sorry, I can only drive when the staff tell me to.'
SORRY = "Sorry, I can't chat right now."


def request_reply(items):
    """The answer to a request, for example: Of course! I'll tell the staff you'd like ketchup."""
    if not items:
        return "Of course! I'll let the staff know."
    what = items[0] if len(items) == 1 else ', '.join(items[:-1]) + ' and ' + items[-1]
    return "Of course! I'll tell the staff you'd like %s." % what


def table_numbers(tokens):
    """Numbers said right after the word 'table' (also 'table number 3')."""
    found = set()
    for i, tok in enumerate(tokens):
        if tok == 'table':
            j = i + 1
            while j < len(tokens) and tokens[j] in ('number', 'no', 'num'):
                j += 1
            if j < len(tokens):
                if tokens[j].isdigit():
                    found.add(int(tokens[j]))
                elif tokens[j] in NUMBER_WORDS:
                    found.add(NUMBER_WORDS[tokens[j]])
    return found


def numbers_in(tokens):
    """Every number in the sentence, as digits or words (used to check the model's answer)."""
    found = set()
    for tok in tokens:
        if tok.isdigit():
            found.add(int(tok))
        elif tok in NUMBER_WORDS:
            found.add(NUMBER_WORDS[tok])
    return found


def has_home(tokens):
    return any(w in tokens for w in HOME_WORDS) and any(v in tokens for v in HOME_VERBS)


def find_name(tokens, names=NAMES):
    """Return the words after the name (or before it, if nothing comes after), or None."""
    lookalike = 'jarvis' in [n.lower() for n in names]

    def close(s):
        return (lookalike and bool(JARVIS_LOOKALIKE.match(s))) or \
            any(difflib.SequenceMatcher(None, s, n).ratio() >= NAME_MATCH for n in names)
    for n in (1, 2):                                  # one word first, then "serve bot" as two
        for i in range(len(tokens) - n + 1):
            if close(''.join(tokens[i:i + n])):
                after, before = tokens[i + n:], tokens[:i]
                rest = after if after else before
                return [t for t in rest if not close(t)]       # "Jarvis Jarvis" is one call
    return None


class Voice:
    def __init__(self, chat_timeout=CHAT_TIMEOUT, clock=time.monotonic, names=NAMES,
                 help_timeout=HELP_TIMEOUT, confirm=False, confirm_timeout=CONFIRM_TIMEOUT,
                 load_allowance=LOAD_ALLOWANCE):
        self.names = tuple(n.lower() for n in names)
        self.name_heard = False           # did the last sentence contain the name?
        self.mode = 'command'
        self.customer_zone = False        # True at a customer's table: no move commands
        self.chat_timeout = chat_timeout
        self.help_timeout = help_timeout
        self.load_allowance = load_allowance
        self.confirm = confirm            # True: the robot waits for "yes" before an LLM move
        self.confirm_timeout = confirm_timeout
        self.clock = clock
        self.last_heard = clock()
        self.help_until = None            # the language model is on until this time
        self.llm_busy = False             # a question to the model is running
        self.loading = False              # the model is still loading: the help time has not started
        self.chat_loading = False         # a chat started and the model is still loading: no chat timeout yet
        self.hearing = False              # the node is recording or reading a sentence right now
        self.pending = None               # a move the model proposed, waiting for "yes"
        self.pending_until = 0.0

    @property
    def llm_on(self):
        return self.help_until is not None

    def _help_on(self):
        if not self.llm_on or self.loading:
            self.loading = True                        # the help time starts when the model is ready
            self.help_until = self.clock() + self.load_allowance + self.help_timeout
        else:
            self.help_until = self.clock() + self.help_timeout

    def model_ready(self):
        """The node says the model finished loading: now the help time starts."""
        if self.llm_on and self.loading:
            self.loading = False
            self.help_until = self.clock() + self.help_timeout
        return []

    def chat_model_ready(self):
        """The node says the chat model finished loading (or failed): now the chat time starts."""
        if self.mode == 'chat' and self.chat_loading:
            self.last_heard = self.clock()
        self.chat_loading = False
        return []

    def model_failed(self):
        """The node says Ollama did not answer while loading."""
        if not self.llm_on:
            return []
        return [{'action': 'llm_unavailable'}] + self._help_off('llm_error')

    def _help_off(self, reason):
        was_on = self.llm_on
        self.help_until = None
        self.loading = False
        self.pending = None
        return [{'action': 'help_off', 'reason': reason}] if was_on else []

    # -------- the navigation side tells the voice node where the robot is
    def set_mode(self, mode):
        """From /voice/listen. 'chat' means: arrived at a customer, so no move commands."""
        if mode not in MODES:
            return None
        events = []
        if self.mode == 'chat' and mode != 'chat':
            events.append({'action': 'chat_off', 'reason': 'mode_changed'})
            self.chat_loading = False
        if mode != 'command':
            events += self._help_off('mode_changed')
        if mode == 'chat':
            if self.mode != 'chat':
                events.append({'action': 'chat_on', 'reason': 'mode'})
                self.chat_loading = True
            self.customer_zone = True
            self.last_heard = self.clock()
        elif mode == 'command':
            self.customer_zone = False
        self.mode = mode
        return events

    def tick(self):
        """Call about once a second: chat, "yes" and language-model timeouts."""
        events = []
        now = self.clock()
        # the chat time does not run while the model loads, or while a sentence is being heard
        limit = self.chat_timeout + (self.load_allowance if self.chat_loading else 0.0)
        if self.mode == 'chat' and not self.hearing and now - self.last_heard > limit:
            self.mode = 'command'
            self.chat_loading = False
            events.append({'action': 'chat_off', 'reason': 'timeout'})
        if self.pending is not None and now > self.pending_until:
            self.pending = None
            events.append({'action': 'propose_cancelled', 'reason': 'timeout'})
        # not while a question runs, and not while a sentence is being recorded or read
        if self.llm_on and not self.llm_busy and not self.hearing and now > self.help_until:
            events += self._help_off('timeout')
        return events

    # -------- a sentence was heard
    def hear(self, text):
        tokens = words(text)
        if not tokens or self.mode == 'off':
            return []
        self.last_heard = self.clock()
        rest = find_name(tokens, self.names)
        self.name_heard = rest is not None
        if self.mode == 'chat' and any(has_phrase(tokens, p) for p in EXIT_PHRASES):
            self.mode = 'command'
            self.chat_loading = False
            return [{'action': 'chat_off', 'reason': 'phrase'}]
        if has_stop(tokens):
            return [{'action': 'stop'}] + self._help_off('stop')
        if self.mode == 'stop_only':
            return []
        if self.mode == 'command' and self.pending is not None:
            return self._answer_pending(rest if rest is not None else tokens)
        if self.mode == 'command' and self.llm_on:
            return self._in_help(text.strip(), tokens, rest)
        if rest is None:
            if self.mode == 'chat':
                return self._chat_events(text.strip())
            return []                                  # command mode: no name, not for the robot
        return self._with_name(text.strip(), rest)

    @staticmethod
    def _wants_close(rest):
        """A short "Jarvis, close" / "Jarvis, never mind": turn the model off."""
        return len(rest) <= 3 and any(has_phrase(rest, p) for p in CLOSE_PHRASES)

    @staticmethod
    def _clear_move(rest):
        """A move the rules can read for sure, or None."""
        nums = table_numbers(rest)
        negated = any(w in NEGATIONS for w in rest)
        if len(nums) == 1 and not negated:
            return {'action': 'go_to_table', 'table': next(iter(nums))}
        if has_home(rest) and not negated:
            return {'action': 'go_home'}
        return None

    def _start_move(self, move, source, text):
        if self.customer_zone:
            return [{'action': 'chat_text', 'text': text, 'note': 'move_not_allowed'}]
        events = [dict(move, source=source)]
        events += self._help_off('done')               # the robot drives: the model is off again
        self.mode = 'stop_only'                        # it drives now: listen for stop only
        return events

    def _with_name(self, text, rest):
        move = self._clear_move(rest)
        if move:
            return self._start_move(move, 'rules', text)
        if self.mode == 'command' and self._wants_close(rest):
            return self._help_off('closed')            # nothing open: nothing happens
        if any(w in HELP_WORDS for w in rest) and self.mode == 'command':
            self._help_on()
            return [{'action': 'help', 'text': ' '.join(rest)}]
        if any(w in COMMANDISH for w in rest):
            return [{'action': 'not_understood', 'text': ' '.join(rest)}]
        # the name alone, "let's chat", or a free sentence: talk
        events = []
        if self.mode != 'chat':
            self.mode = 'chat'
            events += self._help_off('chat')
            events.append({'action': 'chat_on'})
            self.chat_loading = True
            self.last_heard = self.clock()
        if rest and not any(w in CHAT_WORDS for w in rest):
            events += self._chat_events(' '.join(rest))
        return events

    @staticmethod
    def _chat_events(text):
        """A chat sentence. A request also goes out as its own event, for the staff."""
        tokens = words(text)
        if asks_who_built_it(tokens):                  # a fixed true answer, no model
            return [{'action': 'chat_text', 'text': text, 'reply': BUILT_BY}]
        if asks_for_a_recommendation(tokens):          # the staff recommend, not the robot
            return [{'action': 'request', 'items': ['a recommendation'], 'text': text,
                     'reply': RECOMMEND_REPLY},
                    {'action': 'chat_text', 'text': text, 'request': True}]
        req = find_request(tokens)
        if req:
            return [{'action': 'request', 'items': req['items'], 'text': text},
                    {'action': 'chat_text', 'text': text, 'request': True}]
        return [{'action': 'chat_text', 'text': text}]

    # -------- stage 2: the language model is on
    def _in_help(self, text, tokens, rest):
        """The model is on. The rules still go first, and the name is not needed."""
        if rest is not None and not any(w in HELP_WORDS for w in rest) \
                and (not rest or any(w in CHAT_WORDS for w in rest)):
            return self._with_name(text, rest)         # "Jarvis" or "Jarvis, chat": talk instead
        said = rest if rest is not None else tokens
        move = self._clear_move(said)
        if move:
            return self._start_move(move, 'rules', text)
        if rest is not None and self._wants_close(rest):
            return self._help_off('closed')            # "Jarvis, close": the model goes off now
        core = [t for t in said if t not in HELP_WORDS]
        if not core:                                   # just "Jarvis, help" again
            self._help_on()
            return [{'action': 'help', 'text': ''}]
        if self.llm_busy:
            return []
        self.llm_busy = True
        return [{'action': 'ask_llm', 'text': ' '.join(core)}]

    def llm_result(self, sentence, code):
        """The model answered. code: go:N, home, stop, none, bad or error."""
        self.llm_busy = False
        if not self.llm_on:                            # the help time ended while it thought
            return []
        if code == 'error':
            return [{'action': 'llm_unavailable'}] + self._help_off('llm_error')
        tokens = words(sentence)
        negated = any(w in NEGATIONS for w in tokens)
        move = None
        if code.startswith('go:') and not negated:
            n = int(code[3:])
            if n in numbers_in(tokens):                # never a number that was not said
                move = {'action': 'go_to_table', 'table': n}
        elif code == 'home' and not negated and any(w in HOME_WORDS for w in tokens):
            move = {'action': 'go_home'}
        if move is None:                               # "stop" is never taken from the model
            self.help_until = self.clock() + self.help_timeout     # try again: the safety time restarts
            return [{'action': 'not_understood', 'text': sentence, 'by': 'llm'}]
        if self.customer_zone:
            return [{'action': 'chat_text', 'text': sentence, 'note': 'move_not_allowed'}]
        if self.confirm:
            self.pending = dict(move, source='llm')
            self.pending_until = self.clock() + self.confirm_timeout
            self.help_until = self.pending_until + 1.0
            return [{'action': 'propose', 'proposal': dict(self.pending)}]
        return self._start_move(move, 'llm', sentence)

    def _answer_pending(self, said):
        if any(has_phrase(said, w) for w in YES_WORDS) and not any(w in NEGATIONS for w in said):
            move = {k: v for k, v in self.pending.items() if k != 'source'}
            self.pending = None
            return self._start_move(move, 'llm_confirmed', ' '.join(said))
        if any(w in NO_WORDS for w in said):
            self.pending = None
            return [{'action': 'propose_cancelled', 'reason': 'no'}]
        return []                                      # something else: keep waiting
