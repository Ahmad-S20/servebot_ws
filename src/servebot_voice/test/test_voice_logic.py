from servebot_voice.voice_logic import (BUILT_BY, RECOMMEND_REPLY, Voice, asks_for_a_recommendation,
                                        asks_who_built_it, find_name, find_request, words)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def acts(events):
    return [e['action'] for e in events]


def test_name_spellings():
    for s in ['ServeBot go home', 'server bot go home', 'Serve bot, go home', 'servo bot go home',
              'go home servebot']:
        assert find_name(words(s)) is not None, s
    for s in ['the server brought it', 'please preserve about it', 'observe the robot',
              'we sat at table three last night', 'service please']:
        assert find_name(words(s)) is None, s


def test_clear_commands_need_the_name():
    v = Voice()
    ev = v.hear('ServeBot, go to table three')
    assert ev == [{'action': 'go_to_table', 'table': 3, 'source': 'rules'}]
    assert v.mode == 'stop_only'
    v = Voice()
    assert v.hear('Go to table three') == []
    assert v.hear('We sat at table three last night') == []
    assert v.hear('Server bot, take this to table seven.')[0]['table'] == 7
    v = Voice()
    assert acts(v.hear('servo bot go home')) == ['go_home']
    v = Voice()
    assert v.hear('ServeBot, bring this to table number 12')[0]['table'] == 12


def test_stop_works_for_everyone():
    for mode in ('command', 'stop_only', 'chat'):
        v = Voice()
        v.mode = mode
        for s in ['stop', 'Wait.', 'hold on a second', 'stub', 'ServeBot stop']:
            assert acts(v.hear(s)) == ['stop'], (mode, s)
    v = Voice()
    v.mode = 'off'
    assert v.hear('stop') == []


def test_stop_only_ignores_everything_else():
    v = Voice()
    v.set_mode('stop_only')
    assert v.hear('ServeBot go to table five') == []
    assert v.hear('hello how are you') == []


def test_not_understood_and_help():
    v = Voice()
    ev = v.hear('ServeBot, go through tab 3')
    assert acts(ev) == ['not_understood'] and v.mode == 'command'
    assert acts(v.hear('ServeBot, no, table five, not three')) == ['not_understood']
    ev = v.hear('ServeBot, help me')
    assert acts(ev) == ['help']
    assert acts(v.hear('go through tab 3')) == ['ask_llm']   # the model is on now: no name needed


def test_chat_on_and_off():
    v = Voice()
    assert acts(v.hear('ServeBot')) == ['chat_on'] and v.mode == 'chat'
    assert acts(v.hear('that is all')) == ['chat_off'] and v.mode == 'command'
    ev = v.hear('ServeBot, how are you today?')
    assert acts(ev) == ['chat_on', 'chat_text'] and ev[1]['text'] == 'how are you today'
    assert acts(v.hear('ServeBot, lets talk')) == []          # already chatting
    assert v.hear('I like your color')[0]['action'] == 'chat_text'
    v = Voice()
    assert acts(v.hear("Servebot, let's chat")) == ['chat_on']


def test_staff_chat_can_still_move():
    v = Voice()
    v.hear('ServeBot')
    ev = v.hear('ServeBot go to table four')
    assert ev[0]['table'] == 4 and v.mode == 'stop_only'


def test_customer_table_cannot_move_the_robot():
    v = Voice()
    ev = v.set_mode('chat')
    assert ev == [{'action': 'chat_on', 'reason': 'mode'}] and v.customer_zone
    assert v.set_mode('chat') == []                            # already there
    assert v.hear('how is your evening')[0]['action'] == 'chat_text'
    ev = v.hear('ServeBot go to table five')
    assert ev[0]['action'] == 'chat_text' and ev[0]['note'] == 'move_not_allowed'
    assert v.mode == 'chat'
    assert acts(v.hear('stop')) == ['stop']
    assert acts(v.hear('thank you')) == ['chat_off'] and v.mode == 'command'
    assert v.customer_zone                                     # still at the customer
    assert acts(v.hear('ServeBot go to table five')) == ['chat_text']
    v.set_mode('command')                                      # the robot left the table
    assert not v.customer_zone


def test_chat_timeout_and_mode_change():
    c = Clock()
    v = Voice(chat_timeout=20, clock=c)
    v.hear('ServeBot')
    v.chat_model_ready()                                       # the model is loaded
    c.t = 10
    assert v.tick() == []
    v.hear('hello there')
    c.t = 29
    assert v.tick() == []
    c.t = 31
    assert v.tick() == [{'action': 'chat_off', 'reason': 'timeout'}] and v.mode == 'command'
    v.hear('ServeBot')
    assert acts(v.set_mode('stop_only')) == ['chat_off']
    assert v.set_mode('banana') is None


def test_extra_spellings_and_name_flag():
    v = Voice()
    assert acts(v.hear('Servable, go to table three')) == ['go_to_table'] and v.name_heard
    v = Voice()
    v.hear('Hello everyone')
    assert not v.name_heard
    v = Voice(names=['jarvis'])
    assert v.hear('Servable, go to table three') == []
    assert acts(v.hear('Jarvis, go to table three')) == ['go_to_table']


def test_name_flag_also_on_stop_sentences():
    v = Voice()
    assert acts(v.hear('ServeBot stop')) == ['stop'] and v.name_heard
    assert acts(v.hear('stop')) == ['stop'] and not v.name_heard


def test_jarvis_spellings():
    for s in ['Jarvis, go home', 'jarvas go home', 'go home Jarvis', 'Hey Jarvis.']:
        assert find_name(words(s)) is not None, s
    for s in ['the service was nice', 'I carried six chairs', 'harvest festival']:
        assert find_name(words(s)) is None, s


def test_repeated_name_is_one_call():
    v = Voice()
    assert acts(v.hear('Jarvis Jarvis')) == ['chat_on']
    v = Voice()
    assert acts(v.hear('Jarvis, Jarvis, go to table two')) == ['go_to_table']


def test_words_before_the_name_are_kept():
    v = Voice()
    v.hear('Jarvis')
    ev = v.hear('Can you hear me, Jarvis?')
    assert ev == [{'action': 'chat_text', 'text': 'can you hear me'}]
    assert find_name(words('go to table three Jarvis')) == ['go', 'to', 'table', 'three']


# ---------------------------------------------------------------- stage 2: help mode
def helped(**kw):
    clock = Clock()
    kw.setdefault('help_timeout', 15.0)                       # short times keep the tests small
    v = Voice(clock=clock, **kw)
    assert acts(v.hear('Jarvis, help me')) == ['help']
    v.model_ready()                                           # loaded at once: 15 s start now
    return v, clock


def test_llm_is_off_until_help():
    v = Voice()
    assert not v.llm_on
    assert acts(v.hear('Jarvis, go through tab 3')) == ['not_understood']   # asks nothing
    assert not v.llm_on
    v.hear('Jarvis help')
    assert v.llm_on


def test_help_then_model_answer_moves_and_turns_the_model_off():
    v, _ = helped()
    ev = v.hear('go through tab 3')
    assert ev == [{'action': 'ask_llm', 'text': 'go through tab 3'}] and v.llm_busy
    assert v.hear('go through tab 3') == []                   # still thinking: no second question
    ev = v.llm_result('go through tab 3', 'go:3')
    assert ev == [{'action': 'go_to_table', 'table': 3, 'source': 'llm'},
                  {'action': 'help_off', 'reason': 'done'}]
    assert v.mode == 'stop_only' and not v.llm_on and not v.llm_busy


def test_in_help_the_rules_still_go_first():
    v, _ = helped()
    ev = v.hear('go to table five')                           # clear: the model is not asked
    assert ev[0] == {'action': 'go_to_table', 'table': 5, 'source': 'rules'}
    assert acts(ev) == ['go_to_table', 'help_off'] and not v.llm_busy


def test_model_answers_are_checked():
    for sentence, code in [('take it to table seven', 'go:9'),       # a number nobody said
                           ("don't go to table three", 'go:3'),      # a negation
                           ('hello there', 'stop'),                  # stop never comes from the model
                           ('hello there', 'none'), ('blah', 'bad'),
                           ('go to the garden', 'home')]:            # no home word
        v, _ = helped()
        v.hear('x y z')
        ev = v.llm_result(sentence, code)
        assert acts(ev) == ['not_understood'], (sentence, code)
        assert v.llm_on and v.mode == 'command'                      # still waiting for a repeat
    v, _ = helped()
    v.hear('please bring it back to the kitchen')                    # rules read this one themselves
    v, _ = helped()
    v.hear('uh kitchen thing')
    assert acts(v.llm_result('uh kitchen thing', 'home')) == ['go_home', 'help_off']


def test_help_times_out():
    v, clock = helped()
    clock.t = 14
    assert v.tick() == []
    clock.t = 16
    assert v.tick() == [{'action': 'help_off', 'reason': 'timeout'}]
    assert v.hear('go through tab 3') == []                   # no name, model off: ignored


def test_answer_of_a_question_asked_in_time_is_used_even_if_slow():
    v, clock = helped()
    v.hear('go through tab 3')
    clock.t = 16                                              # the help time is over, the model not
    assert v.tick() == []                                     # waits for the running question
    assert acts(v.llm_result('go through tab 3', 'go:3')) == ['go_to_table', 'help_off']


def test_answer_after_stop_is_dropped():
    v, _ = helped()
    v.hear('go through tab 3')
    assert acts(v.hear('stop')) == ['stop', 'help_off']
    assert v.llm_result('go through tab 3', 'go:3') == [] and v.mode == 'command'
    assert not v.llm_busy


def test_stop_ends_help():
    v, _ = helped()
    assert acts(v.hear('stop')) == ['stop', 'help_off'] and not v.llm_on


def test_model_unavailable():
    v, _ = helped()
    v.hear('go through tab 3')
    assert acts(v.llm_result('go through tab 3', 'error')) == ['llm_unavailable', 'help_off']
    assert not v.llm_on and not v.llm_busy


def test_repeated_help_keeps_it_open_and_chat_closes_it():
    v, clock = helped()
    clock.t = 10
    assert acts(v.hear('Jarvis help')) == ['help']
    clock.t = 20
    assert v.tick() == [] and v.llm_on
    assert acts(v.hear('Jarvis, chat')) == ['help_off', 'chat_on'] and v.mode == 'chat'


def test_changing_mode_closes_help():
    v, _ = helped()
    assert v.set_mode('stop_only') == [{'action': 'help_off', 'reason': 'mode_changed'}]


def test_no_moves_at_a_customer_table():
    v, _ = helped()
    v.set_mode('chat')
    v.set_mode('command')            # staff area again: normal
    v.customer_zone = True           # (as if still at the table)
    v.hear('Jarvis, help')
    v.hear('uh table three please')
    ev = v.llm_result('uh table three please', 'go:3')
    assert acts(ev) == ['chat_text'] and ev[0]['note'] == 'move_not_allowed'


def test_confirm_mode():
    v, clock = helped(confirm=True)
    v.hear('go through tab 3')
    ev = v.llm_result('go through tab 3', 'go:3')
    assert ev == [{'action': 'propose', 'proposal': {'action': 'go_to_table', 'table': 3, 'source': 'llm'}}]
    assert v.mode == 'command'
    assert v.hear('hmm') == []                                # something else: keeps waiting
    ev = v.hear('Jarvis, yes')
    assert ev[0] == {'action': 'go_to_table', 'table': 3, 'source': 'llm_confirmed'}
    assert v.mode == 'stop_only'
    # "no" cancels
    v, clock = helped(confirm=True)
    v.hear('go through tab 3')
    v.llm_result('go through tab 3', 'go:3')
    assert v.hear('no') == [{'action': 'propose_cancelled', 'reason': 'no'}]
    assert v.mode == 'command' and v.llm_on                    # can try again
    # silence cancels
    v.hear('go through tab 4')
    v.llm_result('go through tab 4', 'go:4')
    clock.t = 11
    assert v.tick() == [{'action': 'propose_cancelled', 'reason': 'timeout'}]
    # a negation is not a yes
    v, clock = helped(confirm=True)
    v.hear('go through tab 3')
    v.llm_result('go through tab 3', 'go:3')
    assert v.hear('no not yes') == [{'action': 'propose_cancelled', 'reason': 'no'}]


# ---------------------------------------------------------------- the help time starts when ready
def test_help_time_starts_when_the_model_is_ready():
    clock = Clock()
    v = Voice(clock=clock, help_timeout=15.0)
    assert acts(v.hear('Jarvis, help me')) == ['help']
    clock.t = 20
    assert v.tick() == [] and v.llm_on                        # still loading: the time has not started
    clock.t = 8.4
    v.model_ready()                                           # (loaded after 8.4 s, as on the Pi)
    clock.t = 22
    assert v.tick() == [] and v.llm_on                        # 13.6 s after ready: still open
    clock.t = 24
    assert v.tick() == [{'action': 'help_off', 'reason': 'timeout'}]


def test_loading_cannot_last_forever():
    clock = Clock()
    v = Voice(clock=clock, help_timeout=15.0)
    v.hear('Jarvis, help me')
    clock.t = 104
    assert v.tick() == []
    clock.t = 106                                             # 90 s to load + 15 s: give up
    assert v.tick() == [{'action': 'help_off', 'reason': 'timeout'}]


def test_a_sentence_in_progress_keeps_help_open():
    v, clock = helped()
    v.hearing = True                                          # the node is recording or reading
    clock.t = 20                                              # the 15 s are over
    assert v.tick() == [] and v.llm_on
    assert acts(v.hear('go through tab 3')) == ['ask_llm']    # the sentence is still used
    v.hearing = False
    assert acts(v.llm_result('go through tab 3', 'go:3')) == ['go_to_table', 'help_off']
    v, clock = helped()                                       # a sentence that was noise
    v.hearing = True
    clock.t = 20
    v.hearing = False
    assert v.tick() == [{'action': 'help_off', 'reason': 'timeout'}]


def test_model_failed_to_load():
    v = Voice()
    v.hear('Jarvis, help me')
    assert acts(v.model_failed()) == ['llm_unavailable', 'help_off'] and not v.llm_on
    assert v.model_failed() == []                             # nothing open: nothing to close


# ---------------------------------------------------------------- 30 s safety and "Jarvis, close"
def test_safety_time_is_30_seconds_by_default():
    clock = Clock()
    v = Voice(clock=clock)
    assert v.help_timeout == 30.0
    v.hear('Jarvis, help me')
    v.model_ready()
    clock.t = 29
    assert v.tick() == [] and v.llm_on
    clock.t = 31
    assert v.tick() == [{'action': 'help_off', 'reason': 'timeout'}]


def test_jarvis_close_turns_the_model_off():
    for phrase in ['Jarvis, close', 'Jarvis close help', 'close, Jarvis', 'Jarvis, never mind',
                   'Jarvis, forget it']:
        v, _ = helped()
        assert v.hear(phrase) == [{'action': 'help_off', 'reason': 'closed'}], phrase
        assert not v.llm_on and v.mode == 'command'


def test_close_needs_the_name_and_a_short_sentence():
    v, _ = helped()
    assert acts(v.hear('close')) == ['ask_llm']               # no name: it is for the model
    v, _ = helped()
    assert acts(v.hear('Jarvis, close to table 3')) == ['go_to_table', 'help_off']   # a move wins
    v, _ = helped()
    assert acts(v.hear('Jarvis, please close the little door')) == ['ask_llm']        # too long


def test_close_with_nothing_open_does_nothing():
    v = Voice()
    assert v.hear('Jarvis, close') == [] and v.mode == 'command'


def test_a_model_answer_that_is_not_a_move_restarts_the_safety_time():
    v, clock = helped()
    clock.t = 10
    v.hear('uh blah blah')
    assert acts(v.llm_result('uh blah blah', 'none')) == ['not_understood']
    clock.t = 24
    assert v.tick() == [] and v.llm_on                        # restarted at 10: open until 25
    clock.t = 26
    assert v.tick() == [{'action': 'help_off', 'reason': 'timeout'}]


# ---------------------------------------------------------------- stage 3: customer requests
def test_requests_are_found_by_rules():
    cases = {
        'I need ketchup': ['ketchup'],
        'can I have some napkins please': ['napkins'],
        'could you bring me the bill': ['the bill'],
        "I'd like water and ice": ['water', 'ice'],
        'ketchup please': ['ketchup'],
        'call the waiter': ['a waiter'],
        'we need two forks': [],                    # a request, but no item the robot knows
        'I need help': [],
    }
    for text, items in cases.items():
        assert find_request(words(text)) == {'items': items}, text


def test_not_a_request():
    for text in ['how are you today', 'do you have ketchup', 'I need to think', 'I want to know',
                 'I need a moment', "I don't need napkins", 'no napkins please', 'what is the check',
                 'I like your color']:
        assert find_request(words(text)) is None, text


def test_request_events_in_chat():
    v = Voice()
    v.set_mode('chat')
    ev = v.hear('I need ketchup and napkins')
    assert ev == [{'action': 'request', 'items': ['ketchup', 'napkins'], 'text': 'I need ketchup and napkins'},
                  {'action': 'chat_text', 'text': 'I need ketchup and napkins', 'request': True}]
    ev = v.hear('what is your name')
    assert ev == [{'action': 'chat_text', 'text': 'what is your name'}]
    # a request with the name, from the staff area: chat starts and the request goes out
    v = Voice()
    assert acts(v.hear('Jarvis, I need napkins')) == ['chat_on', 'request', 'chat_text']


def test_stop_still_wins_in_chat_with_a_request_word():
    v = Voice()
    v.set_mode('chat')
    assert acts(v.hear('stop, I need ketchup')) == ['stop']


# ---- stage 3b: the chat time starts when the model is ready, not when the chat starts
def test_chat_time_does_not_run_while_the_model_loads():
    c = Clock()
    v = Voice(chat_timeout=20, clock=c)
    v.hear('Jarvis, chat')
    c.t = 30                                                   # the model needs 30 s to load
    assert v.tick() == [] and v.mode == 'chat'
    v.chat_model_ready()                                       # ready at t = 30: the 20 s start now
    c.t = 49
    assert v.tick() == []
    c.t = 51
    assert v.tick() == [{'action': 'chat_off', 'reason': 'timeout'}] and v.mode == 'command'


def test_chat_time_starts_when_the_load_fails_too():
    c = Clock()
    v = Voice(chat_timeout=20, clock=c)
    v.hear('Jarvis, chat')
    c.t = 20
    v.chat_model_ready()                                       # the node calls this on failure as well
    c.t = 39
    assert v.tick() == []
    c.t = 41
    assert v.tick() == [{'action': 'chat_off', 'reason': 'timeout'}]


def test_chat_load_cannot_last_forever():
    c = Clock()
    v = Voice(chat_timeout=20, clock=c)
    v.hear('Jarvis, chat')
    c.t = 109
    assert v.tick() == []
    c.t = 111                                                  # 90 s to load + 20 s
    assert v.tick() == [{'action': 'chat_off', 'reason': 'timeout'}]


def test_customer_table_chat_waits_for_the_model_too():
    c = Clock()
    v = Voice(chat_timeout=20, clock=c)
    assert acts(v.set_mode('chat')) == ['chat_on']
    c.t = 25
    assert v.tick() == []
    v.chat_model_ready()
    c.t = 44
    assert v.tick() == []
    c.t = 46
    assert acts(v.tick()) == ['chat_off']


def test_a_sentence_in_progress_keeps_chat_open():
    c = Clock()
    v = Voice(chat_timeout=20, clock=c)
    v.hear('Jarvis, chat')
    v.chat_model_ready()
    v.hearing = True
    c.t = 40
    assert v.tick() == []
    v.hearing = False
    assert acts(v.tick()) == ['chat_off']


def test_leaving_chat_clears_the_loading_flag():
    c = Clock()
    v = Voice(chat_timeout=20, clock=c)
    v.hear('Jarvis, chat')
    v.hear('thanks')                                           # chat ends while still loading
    assert not v.chat_loading
    v.hear('Jarvis, chat')
    v.chat_model_ready()
    assert not v.chat_loading


# ---- stage 3c: "who built you" and "what do you recommend" are answered by rules
def test_who_built_you_is_found_by_rules():
    for text in ['who built you', 'Who made you?', 'who created you', 'who designed this robot',
                 'who programmed you', 'who is your creator', 'who are your makers',
                 'who built this robot', 'hey who made you guys', 'who has built you']:
        assert asks_who_built_it(words(text)), text


def test_not_a_who_built_you_question():
    for text in ['who made this pizza', 'who made this', 'who is your waiter', 'what is your name',
                 'who is the manager', 'how are you', "I don't know who made you", 'where are you from']:
        assert not asks_who_built_it(words(text)), text


def test_recommendation_questions_are_found_by_rules():
    for text in ['what do you recommend', 'what would you recommend tonight',
                 'can you recommend something', 'any recommendations', 'what do you suggest',
                 "what's good here", 'what is popular here', 'what is the most popular dish',
                 "what's the best dish", "what's today's special"]:
        assert asks_for_a_recommendation(words(text)), text


def test_not_a_recommendation_question():
    for text in ['how are you', 'do you have pizza', 'I need ketchup', 'tell me a joke',
                 "I don't need a recommendation", 'that is a good song', 'what is your name']:
        assert not asks_for_a_recommendation(words(text)), text


def test_who_built_you_event_has_a_fixed_reply_and_no_request():
    v = Voice()
    v.set_mode('chat')
    ev = v.hear('who built you')
    assert ev == [{'action': 'chat_text', 'text': 'who built you', 'reply': BUILT_BY}]
    assert BUILT_BY == 'I was built by Ahmed and Yahya as a graduation project.'
    # with the name, from the staff area: chat starts, the answer is the same
    v = Voice()
    ev = v.hear('Jarvis, who made you')
    assert acts(ev) == ['chat_on', 'chat_text'] and ev[1]['reply'] == BUILT_BY


def test_recommendation_goes_to_the_staff_as_a_request():
    v = Voice()
    v.set_mode('chat')
    ev = v.hear('what do you recommend')
    assert ev == [{'action': 'request', 'items': ['a recommendation'],
                   'text': 'what do you recommend', 'reply': RECOMMEND_REPLY},
                  {'action': 'chat_text', 'text': 'what do you recommend', 'request': True}]
    assert RECOMMEND_REPLY == "I'm not sure about the menu. The staff can help you, and I'll let them know."


def test_stop_still_wins_over_the_new_questions():
    v = Voice()
    v.set_mode('chat')
    assert acts(v.hear('stop, who built you')) == ['stop']
    assert acts(v.hear('stop, what do you recommend')) == ['stop']


def test_a_normal_request_is_not_changed():
    v = Voice()
    v.set_mode('chat')
    ev = v.hear('I need ketchup')
    assert ev[0] == {'action': 'request', 'items': ['ketchup'], 'text': 'I need ketchup'}


# ---- stage 3d: spellings Whisper really wrote on the Pi (Dec 18)
def test_chad_is_chat_and_not_a_sentence():
    v = Voice()
    assert v.hear('Jarvis Chad') == [{'action': 'chat_on'}]
    assert Voice().hear('Jarvis, chat') == [{'action': 'chat_on'}]


def test_jarvis_lookalikes_from_whisper_are_the_name():
    for w in ['dorvis', 'dorvus', 'darvis', 'jarvus', 'jervis', 'garvis', 'harvis']:
        assert find_name(words('%s, go to table five' % w)) == ['go', 'to', 'table', 'five'], w
    assert find_name(words('Dorvus Chad')) == ['chad']


def test_other_words_are_not_the_name():
    for w in ['doris', 'serves', 'curves', 'carves', 'nervous', 'nerves', 'service', 'harvest',
              'travis', 'dorothy']:
        assert find_name(words('%s, go to table five' % w)) is None, w
    assert find_name(words('Dorvis go home'), names=['servebot']) is None   # only with the name jarvis


def test_dorvus_chad_starts_the_chat():
    v = Voice()
    assert v.hear('Dorvus Chad.') == [{'action': 'chat_on'}]
    v = Voice()
    assert v.hear('Dorvis, go to table five')[0]['action'] == 'go_to_table'
