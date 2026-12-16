import json, time, urllib.request

SYSTEM = """You control a restaurant waiter robot.
Turn the customer's sentence into ONE JSON command.
Allowed commands:
{"action":"go_to_table","table":N}   (N is the table number)
{"action":"stop"}
{"action":"go_home"}
{"action":"none"}   (use this for anything that is not a command)
The sentence comes from speech recognition, so it can have mistakes.
Reply with JSON only.
Examples:
take this to table 3 -> {"action":"go_to_table","table":3}
hold on, wait -> {"action":"stop"}
go back to the kitchen -> {"action":"go_home"}
hello how are you -> {"action":"none"}"""

def parse(text):
    body = json.dumps({
        "model": "qwen2.5:1.5b", "system": SYSTEM, "prompt": text,
        "stream": False, "format": "json", "keep_alive": "30m",
        "options": {"temperature": 0},
    }).encode()
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate", body,
                                 {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req).read())["response"].strip()

TESTS = [
    "So, robot, can you go to table number three?",
    "Server bot, please take this to table seven",
    "stop",
    "wait wait wait",
    "go back to the kitchen",
    "hello, how are you?",
    "what is the weather today",
    "table five",
    "take me to the table by the window",
    "So what can you go to table number 3? Is that how many? Heck yeah!",
    "خذني إلى الطاولة رقم ثلاثة",
]

for s in TESTS:
    t = time.time()
    out = parse(s)
    print("%.1fs | %s -> %s" % (time.time() - t, s, out))
