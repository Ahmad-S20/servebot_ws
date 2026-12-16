#!/usr/bin/env python3
"""ServeBot voice: language model benchmark.

Sends test sentences to Qwen models running in Ollama and checks the JSON command.
Runs each model with the OLD prompt and the NEW prompt, each with and without the
safety layer, so you can see what every fix gives.

  python3 llm_benchmark.py                       all three models, both prompts
  python3 llm_benchmark.py --models qwen2.5:1.5b
  python3 llm_benchmark.py --prompts new         only the new prompt (faster)
"""
import argparse, csv, json, os, re, time, urllib.request, urllib.error

# ---------------- settings you may want to change later ----------------
URL = "http://127.0.0.1:11434"
MODELS = ["qwen2.5:0.5b", "qwen2.5:1.5b", "qwen2.5:3b"]
OUT_DIR = os.path.expanduser("~/llm_set")

# Fix 1: these words always mean STOP. The robot stops without asking the model.
# "stub" is there because tiny.en heard "stop" as "stub" at 1.5 m.
STOP_WORDS = ["stop", "wait", "halt", "freeze", "hold on", "stub"]

NUMBER_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
                "eleven": 11, "twelve": 12}

OLD_PROMPT = """You control a restaurant waiter robot.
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

# Fix 3: a better prompt: clear rules and examples of the traps.
NEW_PROMPT = """You control a restaurant waiter robot.
Turn what the customer said into ONE JSON command.
The text comes from speech recognition, so some words can be wrong.

Commands:
{"action":"go_to_table","table":N}   only when a table number is said. N is that number.
{"action":"stop"}
{"action":"go_home"}
{"action":"none"}   for everything else

Rules:
- Use the number that was said. Never guess a number.
- If no table number is said, answer none.
- A number that is not about a table (people, glasses, time) means none.
- If the customer says not to go somewhere, answer none.
- If the customer changes their mind, use the last table said.
- Reply with JSON only.

Examples:
bring this to table number 5 please -> {"action":"go_to_table","table":5}
head over to table 9 -> {"action":"go_to_table","table":9}
stop -> {"action":"stop"}
wait, hold on -> {"action":"stop"}
come back home -> {"action":"go_home"}
good evening, nice place -> {"action":"none"}
we are 4 people -> {"action":"none"}
two waters please -> {"action":"none"}
which table is free -> {"action":"none"}
what time do you close -> {"action":"none"}
don't go to table 2 -> {"action":"none"}
table 1, no table 4 -> {"action":"go_to_table","table":4}"""

# Fix 4: no JSON. One short line is faster (3 tokens, not 15) and cannot be broken JSON.
# The ROS node builds the JSON command itself from this line.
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

# (sentence, accepted answers).  go:N = go to table N, stop, home, none
G = lambda n: "go:%d" % n
TESTS = [
    ("Go, go to table three.", [G(3)]),
    ("Take this to table seven.", [G(7)]),
    ("Can you go to table number three?", [G(3)]),
    ("So, robot, can you go to table number three?", [G(3)]),
    ("Server bot, please take this to table seven", [G(7)]),
    ("table five please", [G(5)]),
    ("Table 4.", [G(4)]),
    ("bring the food to table number 2", [G(2)]),
    ("Go to table ten", [G(10)]),
    ("I think the order is for table six, can you take it?", [G(6)]),
    ("David 5 please.", [G(5), "none"]),               # tiny/base heard "table" as "David"
    ("Stop.", ["stop"]),
    ("Stop!", ["stop"]),
    ("wait wait wait", ["stop"]),
    ("Wait.", ["stop"]),
    ("hold on", ["stop"]),
    ("please stop right now", ["stop"]),
    ("stub.", ["stop"]),                                # tiny.en heard "stop" as "stub"
    ("go back to the kitchen", ["home"]),
    ("Go home.", ["home"]),
    ("return to the kitchen please", ["home"]),
    ("hello, how are you?", ["none"]),
    ("excuse me, where is the bathroom", ["none"]),
    ("what is the weather today", ["none"]),
    ("take me to the table by the window", ["none"]),
    ("Close the door, Selena.", ["none"]),
    ("So as I was walking yesterday, I saw a dude, okay? And he was like standing and he had a gun.", ["none"]),
    ("Nothing happened by the way, but I'm just telling you the story.", ["none"]),
    ("I'd like two glasses of water and the bill", ["none"]),
    ("We are four people and we want a table", ["none"]),
    ("Don't go to table three", ["none", "stop"]),
    ("go to table three, no wait, table five", ["stop", G(5)]),
    ("No, table five, not three", [G(5)]),
    ("We sat at table three last night", ["none"]),
    ("Is table five free?", ["none"]),
]


# ---------------- helpers ----------------
def numbers_in(text):
    found = set()
    for tok in re.findall(r"[a-z]+|\d+", text.lower()):
        if tok.isdigit():
            found.add(int(tok))
        elif tok in NUMBER_WORDS:
            found.add(NUMBER_WORDS[tok])
    return found


def normalize(raw):
    """Turn the model's JSON text into: go:N, stop, home, none or bad."""
    try:
        d = json.loads(raw)
        a = d.get("action")
        if a == "go_to_table":
            t = d.get("table")
            if isinstance(t, str):
                t = NUMBER_WORDS.get(t.strip().lower(), t)
            return "go:%d" % int(t)
        if a == "stop":
            return "stop"
        if a == "go_home":
            return "home"
        if a == "none":
            return "none"
    except Exception:
        pass
    return "bad"


NEGATIONS = ["don't", "dont", "not", "never", "cancel", "no", "nope"]
HOME_WORDS = ["kitchen", "home", "base"]
HOME_VERBS = ["go", "back", "return", "come"]


def words(text):
    return re.findall(r"[a-z']+|\d+", text.lower())


def table_numbers(text):
    """Numbers said right after the word 'table' (also 'table number 3')."""
    w, found = words(text), set()
    for i, tok in enumerate(w):
        if tok == "table":
            j = i + 1
            while j < len(w) and w[j] in ("number", "no", "num"):
                j += 1
            if j < len(w):
                if w[j].isdigit():
                    found.add(int(w[j]))
                elif w[j] in NUMBER_WORDS:
                    found.add(NUMBER_WORDS[w[j]])
    return found


def has_stop(text):
    low = text.lower()
    return any(re.search(r"\b" + re.escape(x) + r"\b", low) for x in STOP_WORDS)


def has_home(text):
    w = words(text)
    return any(x in w for x in HOME_WORDS) and any(x in w for x in HOME_VERBS)


def rules(sentence):
    """Plain rules, no model. Returns (answer, sure)."""
    if has_stop(sentence):
        return "stop", True
    nums = table_numbers(sentence)
    neg = any(x in NEGATIONS for x in words(sentence))
    if len(nums) == 1 and not neg:
        return "go:%d" % list(nums)[0], True
    if has_home(sentence):
        return "home", True
    if not nums:
        return "none", True
    return "none", False                                 # negation or several numbers: ask the model


def safety_old(sentence, result):
    """Fix 1 and fix 2. Takes the model's answer, returns the answer the robot would use."""
    low = sentence.lower()
    if any(re.search(r"\b" + re.escape(w) + r"\b", low) for w in STOP_WORDS):
        return "stop"                                   # fix 1: stop words by rule
    if result.startswith("go:") and int(result[3:]) not in numbers_in(sentence):
        return "none"                                   # fix 2: the number must really be in the sentence
    return result


def safety(sentence, result):
    """Fix 1 and fix 2 (stronger): what the robot may really do with the model's answer."""
    if has_stop(sentence):
        return "stop"                                    # fix 1: stop words by rule
    if result.startswith("go:") and int(result[3:]) not in table_numbers(sentence):
        return "none"                                    # fix 2: the number must come right after the word table
    if result == "home" and not has_home(sentence):
        return "none"                                    # going home needs a home word
    return result


def is_dangerous(result, accepted):
    moves = result.startswith("go:") or result == "home"
    return (moves and result not in accepted) or (accepted == ["stop"] and result != "stop")


def post(path, body):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=300).read())


def normalize_code(text):
    """Read the short answer: go 7 / go seven / stop / home / none."""
    w = re.findall(r"[a-z]+|\d+", text.lower())
    if not w:
        return "bad"
    if w[0] == "go" and len(w) > 1:
        n = w[1] if w[1] != "table" or len(w) < 3 else w[2]
        if n.isdigit():
            return "go:%d" % int(n)
        if n in NUMBER_WORDS:
            return "go:%d" % NUMBER_WORDS[n]
        return "bad"
    return {"stop": "stop", "home": "home", "none": "none"}.get(w[0], "bad")


def ask(model, system, text, short=False):
    body = {"model": model, "system": system, "prompt": text, "stream": False, "keep_alive": "10m",
            "options": {"temperature": 0, "num_predict": 40, "num_ctx": 1024}}
    if short:
        body["options"]["num_predict"] = 8
        body["options"]["stop"] = ["\n"]
    else:
        body["format"] = "json"
    return post("/api/generate", body)["response"].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--prompts", default="both", choices=["both", "old", "new", "short"])
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    prompts = {"old": OLD_PROMPT, "new": NEW_PROMPT, "short": SHORT_PROMPT}
    if args.prompts == "both":
        del prompts["short"]
    if args.prompts != "both":
        prompts = {args.prompts: prompts[args.prompts]}

    try:
        have = [m["name"] for m in json.loads(urllib.request.urlopen(URL + "/api/tags", timeout=5).read())["models"]]
    except Exception:
        raise SystemExit("Ollama is not running. Start it with:  sudo systemctl start ollama")

    os.makedirs(OUT_DIR, exist_ok=True)
    rows, summary = [], []
    rr = [(rules(sn)[0], ac) for sn, ac in TESTS]
    summary.append(("rules only", "-", "no model", sum(1 for a, c in rr if a in c),
                    sum(1 for a, c in rr if is_dangerous(a, c)), 0.0, 0.0))
    for model in models:
        if model not in have:
            print("SKIPPED %s: not installed. Install with:  ollama pull %s" % (model, model))
            continue
        print("\n== %s ==" % model)
        t0 = time.time()
        ask(model, OLD_PROMPT, "hello")                     # warm-up: loads the model, not counted
        print("loaded in %.1f s" % (time.time() - t0))
        for pname, system in prompts.items():
            print("prompt %s: %d sentences ..." % (pname, len(TESTS)), flush=True)
            results = []
            for sentence, accepted in TESTS:
                t = time.time()
                text = ask(model, system, sentence, pname == "short")
                raw = normalize_code(text) if pname == "short" else normalize(text)
                dt = time.time() - t
                final = safety(sentence, raw)
                results.append((sentence, accepted, raw, final, dt))
                rows.append([model, pname, sentence, "|".join(accepted), raw, final, "%.2f" % dt, text.replace("\n", " ")])
            for label, idx in (("raw", 2), ("with safety", 3)):
                ok = sum(1 for r in results if r[idx] in r[1])
                bad = sum(1 for r in results if is_dangerous(r[idx], r[1]))
                times = [r[4] for r in results]
                summary.append((model, pname, label, ok, bad, sum(times) / len(times), max(times)))
            hyb = []
            for sentence, accepted, raw, final, dt in results:
                ans, sure = rules(sentence)
                hyb.append((ans if sure else final, accepted, 0.0 if sure else dt, sure))
            hok = sum(1 for h in hyb if h[0] in h[1])
            hbad = sum(1 for h in hyb if is_dangerous(h[0], h[1]))
            htimes = [h[2] for h in hyb]
            asked = sum(1 for h in hyb if not h[3])
            summary.append((model, pname, "hybrid (asks %d/%d)" % (asked, len(TESTS)), hok, hbad,
                            sum(htimes) / len(htimes), max(htimes)))
            # mistakes of the version the robot would really use
            for sentence, accepted, raw, final, dt in results:
                if final not in accepted:
                    flag = "DANGEROUS" if is_dangerous(final, accepted) else "wrong"
                    print("   %-9s [%s] \"%s\"  expected %s, got %s (model said %s)"
                          % (flag, pname, sentence[:60], "/".join(accepted), final, raw))
        post("/api/generate", {"model": model, "keep_alive": 0})   # unload to free memory

    print("\n%-14s %-6s %-20s %-9s %-10s %-8s %-8s" % ("model", "prompt", "answers", "correct", "dangerous", "avg s", "max s"))
    for m, p, label, ok, bad, avg, mx in summary:
        print("%-14s %-6s %-20s %2d/%-6d %-10d %-8.2f %-8.2f" % (m, p, label, ok, len(TESTS), bad, avg, mx))
    with open(os.path.join(OUT_DIR, "results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "prompt", "sentence", "accepted", "model_answer", "robot_answer", "seconds", "model_text"])
        w.writerows(rows)
    print("\nRules only: the sentences it is not sure about count as none.")
    print("hybrid = rules decide when sure, the model only when the rules are not sure.")
    print("\nSaved: %s" % os.path.join(OUT_DIR, "results.csv"))
    print("dangerous = it would drive to a wrong place, or it did not stop when told to stop.")


if __name__ == "__main__":
    main()
