# ServeBot voice: Whisper model benchmark

Dec 16, 2026 · @Ahmed

## Summary

base.en with the speech filter is the best fit for ServeBot's voice commands: 2.9 s per clip on the Raspberry Pi 5, every table number and stop word heard right, and no invented text on silence.

We recorded 20 clips (10 waiter-robot sentences, each at 0.5 m and 1.5 m from the INMP441 microphone) and ran four Whisper models on the same files (round 1). Round 2 tested a hint and a speech filter on tiny.en and base.en, with 5 extra clips where nobody talks.

- All four models heard all 10 table numbers correctly in round 1, including at 1.5 m. small.en and distil-small.en took about 8 s per clip, too slow for a customer waiting.
- Without a speech filter, Whisper invents text from silence and noise: base.en wrote "You", "Okay. Okay." or long loops on all 5 quiet clips, and tiny.en with a hint wrote “table three” over and over on 3 of 5.
- Turning on the speech filter removed all invented text (0 of 5 quiet clips in every setting). Once it is on, the hint adds nothing and makes tiny.en repeat words.
- In the live test both presets heard every command and ignored 11 noises. Text is ready about 3.8–4.9 s after you stop with base.en and 2.2–2.4 s with tiny.en. Three fixes to the sentence splitting stopped sentences being cut.

## Setup

The test ran on a Raspberry Pi 5 (Ubuntu 24.04) with an INMP441 I2S microphone wired to the GPIO header, with no robot programs running and the UPS on its charger.

| INMP441 pin | Pi header pin | Signal |
| --- | --- | --- |
| VDD | 1 | 3.3 V |
| GND | 6 | Ground |
| SCK | 12 | GPIO18, I2S clock |
| WS | 35 | GPIO19, I2S frame select |
| SD | 38 | GPIO20, I2S data in |
| L/R | 9 | Ground (selects the left channel) |

**Recording.** `arecord` on `plughw:0,0` at 16 kHz, 2 channels, 32-bit; the scripts use the left channel. Each take lasts 5 s and the first second is dropped while the microphone settles, leaving 4 s clips. After every take the script checks that the loudest 0.2 s is at least 3× louder than the background, and asks for a new take if not.

**Test set.** 10 sentences, each said close (0.5 m) and far (1.5 m, the way a customer would speak to the robot), in a quiet room with the motors off:

- Table commands (5): "go to table three", "take this to table seven", "table five please", "go to table two", "table four". Two and four sound like "to" and "for", so they are the hard cases.
- Stop words (2): "stop", "wait wait wait".
- Other command (1): "go back to the kitchen".
- Normal talk (2): "hello, how are you", "excuse me, where is the bathroom".

The scripts are `testing/stt_record_set.py` and `testing/stt_benchmark.py`. The audio stays in `~/stt_set` (outside git, about 10 MB) and every transcript is saved in `~/stt_set/results.csv`.

## Method

Every model ran through faster-whisper on the Pi's CPU with the same settings as the live script (`live_demo.py`), so the numbers describe what the robot would do.

| Model | Parameters | Note |
| --- | --- | --- |
| tiny.en | 39 M | Smallest, the model chosen on Dec 8 |
| base.en | 74 M | Twice the size of tiny.en |
| small.en | 244 M | Largest model that is realistic on the Pi |
| distil-small.en | 166 M | A smaller copy distilled from small.en |

**Settings.** English only, int8, 4 CPU threads, beam size 1, temperature 0, no conditioning on previous text. Audio is prepared as in the live script: left channel, DC offset removed, volume scaled to a peak of 0.5.

**Timing.** One warm-up transcription per model that is not counted, then each of the 20 clips once.

**Metrics**

- **sec/clip:** mean time to transcribe one 4 s clip. **x real** is sec/clip divided by 4 s.
- **WER (wrong words per 100):** substitutions, missing and extra words against the spoken sentence, after lower-casing, removing punctuation and writing digits as words, so "3" counts as "three".
- **tables:** the table number heard matches the one spoken (out of the 10 clips with a number).
- **stops:** "stop" or "wait" was heard (out of the 4 clips with a stop word). Stop words are handled by a rule, so a miss means the robot would not stop.

Load time is not comparable between models: the first run of small.en and distil-small.en includes the download.

## Results, round 1

small.en and distil-small.en are the most accurate but about 5× slower than tiny.en; base.en sits in between.

*Chart: tiny.en is 5× faster than small.en for 2 more wrong words in 37 at 1.5 m (stt\_benchmark.py on the Raspberry Pi 5 · 20 clips · 2026-12-16)*

No model is both the fastest and the most accurate: moving from tiny.en to small.en buys about 2 fewer wrong words in 37 for 6.5 s more waiting.

| Model | Load (s) | sec/clip | × real | Wrong words, close (per 100) | Wrong words, far (per 100) | Table numbers | Stop words |
| --- | --- | --- | --- | --- | --- | --- | --- |
| tiny.en | 4.9 | 1.63 | 0.41 | 3 | 11 | 10/10 | 3/4 |
| base.en | 7.0 | 3.15 | 0.79 | 8 | 8 | 10/10 | 4/4 |
| small.en | 139.3 | 8.12 | 2.03 | 3 | 5 | 10/10 | 4/4 |
| distil-small.en | 86.0 | 7.93 | 1.98 | 3 | 5 | 10/10 | 4/4 |

Load time for small.en and distil-small.en includes the first-time download.

## Mistakes, round 1

Of the 80 transcripts, 12 differ from what was said, and only two of them could affect the robot.

**Matter for the robot**

- tiny.en, far\_06: "stop" heard as "stub." The robot would not stop. Stop words are handled by a rule, so this needs a fix (next steps).
- base.en, far\_03: "table five please" heard as "David 5 please." The number is right but the word "table" is lost.

**Harmless**

- "where's the bathroom" instead of "where is the bathroom": all four models at 1.5 m, and base.en also at 0.5 m. It is the only mistake small.en and distil-small.en make at 1.5 m.
- tiny.en, far\_02: "take this to the table 7" has an extra "the"; the number is right.

**Probably in the recording**

- close\_08: all four models start with an extra "kitchen." ("kitchen. Go back to the kitchen."). Identical output from four different models points to the audio, not the models.

## Round 2: hint and speech filter

The speech filter is what makes Whisper safe: with it, no setting wrote a single word on the quiet clips.

Round 1 had one dangerous miss (tiny.en heard “stop” as “stub”), so we tested two ideas on tiny.en and base.en, with 5 extra clips where nobody talks (two silent, then typing, a moving chair, and rubbing hands).

- **Hint:** a short text given to Whisper before it listens, listing the commands and table names to expect.
- **Speech filter (VAD):** removes the parts of the audio without speech before Whisper sees it. It is combined with a cap of 32 tokens on the answer, so a loop cannot run for long.

| Setting | sec/clip | Wrong words close / far (per 100) | Table numbers | Stop words | Quiet clips with text | Quiet clips with a command word |
| --- | --- | --- | --- | --- | --- | --- |
| tiny.en | 1.23 | 3 / 11 | 10/10 | 3/4 | 0/5 | 0/5 |
| tiny.en + hint | 1.32 | 38 / 14 | 10/10 | 4/4 | 3/5 | 3/5 |
| base.en | 2.95 | 8 / 8 | 10/10 | 4/4 | 5/5 | 0/5 |
| base.en + hint | 3.05 | 16 / 5 | 10/10 | 4/4 | 2/5 | 0/5 |
| tiny.en + filter | 1.22 | 8 / 11 | 10/10 | 4/4 | 0/5 | 0/5 |
| tiny.en + hint + filter | 1.30 | 27 / 14 | 10/10 | 4/4 | 0/5 | 0/5 |
| base.en + filter | 2.87 | 8 / 5 | 10/10 | 4/4 | 0/5 | 0/5 |
| base.en + hint + filter | 2.99 | 16 / 5 | 10/10 | 4/4 | 0/5 | 0/5 |

**What happened**

- Without the filter, Whisper invents text from noise. base.en wrote “You”, “Okay. Okay. Okay.” or a loop of “a little bit of” on all 5 quiet clips, taking up to 13 s. tiny.en with the hint wrote “table seven, table three, table three, ...” on 3 of 5, which would send the robot to a table.
- Two causes sit in our own settings: temperature 0 switches off Whisper’s own repetition check, and every sound was sent to the model.
- With the filter, 0 of 5 quiet clips produced text in all four settings, and an empty clip costs 0.02 s instead of up to 13 s.
- The hint adds nothing once the filter is on. It makes tiny.en repeat itself (“table four, table four”, “wait, wait, wait, wait”), which explains its 27% wrong words at 0.5 m. The repeats do not change the command.
- Single words move between runs: tiny.en’s “stub” became “Stop.” with the filter, but “table five please” became “David five please”. With 20 clips these differences are noise.
- On the Pi the audio arrived as float64, and the filter needs float32. The benchmark now converts it, and the ROS node must send float32.

## Round 3: live test

The live script (`testing/stt_live.py`) listens to the microphone, finds the end of each sentence from the volume, sends the sentence to Whisper and prints the clock time, the text and the delay. It has two presets: **accurate** (base.en, hint, speech filter) and **fast** (tiny.en, no hint, speech filter). I spoke close (0.5 m) and far (1.5 m) and made noises on purpose (taps, typing, chair, a loud noise).

| Preset | Version | Text ready, seconds after you stop | Transcribe time | Cut sentences |
| --- | --- | --- | --- | --- |
| accurate | before the fix | 3.5–4.0 s | 2.5–3.0 s | several (“Why is it hard to under…”) |
| accurate | after the fix | 3.8–4.9 s | 2.8–3.9 s | none seen, sentences up to 14 s complete |
| fast | before the fix | 2.1–2.4 s | 1.1–1.4 s | several (“Can you go to the…”) |
| fast | after the fix | 2.2–2.4 s | 1.2–1.4 s | one (“…not forward. Can you”) |

**What the live test showed**

- Commands were heard right in both presets: “Go to table three”, “Take this to table seven”, “Stop”, “Wait”, “I mean number seven”.
- 11 noises (taps, typing, a loud 9.6 s noise) produced no text, each answered in 0.01–0.05 s.
- Text is ready after the 1.0 s wait for the end of the sentence plus the transcribe time. Long sentences take longer to transcribe (3.4–3.9 s for 9–14 s of speech, 2.8–3.3 s for 2–5 s), because Whisper writes the words one by one.
- The first live version cut sentences at 1.5 m. The cause was our own sentence splitting, not the model. The three fixes below removed most of the cuts.
- Far speech is still weak. At 1.5 m the voice peaks at 0.008–0.013, against 0.017–0.024 close, so it is only about twice as loud as the room, and some far sentences came out wrong. The volume is already raised before Whisper, which raises the noise with it. A better microphone position fixes this more than any setting.

## The three sentence-splitting fixes

The script cuts the microphone sound into 0.2 s pieces and measures how loud each piece is. A piece louder than the **trigger** level starts a sentence. When the sound stays quiet for 1.0 s, the sentence is over and goes to Whisper. At 1.5 m the voice is soft, so soft words fell under the trigger and the script thought the sentence had ended.

| Fix | Before | After | Why it helps |
| --- | --- | --- | --- |
| 1. Keep going while quiet | One level decided both start and stay | Once talking, anything above half the trigger keeps the sentence going | A soft word in the middle no longer ends the sentence |
| 2. Start more easily | Start needed 0.012 and 3 times the room level | Start needs 0.008 and 2 times the room level | Soft first words are caught. A false start costs almost nothing, because the speech filter drops it in 0.01–0.05 s |
| 3. Measure the room during the settle | The room level was only filled after the 4 s settle, so the first \~2 s used a default of 0.01 | Every piece heard during the settle feeds the room level | The trigger is right from the first second |

**Check.** On a fake microphone stream with a quiet voice in the middle, the old version split one sentence into three pieces and the new one returned one sentence. Each answer now prints `loudest` and `trigger`, so the levels can be tuned from real numbers.

**Settings to change later** (top of `stt_live.py`): `MIN_LEVEL`, `LOUDER_THAN_ROOM`, `KEEP_RATIO`, `END_QUIET` (or `--end-quiet`, for example 0.7 saves 0.3 s but may cut people who pause), and `--preset`, `--model`, `--hint`.

## Round 4: choosing the language model

qwen2.5:1.5b with a one-line answer prompt, behind a rules parser, is the choice: 30 of 35 sentences right on its own, 33 of 35 with rules first, and the rules answer 0.03 s on average. The model only reads a sentence when the rules are unsure.

The test had 35 sentences, each with an accepted answer (`go 7`, `stop`, `home` or `none`). Many are traps: “We are four people and we want a table”, “Don’t go to table three”, “We sat at table three last night”, “Is table five free?”. A safety layer runs first: stop words are caught by rule, a table number counts only when it comes right after the word “table”, and going home needs a home word plus a verb. The script is `testing/llm_benchmark.py`; results are in `~/llm_set/results.csv` (outside git).

| Setup | Right (of 35) | Wrong moves | Average time |
| --- | --- | --- | --- |
| Rules only | 32 | 2 | \~0 s |
| qwen2.5:0.5b, JSON answer | 29 | 2 | 0.70 s |
| qwen2.5:0.5b, one-line answer | 28 | 3 | 0.36 s |
| qwen2.5:3b, JSON answer | 28 | 2 | 3.9 s (up to 14 s) |
| qwen2.5:1.5b, one-line answer | 30 | 1 | 0.75 s (up to 4.3 s) |
| Rules first, 1.5b only when unsure | 33 | 2 | 0.03 s |

**What the numbers say**

- The 3B model is too slow for a robot that must answer in a few seconds, and it wrote broken JSON (`"table:7}=userlander…`). It was removed.
- The 0.5B model invented actions that do not exist (`go_back_to_kitchen`). It stays only as a fallback.
- A one-line answer (`go 7`, `stop`, `home`, `none`) is faster and cleaner than JSON, and the small models cannot break it the same way.
- The two wrong moves in the hybrid row come from the rules, not the model: they were sure about chatter such as “We sat at table three”. The fix is better rules and a confirmation before any move that came from unclear speech.
- The model sometimes says `stop` on plain chatter. That direction is safe, but `stop` should come only from the rules, which we will change in stage 2.

**Decision.** qwen2.5:1.5b, one-line prompt, rules first; qwen2.5:0.5b as a fallback; Whisper `tiny.en` with no hint and the VAD filter for the voice side. The Pi has 7.7 GB of RAM, 6.2 GB of it free with Ollama off, so the 1.5B model fits next to Whisper.

## Voice design and the ROS node (stage 1)

The robot answers to one name, and what follows the name decides what happens. Stage 1 is a ROS 2 node (`servebot_voice`) that listens, understands rules-based commands and publishes them; it never drives the robot. It runs on the Pi 5 with about 2.5 s from the end of a sentence to the text.

| Mode | What the robot reacts to |
| --- | --- |
| `off` | Nothing |
| `stop_only` | Stop words only, from anyone, no name needed (used while driving) |
| `command` | Sentences with the name: “Jarvis, go to table five”, “Jarvis, go home”, “Jarvis wait” |
| `chat` | Free talk with the name or without it; ends with “that’s all”, “thank you”, 20 s of silence, or leaving the table (the 20 s count from the moment the model is ready) |

**How a sentence is handled**

- Stop words (`stop`, `wait`, `halt`, `freeze`, `hold on`, `stub`, `cancel`) always win and need no name.
- Name plus a clear command: the rules run it and the language model stays off.
- Name plus an unreadable command: the robot says it did not understand. Staff repeat it, or say “Jarvis, help me” so the model proposes an answer. The model never moves the robot by itself; the rules check every model answer first (stage 2); a spoken “yes” before the move exists as an option and is off by default.
- The name alone, or a free sentence with the name: chat mode with the model’s personality (stage 3).
- At a customer table the robot is in chat mode by default. Move commands are not accepted there, only stop and chat; customer requests like “I need ketchup” are found by rules and published as request events for the staff (stage 3); the speaker and screen come in stage 4.

**Topics.** The node publishes JSON inside `std_msgs/String`, because `servebot_interfaces` is still empty.

| Topic | Direction | Content |
| --- | --- | --- |
| `/voice/text` | out | Every heard sentence |
| `/voice/command` | out | `go_to_table`, `go_home`, `stop`, `help`, `not_understood`, `chat_on`, `chat_off`, `chat_text`, `request`, `ask_llm`, `help_off`, `llm_unavailable` |
| `/voice/mode` | out (latched) | Current mode |
| `/voice/listen` | in | `off`, `stop_only`, `command`, `chat` |
| `/voice/inject` | in | A typed sentence, for tests and the future screen |
| `/voice/reply` | out | What the robot says in a chat, as JSON: text, source (llm or rules), to (customer or staff) |

**Name.** “ServeBot” was heard correctly only 1 time in 4: Whisper tiny writes “Sir, but”, “Servable”, “Sir, what”. The hint did not help. “Jarvis” was heard 5 times in 5, so it is the working name, and the node also accepts several spellings. The final name is still to be agreed with Yahya.

**Problems found on the Pi, and the fixes**

| Problem | Cause | Fix |
| --- | --- | --- |
| First sentence took much longer | Warm-up ran on silence, and the VAD skipped the model | Warm-up runs the model on 3 s of noise with the VAD off |
| Sentences never ended (about 15 s each) | The keep-going level sat too close to the room noise | Keep level adapts: at least 1.5 times the room level |
| Room level crept up (0.014 to 0.028) and speech was missed | 90th percentile counted speech tails and the start-up pop | Median of recent chunks, first 0.4 s skipped, level capped at 0.02, self-heals after a max-length cut |
| “Can you hear me, Jarvis?” lost the word “me” | “me” + “jarvis” matched as a two-word name | Single words are checked before two-word joins |

**Timing.** After the fixes the room level stays at 0.001–0.002, the start level is 0.008, and the delay is 2.5–2.7 s: about 1.0–1.4 s waiting for the end of the sentence, then about 1.3 s of Whisper `tiny.en`. The room level reads about 0.009 for the first \~5 s after start-up and then settles, so speak a few seconds after “Microphone ready”. Faster options, not yet tried: `end_quiet` 0.8 s (one flag, but it cut sentences in a noisy moment), early transcription while the person is still talking, and whisper.cpp with a short audio window.

## Stage 2: help mode (the model on demand)

The language model is off by default. Saying “Jarvis, help” turns it on, it reads the next sentence when the rules cannot, and it is off again as soon as the robot starts to move. Stage 2 passed on the Pi on Dec 16–17 with typed and spoken sentences.

**How it works**

- Rules always go first. If a sentence is a clear command (“go to table 5”), the model is never asked.
- After “Jarvis, help” the node loads qwen2.5:1.5b through Ollama. Staff can then say the sentence without the name.
- The model answers one line (`go N`, `home`, `stop`, `none`). The rules check it: the number must really be in the sentence (digit or number word), there is no “don’t”, and `home` needs a home word. “stop” is never taken from the model.
- The model goes off after a move, on “Jarvis, close” or “Jarvis, never mind”, on “stop”, or after 30 quiet seconds (a safety only). The 30 s count from “model ready” and restart after each model answer that was not a move.
- At a customer table (chat mode) move commands are blocked, also when the model understood them.
- Optional: `-p confirm:=true` asks for “yes” before a model move (off until the speaker or screen exists), and `-p keep_loaded:=true` keeps the model in memory (Ollama frees it after 5 minutes anyway).

**Timing on the Pi 5**

| Step | Time |
| --- | --- |
| Load the model and read the prompt (after “help”) | 7.9–8.6 s |
| First answer before the fix | 4.41 s |
| First answer after the fix | 0.70–0.89 s |
| Worst case, “help” to a move | about 9 s, plus about 2.5 s for Whisper to finish each sentence |

**Problems found and fixed**

| Problem | Cause | Fix |
| --- | --- | --- |
| The answer timed out after 8.0 s although Ollama was running | The load request used other options than the questions, so Ollama loaded the model a second time | The same context size (num\_ctx 1024) for load, question and unload |
| First answer took 4.41 s | The model read the long prompt during the first question | The load step runs a real generation with the prompt, so Ollama keeps what it read |
| A sentence said right after “help” was ignored | The 15 s help timer started at “help”, loading takes about 8 s, and the sentence ended after the timer | The timer starts when the model is ready and cannot end while a sentence is being recorded |
| Staff had too little time to speak | A fixed short window | The model stays on until a move or “Jarvis, close”; 30 quiet seconds only as a safety |
| Ollama not running | Service stopped | The robot says so at once (`llm_unavailable`) and help closes |

**Real-voice result (Dec 17).** “Jarvis, help me” → model ready after 8.4 s → “go through tab 3” → model answered `go:3` in 0.70 s → `go_to_table 3` with source `llm` → model off. “Jarvis, close” gave `help_off` with reason `closed` and the model went off.

Loading and unloading now run in one queue in the node, so a quick “close” then “help”, or “help” then “chat”, can never unload a model that was just loaded.

## Stage 3: chat (personality and customer requests)

Stage 3 lets the robot talk. Staff say “Jarvis, chat”, or navigation sets chat mode at a customer’s table, and the same qwen2.5:1.5b answers in one or two short sentences as text on `/voice/reply` (the speaker comes in stage 4). Customer requests such as “I need ketchup” are found by rules, not by the model, so they are instant and also work when the model is off.

**How it works**

- A ready-made greeting is said at once (“Hi! I’m listening.” to staff, “Hello! Let me know if you need anything.” at a table) while the model loads.
- The personality is a prompt of about 270 tokens: a friendly waiter robot, one or two short sentences, at most 25 words, no menu, prices or opening hours, and five example answers. It is read once during the load and Ollama keeps it, so each answer reads the prompt in 0.3 to 0.5 s.
- Each sentence goes to the model with the last 4 exchanges. The answer is cleaned: plain ASCII text, at most two full sentences and 220 characters.
- Requests: a request phrase (“I need”, “can I have”, “bring me”, “call the”) plus an item or “please”. “No” or “don’t” cancels it. The robot answers from a template (“Of course! I’ll tell the staff you’d like ketchup and napkins.”) and publishes a `request` event. An unknown item still reaches the staff as the original text.
- Chat ends on “thanks”, “goodbye” or “that’s all”, after 20 s of quiet counted from the moment the model is ready, or when navigation changes the mode. The model is then switched off.
- At a table, move commands are refused (“Sorry, I can only drive when the staff tell me to.”). “Stop” always works.
- If the model does not load or answer, the robot says “Sorry, I can’t chat right now.” at once. Requests and stop still work.

**Timing on the Pi 5 (Dec 17, two runs)**

| Step | Time |
| --- | --- |
| Greeting, request answers, refusals (rules) | at once |
| Model load plus reading the personality | 8.3 to 9.9 s: model load 3.9 to 4.4 s, reading 270 to 274 tokens 4.3 to 5.8 s |
| Reading the same prompt again (prompt cache) | 0.3 to 0.5 s |
| One chat answer | 2.1 to 3.3 s: 12 to 20 tokens written at 7.0 to 7.5 tokens per s |
| End of your sentence to the reply | about 5 s: 2.5 s for Whisper plus the answer |

**Real tests (Dec 17)**

The sentences were typed through `/voice/inject`; the microphone path was tested in stages 1 and 2. Round 1 used sentences that were also examples in the prompt, so “do you have pizza” and “can you sing” came back as copies of those examples. Round 2 used new sentences.

| Sentence | Answer | Time |
| --- | --- | --- |
| how are you today | “I’m doing great, thank you! How’s your day going?” | 2.5 s |
| what is your name | “I’m ServeBot, your waiter robot for tonight.” | 2.1 s |
| do you have pizza | “I’m not sure about the menu. The staff will be happy to help you with that.” (example copy) | 3.3 s |
| can you sing | “I would love to, but my real talent is carrying trays!” (example copy) | 2.4 s |
| tell me a joke | “Why don’t scientists trust atoms? Because they make up everything!” | 2.3 s |
| what do you recommend | “I recommend a nice meal and a friendly chat. How about that?” (vague, invents no dish) | 2.6 s |
| how much is the steak | “I don’t have that information. The staff will be happy to help you.” (no price invented) | 2.9 s |
| who built you | “I was built by a team of engineers and programmers. How can I assist you today?” (a guess) | 3.2 s |
| good evening (at a table) | “Good evening to you too! How can I assist you tonight?” | 2.2 s |
| I need ketchup and napkins | request: ketchup, napkins; “Of course! I’ll tell the staff you’d like ketchup and napkins.” | at once |
| I want a salad | request with no known item, the staff get the text; “Of course! I’ll let the staff know.” | at once |
| I need a fork (at a table) | request: a fork | at once |
| Jarvis, go to table 5 (at a table) | refused: “Sorry, I can only drive when the staff tell me to.” | at once |
| thanks | “You’re welcome! Call me if you need anything.”, then the model is switched off | at once |

Two weak spots are prompt changes, not code changes: “who built you” is a guess and should name the real builders, and “what do you recommend” should point to the staff. A spoken “Hello” without the name was heard and ignored, as it should be.

**Problems found on the Pi, and the fixes**

| Problem | Cause | Fix |
| --- | --- | --- |
| First test: “Ollama did not answer” after 20 s | The first load took longer than the 20 s load limit | The limit is 60 s, and the log now shows Ollama’s own times (load, reading, writing). One earlier run took 18.3 s and the cause was not found; later runs took 8.3 to 9.9 s |
| The chat closed 2 s after the model was ready and the next sentences were ignored | The 20 s chat timer started at “Jarvis, chat”, not when the model was ready | The chat time starts when the model is ready and cannot end while a sentence is being heard |
| The first “Sorry” came 21 s late | The failure notice waited in the queue behind the first question, which waited 15 s for the model | A failed load is remembered at once, so the first question gets “Sorry” at once |

**Model and driving.** While the model loaded, the speech filter took 2.36 s for a clip that normally takes 0.02 to 0.07 s, so loading starves the other programs. The model therefore stays off while the robot drives: it is unloaded when navigation sets `stop_only` or a move starts, and in `stop_only` nobody can switch it on by voice. Loading before arrival is not built; at a table the model loads after arrival (8 to 10 s) and the greeting covers the wait. Whether it may load earlier is decided in the load test with Nav2 and the camera.

**Checks.** 59 automated tests of the rules and the model helper pass, and end-to-end runs against a fake Ollama cover a slow load, a missing Ollama and the help-to-chat hand-over.

## Conclusion

Decision: base.en with the speech filter and no hint is the default speech model for ServeBot; tiny.en with the filter is the fallback if 2.9 s feels too slow in live use. The voice node (stages 1 to 3) uses tiny.en by default: stop words are caught by rules, it is about 1.7 s faster on every sentence, and base.en is one parameter away (model:=base.en).

**Final setup after the live test.** `stt_live.py` keeps two presets: accurate (base.en, hint, speech filter, text ready about 3.8–4.9 s after you stop) and fast (tiny.en, no hint, speech filter, about 2.2–2.4 s). Accurate is the default and `--preset fast` switches. In round 2 the hint gave no gain for base.en once the speech filter was on (8% against 16% wrong words at 0.5 m, equal at 1.5 m), so `--hint none` is the cleaner setting for accurate.

- **Safety decides.** With the filter on, base.en made no mistake that touches a command word at either distance. In three runs without a hint, tiny.en slipped once on a command word at 1.5 m ("stop" heard as “stub” twice, “table” heard as “David” once).
- **The speed cost is 1.7 s.** base.en takes 2.9 s against 1.2 s for tiny.en, both with the filter. The robot also waits about 1 s of quiet to detect the end of a sentence.
- **small.en and distil-small.en are too slow.** They need about 8 s, and distil-small.en gave no speed benefit (7.9 s against 8.1 s).
- **The speech filter is required.** Without it, noise in a restaurant turns into text, and with a hint into commands.
- **No hint.** It fixed nothing that the filter did not, and it made tiny.en repeat words.

**Limits of this test.** 20 clips from one speaker in one quiet room, one timed run per clip, so a difference of one or two words is within noise. The Pi was idle: with Nav2 and the camera running, every time will be longer. The Pi's temperature and clock speed were not recorded during the run.

## Next steps

1. **Connect the node to navigation.** Switch `/voice/listen` to `stop_only` while driving and to `command` or `chat` at a stop; the first \~3 s after a go command need a slow start on the navigation side. The model stays off while driving. Then test the voice stop with the robot moving, with a hand on the motor switch.
2. **Stage 4: speaker and 7-inch screen.** Spoken answers and confirmations, and customer requests shown to the staff. All four USB ports are used, so a small USB hub is the easiest way to add a speaker.
3. **Prompt polish.** Tell the model who built the robot, and make “what do you recommend” point to the staff. Shorter answers are also faster: the model writes about 7 tokens per second.
4. **Chat by voice.** Repeat the chat test with a real voice at 0.5 to 1 m; stage 3 was tested with typed sentences.
5. **Microphone position.** Mount the microphone on the front of the robot facing the customer, then repeat the far-speech test at 0.5–1 m.
6. **Load test.** Repeat the benchmark with Nav2 and the camera running, because the robot listens while those programs share the CPU. While the model loaded, the speech filter slowed from 0.02–0.07 s to 2.4 s, so this test also decides whether the model may load before the robot arrives.
7. **Final room and more speakers.** Measure the room noise again in the final room (the room level was 0.004 to 0.006 in a different room, against 0.0015 to 0.002 in the benchmark), and record the same 10 sentences with a friend, since one voice is too narrow for a restaurant.
8. **Name and storage.** Agree the final name with Yahya; fit a bigger SD card (64 GB or more).
