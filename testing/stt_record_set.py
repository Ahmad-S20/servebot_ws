#!/usr/bin/env python3
"""Record the fixed speech test set (do this one time).

Run:   python3 ~/servebot_ws/testing/stt_record_set.py

Every sentence is recorded twice: close (0.5 m) and far (1.5 m).
Files go to ~/stt_set/ (outside git, they are big). The true text of every
file is written to ~/stt_set/truth.tsv. Every model is tested on these same files.
Files that already exist are skipped. Delete a file to record it again.
Only the Python standard library is needed.
"""
import array
import math
import os
import subprocess
import sys
import time
import wave

OUT = os.path.expanduser('~/stt_set')
DEVICE = 'plughw:0,0'
RATE = 16000
SECONDS = 4            # length of every saved file
SETTLE = 1             # the mic is noisy for the first second, we throw it away

SENTENCES = [
    'go to table three',
    'take this to table seven',
    'table five please',
    'go to table two',
    'table four',
    'stop',
    'wait wait wait',
    'go back to the kitchen',
    'hello, how are you',
    'excuse me, where is the bathroom',
]
GROUPS = [
    ('close', 'Stand or sit about 0.5 m from the microphone.', 1),
    ('far', 'Now move about 1.5 m away and speak the way you would to a waiter robot.', 3),
]


def record(path):
    """Record SETTLE+SECONDS, keep only the last SECONDS."""
    tmp = path + '.tmp'
    p = subprocess.Popen(['arecord', '-D', DEVICE, '-c', '2', '-r', str(RATE),
                          '-f', 'S32_LE', '-t', 'wav', '-d', str(SECONDS + SETTLE),
                          '-q', tmp])
    try:
        time.sleep(SETTLE)
        print('   >>> SPEAK NOW <<<', flush=True)
        p.wait()
    finally:
        if p.poll() is None:
            p.terminate()
    if p.returncode != 0:
        if os.path.exists(tmp):
            os.remove(tmp)
        sys.exit('arecord failed. Is another program using the microphone '
                 '(live_demo.py, live_stt.py)? Close it and run this again.')
    with wave.open(tmp) as w:
        frames = w.readframes(w.getnframes())
    os.remove(tmp)
    cut = RATE * SETTLE * 2 * 4          # frames x 2 channels x 4 bytes
    with wave.open(path, 'wb') as o:
        o.setnchannels(2)
        o.setsampwidth(4)
        o.setframerate(RATE)
        o.writeframes(frames[cut:])


def speech_ratio(path):
    """How many times louder is the loudest 0.2 s than the background?"""
    with wave.open(path) as w:
        raw = w.readframes(w.getnframes())
    a = array.array('i')
    a.frombytes(raw[:len(raw) // 4 * 4])
    left = a[0::2]                        # the scripts use the left channel
    if not left:
        return 1.0
    mean = sum(left) / len(left)
    step = RATE // 5
    levels = []
    for i in range(0, len(left) - step + 1, step):
        part = left[i:i + step]
        levels.append(math.sqrt(sum((x - mean) ** 2 for x in part) / len(part)))
    levels.sort()
    floor = max(levels[len(levels) // 10], 1.0)
    return levels[-1] / floor


def main():
    os.makedirs(OUT, exist_ok=True)
    items = []
    for name, _, _ in GROUPS:
        for i, text in enumerate(SENTENCES, 1):
            items.append((name, '%s_%02d.wav' % (name, i), text))
    with open(os.path.join(OUT, 'truth.tsv'), 'w') as f:
        for _, fn, text in items:
            f.write('%s\t%s\n' % (fn, text))

    bad = 0
    done = 0
    try:
        for name, hint, lead in GROUPS:
            todo = [it for it in items if it[0] == name]
            if all(os.path.exists(os.path.join(OUT, fn)) for _, fn, _ in todo):
                print('\n[%s] all files already exist, skipping.' % name)
                continue
            print('\n=== %s ===\n%s' % (name.upper(), hint))
            input('Press Enter when you are ready... ')
            for _, fn, text in todo:
                path = os.path.join(OUT, fn)
                if os.path.exists(path):
                    continue
                while True:
                    print('\nSay:  "%s"' % text)
                    input('  Enter to record... ')
                    for n in range(lead, 0, -1):
                        print('   starting in %d...' % n, flush=True)
                        time.sleep(1)
                    record(path)
                    r = speech_ratio(path)
                    if r >= 3:
                        print('   saved %s  (speech is %.0fx louder than the background: OK)' % (fn, r))
                        done += 1
                        break
                    bad += 1
                    print('   I hear almost no speech (only %.1fx). ' % r +
                          'Did you speak after the SPEAK NOW line?')
                    if input('   Record again? [Y/n] ').strip().lower() == 'n':
                        done += 1
                        break
                    os.remove(path)
    except (KeyboardInterrupt, EOFError):
        print('\nStopped. Files already recorded are kept. Run again to continue.')
        return

    print('\nDone. %d new files in %s' % (done, OUT))
    if bad >= 3:
        print('Several recordings were silent. Check the SD wire (pin 38) and that '
              'L/R (pin 9) is on ground, then delete the quiet files and run again.')


if __name__ == '__main__':
    main()
