#!/usr/bin/env python3
"""ServeBot: which microphone hears which side? (two INMP441 on one I2S lane)

You stand (or turn the head) at each place, press Enter, wait for the 3-2-1, and say
"one two three four five" when you see SAY NOW. The script records 5 s of both microphones
and prints how loud each one heard you. Mic 1 = left channel, mic 2 = right channel.

Run it with the voice node stopped (only one program can use the microphone):
    source ~/voice_env/bin/activate
    cd ~/servebot_ws && python3 testing/mic_positions.py
Options:  --seconds 5   --device plughw:0,0   --places front,right,back,left,front
"""
import argparse
import math
import os
import subprocess
import sys
import tempfile
import time
import wave

import numpy as np

RATE = 16000
PIECE = 3200                      # 0.2 s, like the voice node
SKIP = 8000                       # the first 0.5 s: the mic starts with a pop


def read_wav(path):
    w = wave.open(path)
    raw = np.frombuffer(w.readframes(w.getnframes()), dtype='<i4')
    return raw.reshape(-1, 2).astype(np.float64) / 2 ** 31


def piece_levels(a):
    """Level (RMS) of every 0.2 s piece, per channel. The steady offset is removed per piece,
    exactly like the voice node does, so the numbers match its 'Room level'."""
    a = a[SKIP:]
    n = len(a) // PIECE
    x = a[:n * PIECE].reshape(n, PIECE, 2)
    x = x - x.mean(axis=1, keepdims=True)
    return np.sqrt((x ** 2).mean(axis=1))          # n x 2


def speech_level(lv, top=5):
    """How loud the voice was: the average of the 5 loudest pieces (about 1 s of speech)."""
    return float(np.sort(lv, axis=0)[-top:].mean(axis=0)[0]), float(np.sort(lv, axis=0)[-top:].mean(axis=0)[1])


def quiet_level(lv):
    """The room: the middle piece."""
    m = np.median(lv, axis=0)
    return float(m[0]), float(m[1])


def db(a, b):
    return 20 * math.log10(max(a, 1e-9) / max(b, 1e-9))


def record(device, seconds, path):
    cmd = ['arecord', '-D', device, '-c', '2', '-r', str(RATE), '-f', 'S32_LE',
           '-d', str(seconds), '-q', path]
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=int, default=5)
    ap.add_argument('--device', default='plughw:0,0')
    ap.add_argument('--places', default='front,right,back,left,front')
    args = ap.parse_args()
    places = [p.strip() for p in args.places.split(',') if p.strip()]

    print(__doc__.split('Run it')[0])
    print('"front" = the side where mic 1 points. "right" = the right side of the head, seen from')
    print('behind. Sit about 0.5 m from the head. You can walk around it, or turn the head.\n')
    tmp = tempfile.mkdtemp()
    rows = []
    steps = [('QUIET', 'Do NOT speak. Stay still.')] + \
            [(p.upper(), 'Say "one two three four five" when you see SAY NOW.') for p in places]
    for i, (name, what) in enumerate(steps, 1):
        print('--- %d of %d: %s' % (i, len(steps), name))
        print('    ' + what)
        try:
            input('    Get in place, then press Enter ... ')
        except EOFError:
            sys.exit(1)
        for c in (3, 2, 1):
            print('    %d ...' % c, flush=True)
            time.sleep(1)
        print('    >>> %s  (%d s)' % ('STAY QUIET' if name == 'QUIET' else 'SAY NOW', args.seconds),
              flush=True)
        path = os.path.join(tmp, '%d.wav' % i)
        record(args.device, args.seconds, path)
        lv = piece_levels(read_wav(path))
        left, right = quiet_level(lv) if name == 'QUIET' else speech_level(lv)
        rows.append((name, left, right))
        print('    mic 1 (left) %.4f    mic 2 (right) %.4f\n' % (left, right))

    print('=' * 66)
    print('%-8s %12s %12s   %s' % ('place', 'mic 1 left', 'mic 2 right', 'who heard you better'))
    for name, left, right in rows:
        if name == 'QUIET':
            print('%-8s %12.4f %12.4f   (the room: the node calls this "Room level")' % (name, left, right))
        else:
            d = db(left, right)
            who = 'mic 1 louder by %.1f dB' % d if d > 1 else (
                'mic 2 louder by %.1f dB' % -d if d < -1 else 'about equal (%.1f dB)' % d)
            print('%-8s %12.4f %12.4f   %s' % (name, left, right, who))
    print('=' * 66)
    print('Rule of thumb: 6 dB = about twice as loud. Front and back should show a clear\n'
          'difference; the sides should be close to equal.')


if __name__ == '__main__':
    main()
