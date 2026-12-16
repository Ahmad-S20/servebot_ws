#!/usr/bin/env python3
"""Record 5 quiet clips (nobody talks) for the false-command check.

Run:   python3 ~/servebot_ws/testing/stt_record_quiet.py

Saves ~/stt_set/quiet_01.wav ... quiet_05.wav (4 s each).
Existing files are skipped. Only the Python standard library is needed.
"""
import os
import subprocess
import sys
import time
import wave

OUT = os.path.expanduser('~/stt_set')
DEVICE = 'plughw:0,0'
RATE = 16000
SECONDS = 4
SETTLE = 1

CLIPS = [
    'Stay completely quiet.',
    'Stay completely quiet.',
    'Make a typing sound on the keyboard (no talking).',
    'Move a chair or tap the table a few times (no talking).',
    'Put the fan or the motors near the mic if you can, or just rub your hands (no talking).',
]


def record(path):
    tmp = path + '.tmp'
    p = subprocess.Popen(['arecord', '-D', DEVICE, '-c', '2', '-r', str(RATE),
                          '-f', 'S32_LE', '-t', 'wav', '-d', str(SECONDS + SETTLE),
                          '-q', tmp])
    try:
        time.sleep(SETTLE)
        print('   >>> NOW <<<', flush=True)
        p.wait()
    finally:
        if p.poll() is None:
            p.terminate()
    if p.returncode != 0:
        if os.path.exists(tmp):
            os.remove(tmp)
        sys.exit('arecord failed. Is another program using the microphone?')
    with wave.open(tmp) as w:
        frames = w.readframes(w.getnframes())
    os.remove(tmp)
    cut = RATE * SETTLE * 2 * 4
    with wave.open(path, 'wb') as o:
        o.setnchannels(2)
        o.setsampwidth(4)
        o.setframerate(RATE)
        o.writeframes(frames[cut:])


def main():
    os.makedirs(OUT, exist_ok=True)
    try:
        for i, what in enumerate(CLIPS, 1):
            path = os.path.join(OUT, 'quiet_%02d.wav' % i)
            if os.path.exists(path):
                continue
            print('\nClip %d of %d: %s' % (i, len(CLIPS), what))
            input('  Enter to record... ')
            for n in (2, 1):
                print('   starting in %d...' % n, flush=True)
                time.sleep(1)
            record(path)
            print('   saved', os.path.basename(path))
    except (KeyboardInterrupt, EOFError):
        print('\nStopped. Run again to continue.')
        return
    print('\nDone. Quiet clips are in', OUT)


if __name__ == '__main__':
    main()
