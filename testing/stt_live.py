#!/usr/bin/env python3
"""Live speech test: speak, and see the text, the clock time and the seconds it took.

Run with the voice environment on:
    source ~/voice_env/bin/activate
    python3 ~/servebot_ws/testing/stt_live.py                  # accurate: base.en + hint + filter
    python3 ~/servebot_ws/testing/stt_live.py --preset fast    # fast: tiny.en, no hint, filter
    python3 ~/servebot_ws/testing/stt_live.py --model small.en --hint none
    python3 ~/servebot_ws/testing/stt_live.py --no-vad         # to see the noise problem again

Every sentence is also appended to ~/stt_set/live_log.tsv. Ctrl+C stops it.
To change the defaults for good, edit PRESETS and the settings below.
"""
import argparse
import collections
import os
import queue
import subprocess
import sys
import threading
import time

import numpy as np

# ---------------------------------------------------------------- settings
HINT = ('Commands for a waiter robot: stop, wait, go to the kitchen, go home, '
        'table one, table two, table three, table four, table five, table six, '
        'table seven, table eight, table nine, table ten.')
PRESETS = {
    'accurate': {'model': 'base.en', 'hint': HINT, 'vad': True},
    'fast':     {'model': 'tiny.en', 'hint': None, 'vad': True},
}
DEFAULT_PRESET = 'accurate'

DEVICE = 'plughw:0,0'
RATE = 16000
CHUNK = RATE // 5            # the microphone is read in 0.2 s pieces
END_QUIET = 1.0              # seconds of quiet that end a sentence
MAX_SECONDS = 15             # longest sentence
SETTLE_SECONDS = 4           # let the microphone settle when it starts
MIN_LEVEL = 0.008            # a sound quieter than this never starts a sentence
LOUDER_THAN_ROOM = 2         # a sound must be this many times louder than the room to start a sentence
KEEP_RATIO = 0.5             # once talking, anything above this share of that level keeps the sentence going
THREADS = 4
LOG = os.path.expanduser('~/stt_set/live_log.tsv')
# ------------------------------------------------------------------------


def transcribe(model, audio, hint, vad):
    audio = np.ascontiguousarray(audio, dtype=np.float32)     # the speech filter needs float32
    extra = {'vad_filter': True, 'max_new_tokens': 32} if vad else {}
    segs, _ = model.transcribe(audio, language='en', beam_size=1, temperature=0.0,
                               condition_on_previous_text=False, initial_prompt=hint, **extra)
    return ' '.join(s.text for s in segs).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preset', choices=sorted(PRESETS), default=DEFAULT_PRESET)
    ap.add_argument('--model', help='override the preset model, for example small.en')
    ap.add_argument('--hint', help='text, or "none" for no hint (overrides the preset)')
    ap.add_argument('--no-vad', action='store_true', help='turn the speech filter off')
    ap.add_argument('--end-quiet', type=float, default=END_QUIET)
    ap.add_argument('--threads', type=int, default=THREADS)
    args = ap.parse_args()

    cfg = dict(PRESETS[args.preset])
    if args.model:
        cfg['model'] = args.model
    if args.hint is not None:
        cfg['hint'] = None if args.hint.lower() == 'none' else args.hint
    if args.no_vad:
        cfg['vad'] = False
    end_chunks = max(1, round(args.end_quiet * RATE / CHUNK))
    max_chunks = MAX_SECONDS * RATE // CHUNK
    settle_chunks = SETTLE_SECONDS * RATE // CHUNK

    print('Settings: model %s | hint %s | speech filter %s | sentence ends after %.1f s of quiet'
          % (cfg['model'], 'on' if cfg['hint'] else 'off', 'on' if cfg['vad'] else 'off',
             end_chunks * CHUNK / RATE))
    from faster_whisper import WhisperModel
    t = time.time()
    model = WhisperModel(cfg['model'], device='cpu', compute_type='int8', cpu_threads=args.threads)
    quiet_audio = np.zeros(RATE, dtype=np.float32)
    transcribe(model, quiet_audio + 0.001, None, False)       # warm-up
    if cfg['vad']:
        transcribe(model, quiet_audio, None, True)            # loads the speech filter
    print('Model ready in %.1f s.' % (time.time() - t))

    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    if not os.path.exists(LOG):
        with open(LOG, 'w') as f:
            f.write('time\tmodel\thint\tfilter\tsound_s\ttranscribe_s\ttext\n')

    p = subprocess.Popen(['arecord', '-D', DEVICE, '-c', '2', '-r', str(RATE),
                          '-f', 'S32_LE', '-t', 'raw', '-q'], stdout=subprocess.PIPE)
    chunks = queue.Queue()

    def reader():
        # always listening, never blocked by Whisper
        while True:
            raw = p.stdout.read(CHUNK * 8)            # 2 channels x 4 bytes
            if len(raw) < CHUNK * 8:
                chunks.put(None)
                return
            a = np.frombuffer(raw, dtype=np.int32)[0::2].astype(np.float32) / np.float32(2 ** 31)
            chunks.put((a - a.mean()).astype(np.float32))

    threading.Thread(target=reader, daemon=True).start()

    def level(c):
        return float(np.sqrt(np.mean(c ** 2)))

    def handle(buf, peak, trigger):
        sound = len(buf) * CHUNK / RATE
        a = np.concatenate(buf)
        a = (a / max(float(abs(a).max()), 1e-6) * 0.5).astype(np.float32)
        t0 = time.time()
        text = transcribe(model, a, cfg['hint'], cfg['vad'])
        dt = time.time() - t0
        stamp = time.strftime('%H:%M:%S')
        ready = args.end_quiet + dt
        if text:
            print('[%s] "%s"\n           sound %.1f s | transcribe %.2f s | text ready %.1f s after you stopped'
                  ' | loudest %.3f, trigger %.3f' % (stamp, text, sound, dt, ready, peak, trigger))
        else:
            print('[%s] (a sound, but no speech found)   sound %.1f s | %.2f s | loudest %.3f, trigger %.3f'
                  % (stamp, sound, dt, peak, trigger))
        with open(LOG, 'a') as f:
            f.write('%s\t%s\t%s\t%s\t%.1f\t%.2f\t%s\n' % (
                stamp, cfg['model'], 'on' if cfg['hint'] else 'off',
                'on' if cfg['vad'] else 'off', sound, dt, text))

    try:
        print('Settling the microphone for %d seconds, stay quiet ...' % SETTLE_SECONDS)
        recent = collections.deque(maxlen=25)         # levels of the last 5 s
        for _ in range(settle_chunks):
            c = chunks.get()
            if c is None:
                sys.exit('The microphone stream stopped. Is another program using it?')
            recent.append(level(c))                   # the quiet room sets the starting level
        pre = collections.deque(maxlen=2)             # the 0.4 s before the first loud piece
        buf, quiet, talking = [], 0, False
        peak, trigger = 0.0, 0.0
        print('READY. Speak now! (Ctrl+C to stop)')
        while True:
            c = chunks.get()
            if c is None:
                print('The microphone stream stopped.')
                break
            lv = level(c)
            floor = min(recent) if len(recent) >= 10 else 0.01
            threshold = max(floor * LOUDER_THAN_ROOM, MIN_LEVEL)
            if lv > (threshold * KEEP_RATIO if talking else threshold):
                if not talking:
                    buf = list(pre)
                    peak, trigger = 0.0, threshold
                peak = max(peak, lv)
                talking, quiet = True, 0
            elif talking:
                quiet += 1
            if talking:
                buf.append(c)
                if quiet >= end_chunks or len(buf) > max_chunks:
                    handle(buf, peak, trigger)
                    buf, quiet, talking = [], 0, False
                    pre.clear()
            else:
                recent.append(lv)                     # learn the room level only when nobody talks
            pre.append(c)
    except KeyboardInterrupt:
        print('\nStopped. Log: %s' % LOG)
    finally:
        p.terminate()


if __name__ == '__main__':
    main()
