#!/usr/bin/env python3
"""Compare Whisper models on the recorded test set (~/stt_set).

Run with the voice environment on:
    source ~/voice_env/bin/activate
    python3 ~/servebot_ws/testing/stt_benchmark.py
    python3 ~/servebot_ws/testing/stt_benchmark.py --models tiny.en base.en

For every model it prints: load time, seconds per clip, word error rate
(close and far), table numbers heard right, stop words heard right.
Every transcript is saved in ~/stt_set/results.csv.
"""
import argparse
import csv
import gc
import os
import re
import sys
import time
import wave

import numpy as np

SET = os.path.expanduser('~/stt_set')
CLIP_SECONDS = 4.0
DEFAULT_MODELS = ['tiny.en', 'base.en', 'small.en', 'distil-small.en']
NUMS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight',
        'nine', 'ten', 'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen',
        'sixteen', 'seventeen', 'eighteen', 'nineteen', 'twenty']
NUMSET = set(NUMS)


def load_audio(path):
    """Same steps as live_demo.py: left channel, remove DC, volume to 0.5."""
    with wave.open(path) as w:
        raw = w.readframes(w.getnframes())
    a = np.frombuffer(raw, dtype=np.int32)[0::2].astype(np.float32) / 2 ** 31
    a = a - a.mean()
    return a / max(abs(a).max(), 1e-6) * 0.5


def norm(text):
    """lower case, no punctuation, digits written as words (3 -> three)."""
    text = text.lower().replace('-', ' ')
    text = re.sub(r"[^a-z0-9' ]", ' ', text)
    out = []
    for w in text.split():
        out.append(NUMS[int(w)] if w.isdigit() and int(w) < len(NUMS) else w)
    return out


def word_errors(ref, hyp):
    """Number of wrong words (substitutions + missing + extra)."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def first_number(words):
    for w in words:
        if w in NUMSET:
            return w
    return None


def transcribe(model, audio):
    # the same settings as live_demo.py
    segs, _ = model.transcribe(audio, language='en', beam_size=1, temperature=0.0,
                               condition_on_previous_text=False)
    return ' '.join(s.text for s in segs).strip()


def run_model(name, clips, threads):
    from faster_whisper import WhisperModel
    t = time.time()
    model = WhisperModel(name, device='cpu', compute_type='int8', cpu_threads=threads)
    load = time.time() - t
    transcribe(model, clips[0]['audio'])          # warm-up, not counted
    rows = []
    for c in clips:
        t = time.time()
        heard = transcribe(model, c['audio'])
        rows.append({'model': name, 'file': c['file'], 'ref': c['ref'],
                     'heard': heard, 'seconds': time.time() - t})
        print('   %-12s %.2fs  %s' % (c['file'], rows[-1]['seconds'], heard), flush=True)
    del model
    gc.collect()
    return load, rows


def summarize(load, rows):
    s = {'load': load, 'sec': sum(r['seconds'] for r in rows) / len(rows)}
    for group in ('close', 'far'):
        part = [r for r in rows if r['file'].startswith(group)]
        errs = sum(word_errors(norm(r['ref']), norm(r['heard'])) for r in part)
        total = sum(len(norm(r['ref'])) for r in part)
        s['wer_' + group] = 100.0 * errs / max(total, 1)
    tables = [r for r in rows if first_number(norm(r['ref']))]
    s['tables'] = (sum(first_number(norm(r['heard'])) == first_number(norm(r['ref']))
                       for r in tables), len(tables))
    stops = [r for r in rows if r['ref'] in ('stop', 'wait wait wait')]
    s['stops'] = (sum(r['ref'].split()[0] in norm(r['heard']) for r in stops), len(stops))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=DEFAULT_MODELS)
    ap.add_argument('--threads', type=int, default=4)
    args = ap.parse_args()

    truth = os.path.join(SET, 'truth.tsv')
    if not os.path.exists(truth):
        sys.exit('No test set found. Run stt_record_set.py first.')
    clips = []
    with open(truth) as f:
        for line in f:
            fn, ref = line.rstrip('\n').split('\t')
            path = os.path.join(SET, fn)
            if os.path.exists(path):
                clips.append({'file': fn, 'ref': ref, 'audio': load_audio(path)})
    if not clips:
        sys.exit('No wav files in %s' % SET)
    print('%d clips loaded. Models: %s\n' % (len(clips), ', '.join(args.models)))

    results, all_rows = {}, []
    for name in args.models:
        print('== %s: loading (the first time it downloads the model) ...' % name, flush=True)
        try:
            load, rows = run_model(name, clips, args.threads)
        except Exception as e:                     # no internet, unknown name, no RAM ...
            print('   SKIPPED %s: %s\n' % (name, e))
            continue
        results[name] = (summarize(load, rows), rows)
        all_rows += rows
        print()

    if not results:
        sys.exit('No model finished.')

    with open(os.path.join(SET, 'results.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['model', 'file', 'ref', 'heard', 'seconds'])
        w.writeheader()
        w.writerows(all_rows)

    print('=' * 86)
    print('%-16s %6s %9s %10s %10s %9s %8s %8s' % (
        'model', 'load', 'sec/clip', 'x real', 'WER close', 'WER far', 'tables', 'stops'))
    for name, (s, _) in results.items():
        print('%-16s %5.1fs %8.2fs %9.2fx %9.0f%% %8.0f%% %5d/%-2d %5d/%-2d' % (
            name, s['load'], s['sec'], s['sec'] / CLIP_SECONDS, s['wer_close'], s['wer_far'],
            s['tables'][0], s['tables'][1], s['stops'][0], s['stops'][1]))
    print('=' * 86)
    print('sec/clip = time to transcribe one 4 s clip.  x real = sec/clip divided by 4 s.')
    print('WER = wrong words out of 100.  tables = table numbers heard right.  '
          'stops = "stop"/"wait" heard.')

    print('\nMISTAKES (said -> heard)')
    for name, (_, rows) in results.items():
        bad = [r for r in rows if norm(r['ref']) != norm(r['heard'])]
        print('%s: %d wrong of %d' % (name, len(bad), len(rows)))
        for r in bad:
            print('   %-12s "%s"  ->  "%s"' % (r['file'], r['ref'], r['heard']))
    print('\nAll transcripts saved in %s' % os.path.join(SET, 'results.csv'))


if __name__ == '__main__':
    main()
