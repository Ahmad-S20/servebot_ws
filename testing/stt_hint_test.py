#!/usr/bin/env python3
"""Does a hint (initial_prompt) help Whisper hear the robot's command words?

Run with the voice environment on:
    source ~/voice_env/bin/activate
    python3 ~/servebot_ws/testing/stt_hint_test.py

Uses the same 20 clips as stt_benchmark.py, plus quiet_*.wav (nobody talking)
to check that the hint does not make Whisper invent commands.
For tiny.en and base.en it runs twice: no hint, and with the hint.
Results are saved in ~/stt_set/results_hint.csv.
"""
import argparse
import csv
import gc
import os
import sys
import time
import glob
import traceback

import numpy as np

from stt_benchmark import SET, NUMSET, load_audio, norm, summarize

HINT = ('Commands for a waiter robot: stop, wait, go to the kitchen, go home, '
        'table one, table two, table three, table four, table five, table six, '
        'table seven, table eight, table nine, table ten.')
COMMAND_WORDS = {'stop', 'wait', 'table', 'kitchen', 'home'} | NUMSET


def transcribe(model, audio, prompt, vad=False):
    # vad: drop the non-speech parts first and cap the length of the answer
    audio = np.ascontiguousarray(audio, dtype=np.float32)   # the speech filter needs float32
    extra = {'vad_filter': True, 'max_new_tokens': 32} if vad else {}
    segs, _ = model.transcribe(audio, language='en', beam_size=1, temperature=0.0,
                               condition_on_previous_text=False, initial_prompt=prompt,
                               **extra)
    return ' '.join(s.text for s in segs).strip()


def run_set(model, name, label, prompt, clips, quiet, vad=False):
    rows, qrows = [], []
    for c in clips:
        t = time.time()
        heard = transcribe(model, c['audio'], prompt, vad)
        rows.append({'config': label, 'file': c['file'], 'ref': c['ref'],
                     'heard': heard, 'seconds': time.time() - t})
        print('   %-12s %.2fs  %s' % (c['file'], rows[-1]['seconds'], heard), flush=True)
    for c in quiet:
        t = time.time()
        heard = transcribe(model, c['audio'], prompt, vad)
        qrows.append({'config': label, 'file': c['file'], 'ref': '', 'heard': heard,
                      'seconds': time.time() - t})
        print('   %-12s %.2fs  [%s]' % (c['file'], qrows[-1]['seconds'], heard), flush=True)
    return rows, qrows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['tiny.en', 'base.en'])
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--hint', default=HINT)
    ap.add_argument('--vad', action='store_true',
                    help='also drop non-speech first and cap the answer length')
    args = ap.parse_args()
    out_name = 'results_hint_vad.csv' if args.vad else 'results_hint.csv'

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
    quiet = [{'file': os.path.basename(p), 'audio': load_audio(p)}
             for p in sorted(glob.glob(os.path.join(SET, 'quiet_*.wav')))]
    if not clips:
        sys.exit('No wav files in %s' % SET)
    if not quiet:
        print('No quiet clips found (run stt_record_quiet.py). Testing speech only.\n')
    print('%d speech clips, %d quiet clips.\nHint: %s\n' % (len(clips), len(quiet), args.hint))

    if args.vad:
        import faster_whisper, onnxruntime
        print('versions: faster-whisper %s, onnxruntime %s, numpy %s, audio %s\n' % (
            getattr(faster_whisper, '__version__', '?'), onnxruntime.__version__,
            np.__version__, clips[0]['audio'].dtype))
    from faster_whisper import WhisperModel
    results, all_rows = {}, []
    for name in args.models:
        print('== %s: loading ...' % name, flush=True)
        try:
            model = WhisperModel(name, device='cpu', compute_type='int8',
                                 cpu_threads=args.threads)
            transcribe(model, clips[0]['audio'], None, args.vad)   # warm-up, not counted
            tag = '+VAD' if args.vad else ''
            configs = (('%s  no hint%s' % (name, tag), None), ('%s  hint%s' % (name, tag), args.hint))
            for label, prompt in configs:
                print('-- %s' % label, flush=True)
                rows, qrows = run_set(model, name, label, prompt, clips, quiet, args.vad)
                s = summarize(0, rows)
                qn = [norm(r['heard']) for r in qrows]
                s['q_any'] = sum(1 for w in qn if w)
                s['q_cmd'] = sum(1 for w in qn if any(x in COMMAND_WORDS for x in w))
                s['q_n'] = len(qrows)
                results[label] = (s, rows, qrows)
                all_rows += rows + qrows
                print()
            del model
            gc.collect()
        except Exception as e:
            traceback.print_exc()
            print('   SKIPPED %s: %s\n' % (name, e))

    if not results:
        sys.exit('Nothing finished.')

    with open(os.path.join(SET, out_name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['config', 'file', 'ref', 'heard', 'seconds'],
                           extrasaction='ignore')
        w.writeheader()
        w.writerows(all_rows)

    print('=' * 98)
    print('%-20s %9s %10s %9s %8s %8s %14s %14s' % (
        'config', 'sec/clip', 'WER close', 'WER far', 'tables', 'stops',
        'quiet: words', 'quiet: command'))
    for label, (s, _, _) in results.items():
        print('%-20s %8.2fs %9.0f%% %8.0f%% %5d/%-2d %5d/%-2d %10d/%-3d %10d/%-3d' % (
            label, s['sec'], s['wer_close'], s['wer_far'], s['tables'][0], s['tables'][1],
            s['stops'][0], s['stops'][1], s['q_any'], s['q_n'], s['q_cmd'], s['q_n']))
    print('=' * 98)
    print('quiet: words = quiet clips where Whisper wrote any word.  '
          'quiet: command = quiet clips where it wrote a command word (stop, wait, table, a number...).')

    print('\nMISTAKES (said -> heard)')
    for label, (_, rows, qrows) in results.items():
        bad = [r for r in rows if norm(r['ref']) != norm(r['heard'])]
        qbad = [r for r in qrows if norm(r['heard'])]
        print('%s: %d wrong of %d, %d quiet clips with words' % (label, len(bad), len(rows), len(qbad)))
        for r in bad:
            print('   %-12s "%s"  ->  "%s"' % (r['file'], r['ref'], r['heard']))
        for r in qbad:
            print('   %-12s (nobody talking)  ->  "%s"' % (r['file'], r['heard']))
    print('\nAll transcripts saved in %s' % os.path.join(SET, out_name))


if __name__ == '__main__':
    main()
