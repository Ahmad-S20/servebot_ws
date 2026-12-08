import subprocess, time, threading, queue, collections
import numpy as np
from faster_whisper import WhisperModel

RATE = 16000
CHUNK = RATE // 5      # 0.2 seconds per piece
END_QUIET = 5          # 1.0 s of quiet ends a sentence
MAX_CHUNKS = 75        # force a stop after 15 s

print('Loading Whisper tiny.en ...')
m = WhisperModel('tiny.en', device='cpu', compute_type='int8', cpu_threads=4)

p = subprocess.Popen(['arecord', '-D', 'plughw:0,0', '-c', '2', '-r', str(RATE),
                      '-f', 'S32_LE', '-t', 'raw', '-q'], stdout=subprocess.PIPE)
chunks = queue.Queue()

def reader():
    # always listening, never blocked by Whisper
    while True:
        raw = p.stdout.read(CHUNK * 8)  # 2 channels, 4 bytes each
        if len(raw) < CHUNK * 8:
            break
        a = np.frombuffer(raw, dtype=np.int32)[0::2].astype(np.float32) / 2**31
        chunks.put(a - a.mean())

threading.Thread(target=reader, daemon=True).start()

def level(c):
    return float(np.sqrt(np.mean(c ** 2)))

def transcribe(buf):
    a = np.concatenate(buf)
    a = a / max(abs(a).max(), 1e-6) * 0.5
    t = time.time()
    segs, _ = m.transcribe(a, language='en', beam_size=1,
                           temperature=0.0, condition_on_previous_text=False)
    text = ' '.join(s.text for s in segs).strip()
    if len(text) > 1:
        print('  [%.1fs of sound, %.1fs to transcribe]  %s' % (len(a) / RATE, time.time() - t, text))

try:
    print('Settling the mic for 4 seconds, stay quiet ...')
    t0 = time.time()
    while time.time() - t0 < 4:
        chunks.get()
    recent = collections.deque(maxlen=25)  # levels of the last 5 s
    buf, quiet, talking, pre = [], 0, False, None
    print('READY. Speak now! (Ctrl+C to stop)')
    while True:
        c = chunks.get()
        lv = level(c)
        floor = min(recent) if len(recent) >= 10 else 0.01
        threshold = max(floor * 3, 0.012)
        if lv > threshold:
            if not talking:
                buf = [pre] if pre is not None else []
            talking, quiet = True, 0
        elif talking:
            quiet += 1
        if talking:
            buf.append(c)
            if quiet >= END_QUIET or len(buf) > MAX_CHUNKS:
                transcribe(buf)
                buf, quiet, talking = [], 0, False
        else:
            recent.append(lv)  # learn the noise level only when nobody talks
        pre = c
except KeyboardInterrupt:
    print('Stopped.')
finally:
    p.terminate()
