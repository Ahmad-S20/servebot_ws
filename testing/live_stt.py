import subprocess, time, threading, collections
import numpy as np
from faster_whisper import WhisperModel

SECONDS = 5
CHUNK = 3200  # 0.2 s at 16000 Hz

m = WhisperModel('tiny.en', device='cpu', compute_type='int8', cpu_threads=4)
p = subprocess.Popen(['arecord', '-D', 'plughw:0,0', '-c', '2', '-r', '16000',
                      '-f', 'S32_LE', '-t', 'raw', '-q'], stdout=subprocess.PIPE)
ring = collections.deque(maxlen=100)
lock = threading.Lock()

def reader():
    # always listening, keeps the last 20 seconds
    while True:
        raw = p.stdout.read(CHUNK * 8)  # 2 channels, 4 bytes each
        if len(raw) < CHUNK * 8:
            break
        c = np.frombuffer(raw, dtype=np.int32)[0::2].astype(np.float32) / 2**31
        with lock:
            ring.append(c)

threading.Thread(target=reader, daemon=True).start()
time.sleep(3)  # let the mic settle

try:
    while True:
        input('Press Enter, then speak for %d seconds... ' % SECONDS)
        with lock:
            ring.clear()
        time.sleep(SECONDS)
        with lock:
            a = np.concatenate(list(ring))
        a = a - a.mean()
        loud = float(np.sqrt(np.mean(a ** 2)))
        a = a / max(abs(a).max(), 1e-6) * 0.5
        t = time.time()
        segs, _ = m.transcribe(a, language='en', beam_size=1,
                               temperature=0.0)
        text = ' '.join(s.text for s in segs).strip()
        print('level %.3f | %.1fs | %s' % (loud, time.time() - t, text))
finally:
    p.terminate()
