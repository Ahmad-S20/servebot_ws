import wave, time
import numpy as np
from faster_whisper import WhisperModel

w = wave.open('/home/yahyaahmad/test_mic.wav')
a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int32)[0::2].astype(np.float32) / 2**31
a = a / max(abs(a).max(), 1e-6) * 0.5

for name in ('tiny.en', 'base.en'):
    m = WhisperModel(name, device='cpu', compute_type='int8', cpu_threads=4)
    for k in (1, 2):
        t = time.time()
        segs, _ = m.transcribe(a, language='en', beam_size=1)
        text = ' '.join(s.text for s in segs)
        print(name, 'run', k, '%.1fs' % (time.time() - t), text)
