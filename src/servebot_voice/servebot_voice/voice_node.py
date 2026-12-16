#!/usr/bin/env python3
"""ServeBot voice node (stages 1 and 2): microphone -> Whisper -> what the robot should do.

Publishes (std_msgs/String):
    /voice/text      every sentence that was heard, as plain text
    /voice/command   what to do, as JSON, for example
                       {"action": "go_to_table", "table": 3, "source": "rules"}
                       {"action": "stop"}   {"action": "go_home", "source": "rules"}
                       {"action": "not_understood", "text": "go through tab 3"}
                       {"action": "help", "text": ""}   "Jarvis, help": the language model is on
                       {"action": "ask_llm", "text": "go through tab 3"}   the model is asked now
                       {"action": "go_to_table", "table": 3, "source": "llm"}   the model understood
                       {"action": "help_off", "reason": "done|timeout|stop|mode_changed|chat|llm_error"}
                       {"action": "llm_unavailable"}              Ollama is not running
                       {"action": "propose", "proposal": {...}}   only with -p confirm:=true
                       {"action": "propose_cancelled", "reason": "no|timeout"}
                       {"action": "chat_on"}  {"action": "chat_text", "text": "..."}
                       {"action": "chat_off", "reason": "phrase|timeout|mode_changed"}
    /voice/mode      off | stop_only | command | chat   (the current mode, latched)
Subscribes (std_msgs/String):
    /voice/listen    off | stop_only | command | chat   (the navigation side sets it)
                       chat      = the robot arrived at a customer: no move commands
                       command   = stopped in the staff area (kitchen / home)
                       stop_only = driving
    /voice/inject    a typed sentence, handled as if it was heard (for tests and the 7-inch screen)

The voice node never drives the robot. It only publishes. See voice_logic.py for the rules.

Stage 2: the language model (Ollama) is off. "Jarvis, help" turns it on. It stays on until a move starts or you say "Jarvis, close"
(or 30 quiet seconds after it is ready, as a safety). The next sentence
is read by the rules first; if they cannot read it, the model is asked (llm_helper.py). When the
robot gets a move, the model is off again and its memory is freed. Start Ollama first:
    sudo systemctl start ollama

Run (the voice environment has faster-whisper, ROS is sourced first):
    source /opt/ros/jazzy/setup.bash
    source ~/voice_env/bin/activate
    cd ~/servebot_ws/src/servebot_voice && python3 -m servebot_voice.voice_node
"""
import collections
import json
import os
import queue
import subprocess
import threading
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

try:
    from servebot_voice.llm_helper import LlmHelper
    from servebot_voice.voice_logic import Voice
except ImportError:                      # started as a plain script
    from llm_helper import LlmHelper
    from voice_logic import Voice

RATE = 16000
CHUNK = RATE // 5                        # the microphone is read in 0.2 s pieces


def transcribe(model, audio, hint=None, vad=True):
    audio = np.ascontiguousarray(audio, dtype=np.float32)      # the speech filter needs float32
    extra = {'vad_filter': True, 'max_new_tokens': 32} if vad else {}
    segs, _ = model.transcribe(audio, language='en', beam_size=1, temperature=0.0,
                               condition_on_previous_text=False,
                               initial_prompt=hint or None, **extra)
    return ' '.join(s.text for s in segs).strip()


class VoiceNode(Node):
    def __init__(self):
        super().__init__('servebot_voice')
        # ---- settings (change with --ros-args -p name:=value)
        self.declare_parameter('model', 'tiny.en')       # fast preset. 'base.en' = accurate
        self.declare_parameter('device', 'plughw:0,0')
        self.declare_parameter('threads', 4)
        self.declare_parameter('nice', 5)                # lower priority, so Nav2 comes first
        self.declare_parameter('end_quiet', 1.0)         # seconds of quiet that end a sentence
        self.declare_parameter('end_quiet_stop_only', 0.6)
        self.declare_parameter('max_seconds', 15.0)
        self.declare_parameter('max_seconds_stop_only', 6.0)
        self.declare_parameter('chat_timeout', 20.0)
        self.declare_parameter('hint', '')               # text that helps Whisper spell words (off)
        self.declare_parameter('names', ['jarvis', 'servebot', 'servable'])  # what it answers to
        self.declare_parameter('min_level', 0.008)       # quieter than this never starts a sentence
        self.declare_parameter('louder_than_room', 2.0)
        self.declare_parameter('keep_ratio', 0.5)
        self.declare_parameter('settle_seconds', 4.0)
        self.declare_parameter('max_room', 0.02)        # the room level never counts as louder than this
        self.declare_parameter('llm_model', 'qwen2.5:1.5b')
        self.declare_parameter('llm_url', 'http://127.0.0.1:11434')
        self.declare_parameter('llm_timeout', 8.0)       # seconds Ollama may take for one answer
        self.declare_parameter('help_timeout', 30.0)     # safety: quiet seconds after "ready" before it goes off
        self.declare_parameter('confirm', False)         # True: ask for "yes" before an LLM move
        self.declare_parameter('keep_loaded', False)     # True: keep the model in memory after a
                                                         # move (Ollama frees it after 5 min)
        self.declare_parameter('confirm_timeout', 10.0)
        p = lambda n: self.get_parameter(n).value        # noqa: E731
        self.p = p

        self.hint = ''
        self.logic = Voice(chat_timeout=float(p('chat_timeout')),
                           names=list(p('names')),
                           help_timeout=float(p('help_timeout')),
                           confirm=bool(p('confirm')),
                           confirm_timeout=float(p('confirm_timeout')))
        self.llm = LlmHelper(model=str(p('llm_model')), url=str(p('llm_url')),
                             timeout=float(p('llm_timeout')))
        self.llm_ready = threading.Event()               # the model finished loading
        self.llm_ready.set()
        self.llm_lifecycle = threading.Lock()            # load and unload one after the other
        self.lock = threading.Lock()
        self.stopping = False
        self.proc = None

        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_text = self.create_publisher(String, '/voice/text', 10)
        self.pub_cmd = self.create_publisher(String, '/voice/command', 10)
        self.pub_mode = self.create_publisher(String, '/voice/mode', latched)
        self.create_subscription(String, '/voice/listen', self.on_listen, 10)
        self.create_subscription(String, '/voice/inject', self.on_inject, 10)
        self.create_timer(1.0, self.on_tick)
        self.shown_mode = None
        self.show_mode()

        from faster_whisper import WhisperModel
        t = time.time()
        self.get_logger().info('Loading Whisper %s ...' % p('model'))
        self.model = WhisperModel(p('model'), device='cpu', compute_type='int8',
                                  cpu_threads=int(p('threads')))
        noise = (np.random.RandomState(0).randn(3 * RATE) * 0.01).astype(np.float32)
        transcribe(self.model, noise, None, False)             # warm-up: really runs the model
        transcribe(self.model, np.zeros(RATE, dtype=np.float32))   # loads the speech filter
        self.hint = str(p('hint'))
        self.get_logger().info('Whisper ready in %.1f s. Mode: %s' % (time.time() - t,
                                                                      self.logic.mode))
        threading.Thread(target=self.audio_loop, daemon=True).start()

    # ------------------------------------------------------------ publishing
    def say(self, pub, text):
        pub.publish(String(data=text))

    def show_mode(self):
        if self.logic.mode != self.shown_mode:
            self.shown_mode = self.logic.mode
            self.say(self.pub_mode, self.shown_mode)
            self.get_logger().info('mode: %s' % self.shown_mode)

    def emit(self, events):
        for ev in events:
            self.say(self.pub_cmd, json.dumps(ev))
            self.get_logger().info('command: %s' % json.dumps(ev))
            self.react(ev)
        self.show_mode()

    # ------------------------------------------------------------ the language model
    def react(self, ev):
        """What the node does besides publishing. The model runs in its own thread."""
        action = ev.get('action')
        if action == 'help':
            self.llm_ready.clear()
            threading.Thread(target=self.load_llm, daemon=True).start()
        elif action == 'ask_llm':
            threading.Thread(target=self.ask_llm, args=(ev['text'],), daemon=True).start()
        elif action == 'help_off':
            threading.Thread(target=self.unload_llm, daemon=True).start()

    def load_llm(self):
        with self.llm_lifecycle:
            t = time.time()
            ok = self.llm.preload()
            if ok:
                self.get_logger().info('Language model ready in %.1f s. Speak now '
                                       '(it goes off after a move, "Jarvis, close", or %d quiet s).'
                                       % (time.time() - t, int(self.p('help_timeout'))))
            else:
                self.get_logger().warn('Ollama did not answer. Is it running? '
                                       'sudo systemctl start ollama')
            self.llm_ready.set()
        with self.lock:                                    # the help time starts now
            events = self.logic.model_ready() if ok else self.logic.model_failed()
        if events:
            self.emit(events)

    def unload_llm(self):
        if self.p('keep_loaded'):
            return
        with self.llm_lifecycle:
            if self.llm.unload():
                self.get_logger().info('Language model off (memory freed)')

    def ask_llm(self, sentence):
        self.llm_ready.wait(30.0)                          # the model may still be loading
        t = time.time()
        try:
            code = self.llm.ask(sentence)
        except Exception:                                  # never leave the node waiting
            code = 'error'
        self.get_logger().info('language model: "%s" -> %s  (%.2f s)' % (sentence, code,
                                                                        time.time() - t))
        with self.lock:
            events = self.logic.llm_result(sentence, code)
        self.emit(events)

    def process(self, text):
        self.say(self.pub_text, text)
        with self.lock:
            events = self.logic.hear(text)
            name = self.logic.name_heard
        self.get_logger().info('heard: "%s"   [name: %s]' % (text, 'yes' if name else 'no'))
        self.emit(events)

    # ------------------------------------------------------------ topics
    def on_listen(self, msg):
        with self.lock:
            events = self.logic.set_mode(msg.data.strip().lower())
        if events is None:
            self.get_logger().warn('/voice/listen: unknown mode "%s"' % msg.data)
            return
        self.emit(events)

    def on_inject(self, msg):
        self.process(msg.data)

    def on_tick(self):
        with self.lock:
            events = self.logic.tick()
        self.emit(events)

    # ------------------------------------------------------------ microphone
    def audio_loop(self):
        p = self.p
        try:
            os.nice(int(p('nice')))
        except OSError:
            pass
        self.proc = subprocess.Popen(['arecord', '-D', p('device'), '-c', '2', '-r', str(RATE),
                                      '-f', 'S32_LE', '-t', 'raw', '-q'],
                                     stdout=subprocess.PIPE)
        chunks = queue.Queue()

        def reader():
            while True:
                raw = self.proc.stdout.read(CHUNK * 8)         # 2 channels x 4 bytes
                if len(raw) < CHUNK * 8:
                    chunks.put(None)
                    return
                a = np.frombuffer(raw, dtype=np.int32)[0::2].astype(np.float32) / np.float32(2 ** 31)
                chunks.put((a - a.mean()).astype(np.float32))

        threading.Thread(target=reader, daemon=True).start()

        def level(c):
            return float(np.sqrt(np.mean(c ** 2)))

        recent = collections.deque(maxlen=25)                  # levels of the last 5 s of quiet
        settle = int(float(p('settle_seconds')) * RATE / CHUNK)
        for i in range(settle):
            c = chunks.get()
            if c is None:
                self.get_logger().error('The microphone stream stopped. Is another program using it?')
                return
            if i >= 2:                                         # the first 0.4 s has a start-up pop
                recent.append(level(c))                        # the quiet room sets the level
        room0 = float(np.median(recent)) if recent else 0.0
        self.get_logger().info('Microphone ready. Room level %.4f.' % room0)
        if room0 > 0.01:
            self.get_logger().warn('That is loud for a quiet room. Was there noise or talking '
                                   'during the first 4 seconds?')

        pre = collections.deque(maxlen=2)                      # 0.4 s before the first loud piece
        buf, quiet, talking = [], 0, False
        levels = []                                            # loudness of each piece of the sentence
        last_loud = time.monotonic()
        while not self.stopping:
            c = chunks.get()
            if c is None:
                if not self.stopping:
                    self.get_logger().error('The microphone stream stopped.')
                return
            mode = self.logic.mode
            if mode == 'off':                                  # keep reading, hear nothing
                buf, quiet, talking = [], 0, False
                self.logic.hearing = False
                continue
            stop_only = mode == 'stop_only'
            end_chunks = max(1, round(float(p('end_quiet_stop_only' if stop_only else 'end_quiet'))
                                      * RATE / CHUNK))
            max_chunks = int(float(p('max_seconds_stop_only' if stop_only else 'max_seconds'))
                             * RATE / CHUNK)
            lv = level(c)
            # the room level, the level that starts a sentence, the level that keeps it going
            room = float(np.median(recent)) if len(recent) >= 10 else 0.01
            room = min(room, float(p('max_room')))
            start = max(room * float(p('louder_than_room')), float(p('min_level')))
            keep = max(start * float(p('keep_ratio')), room * 1.5)
            if lv > start:
                last_loud = time.monotonic()
            if lv > (keep if talking else start):
                if not talking:
                    buf, levels = list(pre), []
                    self.logic.hearing = True                  # the help time cannot end now
                talking, quiet = True, 0
            elif talking:
                quiet += 1
            if talking:
                buf.append(c)
                levels.append(lv)
                cut = len(buf) > max_chunks
                if quiet >= end_chunks or cut:
                    a = np.concatenate(buf)
                    sound = len(buf) * CHUNK / RATE
                    loudest = max(levels)
                    noise = float(np.median(levels))
                    buf, quiet, talking = [], 0, False
                    pre.clear()
                    if cut:
                        # it never went quiet: the room is noisier than we thought, so learn that
                        recent.extend([noise] * 15)
                        self.get_logger().warn(
                            'The sound never went quiet for %.0f s (level %.4f). '
                            'Raised the room level.' % (sound, noise))
                    a = (a / max(float(abs(a).max()), 1e-6) * 0.5).astype(np.float32)
                    t_end = time.monotonic()
                    text = transcribe(self.model, a, self.hint)
                    t_done = time.monotonic()
                    self.get_logger().info(
                        'timing: sound %.1f s | waited %.1f s for the end | transcribe %.2f s | '
                        'text ready %.1f s after your last loud sound | levels: room %.4f, '
                        'start %.4f, keep %.4f, loudest %.3f%s'
                        % (sound, t_end - last_loud, t_done - t_end, t_done - last_loud, room,
                           start, keep, loudest, '' if text else '   (no speech found)'))
                    if text:
                        self.process(text)
                    self.logic.hearing = False
            else:
                recent.append(lv)                              # learn the room only when quiet
            pre.append(c)

    def shutdown(self):
        self.stopping = True
        if self.proc:
            self.proc.terminate()


def main():
    rclpy.init()
    node = VoiceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
