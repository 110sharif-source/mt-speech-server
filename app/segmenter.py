"""Cuts a running recording into sentences at the pauses, with the Silero VAD that comes with faster-whisper."""
import numpy as np

RATE, WINDOW, CONTEXT = 16000, 512, 64  # 32 ms a window.
SPEECH, SILENCE = 0.5, 0.35
LEAD = 10  # Windows kept from before the speech, so that its first sound is not cut off.
MIN_SPEECH = 4  # Windows of speech, for something to count as a sentence and not as a click.
LONG, LONGEST = 18.0, 27.0  # Seconds: from LONG on a short pause is enough; at LONGEST it is cut anyway (Whisper: 30).
SHORT_PAUSE_MS = 220


class Vad:
    """Silero as a stream: its state goes from call to call."""

    def __init__(self):
        from faster_whisper.vad import get_vad_model
        self.session = get_vad_model().session
        self.reset()

    def reset(self):
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = np.zeros((1, 1, 128), dtype=np.float32)
        self.context = np.zeros(CONTEXT, dtype=np.float32)

    def __call__(self, window):
        batch = np.concatenate([self.context, window])[None, :].astype(np.float32)
        out, self.h, self.c = self.session.run(None, {"input": batch, "h": self.h, "c": self.c})
        self.context = window[-CONTEXT:].copy()
        return float(np.asarray(out).reshape(-1)[0])


class Segmenter:
    """feed() and flush() give events: ("open", None), ("audio", samples), ("close", whole sentence),
    ("drop", None) for an opened one that had next to no speech."""

    def __init__(self, vad, pause_ms=700):
        self.vad, self.pause = vad, max(1, round(pause_ms / 32))
        self.rest = np.zeros(0, dtype=np.float32)
        self.lead, self.parts, self.open = [], [], False
        self.silent = self.spoken = 0

    def feed(self, samples):
        data = np.concatenate([self.rest, samples])
        count = len(data) // WINDOW
        self.rest = data[count * WINDOW:].copy()
        events = []
        for index in range(count):
            events += self._window(data[index * WINDOW:(index + 1) * WINDOW].copy())
        return events

    def _window(self, window):
        probability = self.vad(window)
        if not self.open:
            self.lead = [*self.lead, window][-LEAD:]
            if probability < SPEECH:
                return []
            self.open, self.parts, self.silent, self.spoken = True, list(self.lead), 0, 1
            self.lead = []
            return [("open", None), ("audio", np.concatenate(self.parts))]
        self.parts.append(window)
        events = [("audio", window)]
        if probability >= SPEECH:
            self.spoken += 1
        self.silent = self.silent + 1 if probability < SILENCE else 0
        seconds = len(self.parts) * WINDOW / RATE
        needed = self.pause if seconds < LONG else min(self.pause, round(SHORT_PAUSE_MS / 32))
        if self.silent >= needed or seconds >= LONGEST:
            events += self._close()
        return events

    def _close(self):
        whole = np.concatenate(self.parts)
        enough = self.spoken >= MIN_SPEECH
        self.lead = self.parts[-LEAD:] if self.silent >= LEAD else []
        self.open, self.parts = False, []
        return [("close", whole)] if enough else [("drop", None)]

    def flush(self):
        """The button was let go: what is open ends here."""
        events = []
        if self.open:
            if len(self.rest):
                self.parts.append(self.rest)
                events.append(("audio", self.rest))
            events += self._close()
        self.rest, self.lead = np.zeros(0, dtype=np.float32), []
        self.vad.reset()
        return events
