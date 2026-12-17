"""Optional, non-blocking synthesized feedback audio chimes (disabled by default)."""

from __future__ import annotations

import io
import math
import struct
import time
import wave

try:
    import winsound as _winsound
except ImportError:  # pragma: no cover - non-Windows fallback
    _winsound = None


def _build_chime_wav(freq_hz: float, duration_s: float = 0.045, amplitude: float = 0.28) -> bytes:
    """Synthesize a soft fade-in/out 16-bit mono PCM WAV chime in memory."""
    sample_rate = 22050
    n_samples = max(64, int(sample_rate * duration_s))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            t = i / float(sample_rate)
            # Raised cosine envelope prevents speaker click
            env = 0.5 * (1.0 - math.cos(2.0 * math.pi * (i / float(n_samples - 1))))
            val = int(round(32767.0 * amplitude * env * math.sin(2.0 * math.pi * freq_hz * t)))
            frames += struct.pack("<h", max(-32768, min(32767, val)))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


_EVENT_TONES: dict[str, bytes] = {
    "chime": _build_chime_wav(880.0, 0.042, 0.22),
    "confirm": _build_chime_wav(1046.5, 0.055, 0.25),
    "warn": _build_chime_wav(440.0, 0.060, 0.20),
}


class FeedbackAudioPlayer:
    """Rate-limited, non-blocking optional sound cues (never enabled silently)."""

    def __init__(self, *, enabled: bool = False, min_interval_s: float = 0.28) -> None:
        self.enabled: bool = bool(enabled)
        self.min_interval_s: float = max(0.05, float(min_interval_s))
        self._last_played_ts: float = -1e9
        self.played_events: list[str] = []

    def play(self, event_name: str = "chime", *, now: float | None = None) -> bool:
        if not self.enabled:
            return False
        ts = time.monotonic() if now is None else now
        if (ts - self._last_played_ts) < self.min_interval_s:
            return False
        self._last_played_ts = ts
        self.played_events.append(event_name)
        if len(self.played_events) > 50:
            del self.played_events[:-50]

        wav_data = _EVENT_TONES.get(event_name, _EVENT_TONES["chime"])
        if _winsound is not None:
            try:
                _winsound.PlaySound(
                    wav_data,
                    _winsound.SND_MEMORY | _winsound.SND_ASYNC | _winsound.SND_NODEFAULT,
                )
            except Exception:
                pass
        return True

    def stop(self) -> None:
        """Stop any currently playing asynchronous chime safely during shutdown."""
        if _winsound is not None:
            try:
                _winsound.PlaySound(None, 0)
            except Exception:
                pass
