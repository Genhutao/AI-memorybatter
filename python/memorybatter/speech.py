"""Offline transcription of local media. No shell commands, no network access."""
from __future__ import annotations

from pathlib import Path
import os
from threading import RLock

from .encoder import valid_file
from ._extract import VIDEO

MODELS = {
    "tiny": (75572083, "65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9"),
    "base": (145262807, "ed3a0b6b1c0edf879ad9b11b1af5a0e6ab5db9205f891f668f8b0e6c6326e34e"),
}
_SAMPLE_RATE = 16000
_FORMATS = "wav,mp3,flac,aac,ogg,asf,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpeg,mpegts,flv"


def speech_directory(model_dir=None):
    explicit = model_dir or os.environ.get("MEMORYBATTER_SPEECH_DIR")
    if explicit:
        return Path(explicit).expanduser().resolve()
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")).expanduser().resolve() / "whisper"


def _windows(path, seconds):
    """Decode only the first audio stream to bounded mono chunks; keep PTS discontinuities."""
    import av
    import numpy as np
    options = {"protocol_whitelist": "file", "format_whitelist": _FORMATS}
    with av.open(str(path), options=options) as container:
        if not container.streams.audio:
            if path.suffix.lower().lstrip(".") in VIDEO:
                return
            raise ValueError("No audio stream")
        resample = av.AudioResampler(format="fltp", layout="mono", rate=_SAMPLE_RATE)
        stream = container.streams.audio[0]
        zero = (container.start_time or 0) / av.time_base
        blocks, first, total = [], 0, 0

        def frames():
            for decoded in container.decode(stream):
                yield from resample.resample(decoded)
            yield from resample.resample(None)

        for frame in frames():
            values = frame.to_ndarray().reshape(-1)
            at = (round((float(frame.pts * frame.time_base) - zero) * _SAMPLE_RATE)
                  if frame.pts is not None and frame.time_base else first + total)
            at = max(0, at)
            if blocks and (total + len(values) > seconds * _SAMPLE_RATE
                           or abs(at - (first + total)) > _SAMPLE_RATE // 4):
                yield first, np.concatenate(blocks)
                blocks, total = [], 0
            if not blocks:
                first = at
            blocks.append(values)
            total += len(values)
        if blocks:
            yield first, np.concatenate(blocks)


class WhisperTranscriber:
    """Use a preverified multilingual Whisper checkpoint to create timed text segments."""
    def __init__(self, model="base", *, model_dir=None, language="zh", device="cpu", window_seconds=180):
        if model not in MODELS:
            raise ValueError("Choose the multilingual tiny or base model")
        if type(window_seconds) is not int or not 30 <= window_seconds <= 600:
            raise ValueError("window_seconds must be between 30 and 600")
        self.model = model
        self.path = speech_directory(model_dir) / f"{model}.pt"
        self.language = language
        self.device = device
        self.window_seconds = window_seconds
        self._lock = RLock()
        self._engine = None
        self.model_id = f"whisper-{model}:{MODELS[model][1]}:{language}:{window_seconds}:v1"

    def _load(self):
        if self._engine is None:
            if not valid_file(self.path, *MODELS[self.model]):
                raise FileNotFoundError("Missing or invalid speech model. Run python -m "
                                        f"memorybatter.prepare_speech --model {self.model}")
            try:
                import whisper
            except ImportError as exc:
                raise ImportError("Install the speech extra or openai-whisper and av") from exc
            if not hasattr(whisper, "load_model"):
                raise ImportError("Install openai-whisper to provide the whisper module")
            # A verified absolute path bypasses Whisper's implicit model downloads.
            self._engine = whisper.load_model(str(self.path), device=self.device)
        return self._engine

    def transcribe(self, path):
        path = Path(path).expanduser().resolve(strict=True)
        for offset, waveform in _windows(path, self.window_seconds):
            if not waveform.size or abs(waveform).max() < 1e-5:
                continue
            lower = round(offset * 1000 / _SAMPLE_RATE)
            upper = round((offset + len(waveform)) * 1000 / _SAMPLE_RATE)
            with self._lock:
                result = self._load().transcribe(
                    waveform, language=self.language, task="transcribe",
                    fp16=str(self.device).startswith("cuda"), verbose=None, temperature=0.0,
                    condition_on_previous_text=False,
                    initial_prompt="以下为简体中文的录音转写。" if self.language == "zh" else None)
            for item in result["segments"]:
                text = item["text"].strip()
                start = max(lower, lower + round(item["start"] * 1000))
                end = min(upper, lower + round(item["end"] * 1000))
                if text and start < end:
                    yield {"text": text, "start_ms": start, "end_ms": end}
