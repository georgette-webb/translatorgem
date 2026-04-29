"""Speaker diarization + ASR.

Pyannote.audio's `speaker-diarization-3.1` pipeline gives us per-speaker time
intervals. faster-whisper gives us word-level transcripts. We align the two by
picking, for each word, the speaker label whose interval has the largest
overlap with the word's [start, end].

Speaker IDs are stabilized across windows by matching against a small bank of
mean speaker embeddings: the same physical voice keeps the same label
("Speaker A", "Speaker B", ...) across the session.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from string import ascii_uppercase

import numpy as np
import torch

from config import DiarizationConfig, WhisperConfig
from audio_ingest import AudioWindow


@dataclass
class SpeakerSegment:
    speaker: str          # "Speaker A", "Speaker B", ...
    text: str
    start: float          # absolute session seconds
    end: float
    language: str | None = None
    audio: np.ndarray | None = field(default=None, repr=False)
    sample_rate: int = 16_000


class SpeakerRegistry:
    """Stable cross-window speaker labels via cosine-similarity matching."""

    def __init__(self, threshold: float = 0.55) -> None:
        self.threshold = threshold
        self._embeddings: list[np.ndarray] = []
        self._labels: list[str] = []

    @staticmethod
    def _label_for(idx: int) -> str:
        if idx < 26:
            return f"Speaker {ascii_uppercase[idx]}"
        return f"Speaker {idx + 1}"

    def assign(self, embedding: np.ndarray) -> str:
        if embedding is None or not np.isfinite(embedding).all():
            return self._label_for(len(self._embeddings))
        emb = embedding / (np.linalg.norm(embedding) + 1e-9)
        best_idx, best_sim = -1, -1.0
        for i, ref in enumerate(self._embeddings):
            sim = float(np.dot(emb, ref))
            if sim > best_sim:
                best_idx, best_sim = i, sim
        if best_sim >= self.threshold:
            # Running mean keeps the centroid stable.
            ref = self._embeddings[best_idx]
            self._embeddings[best_idx] = (ref * 0.9 + emb * 0.1)
            self._embeddings[best_idx] /= (
                np.linalg.norm(self._embeddings[best_idx]) + 1e-9
            )
            return self._labels[best_idx]
        label = self._label_for(len(self._embeddings))
        self._embeddings.append(emb)
        self._labels.append(label)
        return label


class DiarizedTranscriber:
    def __init__(
        self,
        whisper_cfg: WhisperConfig,
        diar_cfg: DiarizationConfig,
        hf_token: str,
    ) -> None:
        from faster_whisper import WhisperModel
        from pyannote.audio import Pipeline
        from pyannote.audio import Inference

        device = whisper_cfg.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = whisper_cfg.compute_type
        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "int8"

        self.whisper = WhisperModel(
            whisper_cfg.model_size,
            device=device,
            compute_type=compute_type,
        )
        self.whisper_cfg = whisper_cfg

        self.pipeline = Pipeline.from_pretrained(
            diar_cfg.pipeline,
            use_auth_token=hf_token or None,
        )
        if device == "cuda":
            self.pipeline.to(torch.device("cuda"))
        self.diar_cfg = diar_cfg

        # Embedding model lets us track speakers across windows.
        self.embedder = Inference(
            "pyannote/embedding",
            use_auth_token=hf_token or None,
            window="whole",
        )
        if device == "cuda":
            self.embedder.to(torch.device("cuda"))

        self.registry = SpeakerRegistry()

    # -- core, blocking, runs inside an executor --
    def _run(self, window: AudioWindow) -> list[SpeakerSegment]:
        # Skip near-silent windows -- saves both ASR and diarization compute.
        rms = float(np.sqrt(np.mean(window.samples.astype(np.float32) ** 2)) * 32768)
        if rms < 50:
            return []

        waveform = torch.from_numpy(window.samples).unsqueeze(0)
        diar_input = {"waveform": waveform, "sample_rate": window.sample_rate}

        diar_kwargs = {}
        if self.diar_cfg.min_speakers is not None:
            diar_kwargs["min_speakers"] = self.diar_cfg.min_speakers
        if self.diar_cfg.max_speakers is not None:
            diar_kwargs["max_speakers"] = self.diar_cfg.max_speakers
        diarization = self.pipeline(diar_input, **diar_kwargs)

        # Stable cross-window labels via embeddings per local speaker turn.
        local_to_global: dict[str, str] = {}
        for turn, _, local_label in diarization.itertracks(yield_label=True):
            if local_label in local_to_global:
                continue
            s = max(0.0, turn.start)
            e = min(window.samples.shape[0] / window.sample_rate, turn.end)
            if e - s < 0.4:
                continue
            seg_audio = window.samples[
                int(s * window.sample_rate): int(e * window.sample_rate)
            ]
            try:
                emb = self.embedder({
                    "waveform": torch.from_numpy(seg_audio).unsqueeze(0),
                    "sample_rate": window.sample_rate,
                })
                emb = np.asarray(emb).reshape(-1)
            except Exception:
                emb = None
            local_to_global[local_label] = self.registry.assign(emb)

        # ASR with word timings.
        segments_iter, info = self.whisper.transcribe(
            window.samples,
            beam_size=self.whisper_cfg.beam_size,
            language=self.whisper_cfg.language,
            vad_filter=self.whisper_cfg.vad_filter,
            word_timestamps=True,
        )

        # Group words by speaker based on overlap with diarization turns.
        out: list[SpeakerSegment] = []
        current: SpeakerSegment | None = None

        def speaker_for(start: float, end: float) -> str:
            best_label, best_overlap = None, 0.0
            for turn, _, local_label in diarization.itertracks(yield_label=True):
                overlap = max(0.0, min(end, turn.end) - max(start, turn.start))
                if overlap > best_overlap:
                    best_overlap, best_label = overlap, local_label
            if best_label is None:
                return "Speaker ?"
            return local_to_global.get(best_label, "Speaker ?")

        for seg in segments_iter:
            for w in (seg.words or []):
                spk = speaker_for(w.start, w.end)
                if current is None or current.speaker != spk:
                    if current is not None and current.text.strip():
                        out.append(current)
                    abs_start = window.start_time + w.start
                    current = SpeakerSegment(
                        speaker=spk,
                        text=w.word.lstrip(),
                        start=abs_start,
                        end=window.start_time + w.end,
                        language=info.language,
                        sample_rate=window.sample_rate,
                    )
                else:
                    current.text += w.word
                    current.end = window.start_time + w.end

        if current is not None and current.text.strip():
            out.append(current)

        # Attach the per-segment audio slice for downstream Live API replay.
        for seg in out:
            local_s = max(0.0, seg.start - window.start_time)
            local_e = min(window.samples.shape[0] / window.sample_rate,
                          seg.end - window.start_time)
            seg.audio = window.samples[
                int(local_s * window.sample_rate): int(local_e * window.sample_rate)
            ]
        return out

    async def process(self, window: AudioWindow) -> list[SpeakerSegment]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._run, window)
