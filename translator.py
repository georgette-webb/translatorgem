"""Gemini-backed text translation for diarized segments."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass

from google import genai
from google.genai import types

from config import GeminiConfig
from diarization import SpeakerSegment


@dataclass
class TranslatedSegment:
    speaker: str
    original: str
    translation: str
    source_language: str | None
    target_language: str
    start: float
    end: float


_SYSTEM = (
    "You are a precise simultaneous interpreter. Translate the user message "
    "into {target}. Output ONLY the translation, with no preamble, no quotes, "
    "and no notes. Preserve names, numbers, and proper nouns. If the input is "
    "already in {target}, repeat it verbatim."
)


class GeminiTranslator:
    def __init__(self, cfg: GeminiConfig) -> None:
        if not cfg.api_key:
            raise RuntimeError("GOOGLE_API_KEY not set")
        self.cfg = cfg
        self.client = genai.Client(api_key=cfg.api_key)

    async def translate(self, seg: SpeakerSegment) -> TranslatedSegment:
        prompt = seg.text.strip()
        if not prompt:
            return TranslatedSegment(
                seg.speaker, "", "", seg.language,
                self.cfg.target_language, seg.start, seg.end,
            )

        system = _SYSTEM.format(target=self.cfg.target_language)
        response = await self.client.aio.models.generate_content(
            model=self.cfg.text_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=0.2,
                max_output_tokens=512,
            ),
        )
        translation = (response.text or "").strip()
        return TranslatedSegment(
            speaker=seg.speaker,
            original=seg.text.strip(),
            translation=translation,
            source_language=seg.language,
            target_language=self.cfg.target_language,
            start=seg.start,
            end=seg.end,
        )

    async def translate_many(
        self, segments: list[SpeakerSegment]
    ) -> list[TranslatedSegment]:
        return await asyncio.gather(*(self.translate(s) for s in segments))
