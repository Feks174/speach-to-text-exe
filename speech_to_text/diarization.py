from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SpeakerTurn:
    start: float
    end: float
    speaker: str


class DiarizationError(RuntimeError):
    pass


def safe_error(error: Exception) -> str:
    message = str(error)
    token = os.environ.get("HF_TOKEN")
    if token:
        message = message.replace(token, "***")
    return message


class SpeakerDiarizer:
    def __init__(self, model_name: str = "pyannote/speaker-diarization-3.1"):
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise DiarizationError(
                "Для разделения спикеров задайте переменную окружения HF_TOKEN."
            )
        try:
            from pyannote.audio import Pipeline
        except ImportError as exc:
            raise DiarizationError(
                "Установите зависимости для спикеров: pip install -r requirements-diarization.txt"
            ) from exc

        try:
            self.pipeline = Pipeline.from_pretrained(model_name, token=token)
        except Exception as exc:
            raise DiarizationError(
                f"Не удалось загрузить модель определения спикеров: {safe_error(exc)}"
            ) from exc

    def diarize(self, wav_path: Path) -> list[SpeakerTurn]:
        try:
            diarization = self.pipeline(str(wav_path))
            tracks = list(diarization.itertracks(yield_label=True))
        except Exception as exc:
            raise DiarizationError(
                f"Не удалось определить спикеров: {safe_error(exc)}"
            ) from exc

        labels = {}
        turns = []
        for turn, _, label in tracks:
            if label not in labels:
                labels[label] = f"Спикер {len(labels) + 1}"
            turns.append(SpeakerTurn(turn.start, turn.end, labels[label]))
        return sorted(turns, key=lambda turn: turn.start)
