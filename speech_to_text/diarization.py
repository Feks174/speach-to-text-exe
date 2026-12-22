from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path


WINDOW_SECONDS = 3.0
STEP_SECONDS = 1.5
MIN_SPEECH_RATIO = 0.2
CLUSTER_DISTANCE = 0.3


@dataclass(frozen=True)
class SpeakerTurn:
    start: float
    end: float
    speaker: str


class DiarizationError(RuntimeError):
    pass


def speech_ratio(audio, rate: int) -> float:
    import numpy as np
    import webrtcvad

    frame_samples = int(rate * 0.03)
    frame_count = len(audio) // frame_samples
    if frame_count == 0:
        return 0.0
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    vad = webrtcvad.Vad(mode=2)
    flags = []
    for index in range(frame_count):
        start = index * frame_samples * 2
        end = start + frame_samples * 2
        flags.append(vad.is_speech(pcm[start:end], rate))
    return sum(flags) / frame_count


def iter_audio_windows(path: Path):
    import numpy as np

    with wave.open(str(path), "rb") as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise DiarizationError("Для офлайн-диаризации нужен моно WAV 16 кГц")
        rate = source.getframerate()
        if rate != 16000:
            raise DiarizationError("Для офлайн-диаризации нужен WAV с частотой 16 кГц")
        total_frames = source.getnframes()
        window_frames = int(rate * WINDOW_SECONDS)
        step_frames = int(rate * STEP_SECONDS)
        start = 0
        while start < total_frames:
            end = min(start + window_frames, total_frames)
            source.setpos(start)
            frames = source.readframes(end - start)
            audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
            yield start / rate, end / rate, audio, rate
            if end >= total_frames:
                break
            start += step_frames


def normalize_audio(audio):
    import numpy as np

    audio = np.asarray(audio, dtype=np.float32)
    rms = float(np.sqrt(np.mean(audio * audio)))
    if rms <= 1e-5:
        return audio
    gain = min(10.0, 0.0316227766 / rms)
    return np.clip(audio * gain, -1.0, 1.0).astype(np.float32)


def merge_small_clusters(matrix, labels):
    import numpy as np

    labels = np.asarray(labels).copy()
    min_size = max(2, int(len(labels) * 0.05))
    while True:
        unique, counts = np.unique(labels, return_counts=True)
        if len(unique) <= 2:
            break
        small_mask = counts < min_size
        if not np.any(small_mask):
            break
        small_labels = unique[small_mask]
        small_counts = counts[small_mask]
        label = small_labels[int(np.argmin(small_counts))]
        centroids = {}
        for current in unique:
            centroid = matrix[labels == current].mean(axis=0)
            centroids[current] = centroid / max(np.linalg.norm(centroid), 1e-8)
        others = unique[unique != label]
        distances = [
            1 - float(np.dot(centroids[label], centroids[other]))
            for other in others
        ]
        target = others[int(np.argmin(distances))]
        labels[labels == label] = target
    return labels


def cluster_embeddings(embeddings) -> list[int]:
    import numpy as np
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist

    if len(embeddings) == 1:
        return [1]
    matrix = np.asarray(embeddings, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.maximum(norms, 1e-8)
    distances = pdist(matrix, metric="cosine")
    hierarchy = linkage(distances, method="average")
    labels = fcluster(hierarchy, t=CLUSTER_DISTANCE, criterion="distance")
    labels = merge_small_clusters(matrix, labels)
    return [int(label) for label in labels]


def merge_turns(windows, labels) -> list[SpeakerTurn]:
    names = {}
    turns = []
    for (start, end), label in zip(windows, labels):
        label = int(label)
        if label not in names:
            names[label] = f"Спикер {len(names) + 1}"
        speaker = names[label]
        if turns and turns[-1].speaker == speaker and start <= turns[-1].end + STEP_SECONDS:
            turns[-1] = SpeakerTurn(turns[-1].start, max(turns[-1].end, end), speaker)
        else:
            turns.append(SpeakerTurn(start, end, speaker))
    return turns


class OfflineDiarizer:
    def __init__(self):
        try:
            from resemblyzer import VoiceEncoder
        except ImportError as exc:
            raise DiarizationError(
                "Установите офлайн-зависимости: pip install -r requirements-diarization.txt"
            ) from exc
        device = "cpu"
        try:
            import torch

            if torch.cuda.is_available():
                device = "cuda"
        except Exception:
            pass
        try:
            self.encoder = VoiceEncoder(device=device, verbose=False)
        except Exception as exc:
            if device == "cpu":
                raise DiarizationError(
                    f"Не удалось загрузить локальную модель спикеров: {exc}"
                ) from exc
            try:
                self.encoder = VoiceEncoder(device="cpu", verbose=False)
            except Exception as cpu_exc:
                raise DiarizationError(
                    f"Не удалось загрузить локальную модель спикеров на GPU или CPU: {cpu_exc}"
                ) from cpu_exc

    def diarize(self, wav_path: Path) -> list[SpeakerTurn]:
        import numpy as np

        windows = []
        embeddings = []
        for start, end, audio, rate in iter_audio_windows(wav_path):
            if speech_ratio(audio, rate) < MIN_SPEECH_RATIO:
                continue
            embedding = self.encoder.embed_utterance(normalize_audio(audio))
            if not np.all(np.isfinite(embedding)) or np.linalg.norm(embedding) < 1e-6:
                continue
            windows.append((start, end))
            embeddings.append(embedding)

        if not embeddings:
            return []
        labels = cluster_embeddings(embeddings)
        return merge_turns(windows, labels)
