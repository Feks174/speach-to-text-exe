from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str
    speaker: str | None = None


@dataclass(frozen=True)
class TranscriptionResult:
    output_path: str
    segments: int
    duration: float


class TranscriptionError(RuntimeError):
    pass


class CudaTranscriptionError(TranscriptionError):
    pass


class TranscriptionCancelled(RuntimeError):
    pass


ProgressCallback = Callable[[str, float], None]
DEFAULT_MODEL_SIZE = "medium"
DEFAULT_DIARIZE = True
FAST_MODE_THRESHOLD_SECONDS = 3600.0
AUDIO_EXTENSIONS = {".mp3", ".mp4", ".m4a", ".webm", ".opus", ".ogg", ".wav", ".flac"}


def format_timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_segment(segment: Segment) -> str:
    text = " ".join(segment.text.split())
    speaker = f"{segment.speaker}: " if segment.speaker else ""
    return f"[{format_timestamp(segment.start)}] {speaker}{text}\n"


def chunk_ranges(
    duration: float,
    chunk_seconds: float = 600.0,
    overlap_seconds: float = 30.0,
) -> list[tuple[float, float, float, float]]:
    if duration <= 0:
        raise ValueError("Длительность аудио должна быть положительной")
    if overlap_seconds < 0 or chunk_seconds <= overlap_seconds:
        raise ValueError("Некорректные параметры кусков")

    ranges = []
    start = 0.0
    while start < duration:
        end = min(duration, start + chunk_seconds)
        keep_start = 0.0 if not ranges else start + overlap_seconds / 2
        keep_end = duration if end >= duration else end - overlap_seconds / 2
        ranges.append((start, end, keep_start, keep_end))
        if end >= duration:
            break
        start = end - overlap_seconds
    return ranges


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as source:
        return source.getnframes() / source.getframerate()


def ffmpeg_executable() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        executable = shutil.which("ffmpeg")
        if executable:
            return executable
        raise TranscriptionError(
            "FFmpeg не найден. Установите requirements.txt или добавьте ffmpeg в PATH."
        )


def convert_to_wav(input_path: Path, output_path: Path) -> None:
    command = [
        ffmpeg_executable(),
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        errors="replace",
    )
    if completed.returncode != 0:
        lines = completed.stderr.strip().splitlines()
        detail = lines[-1] if lines else "неизвестная ошибка"
        raise TranscriptionError(f"FFmpeg не смог прочитать файл: {detail}")


def read_chunk(path: Path, start: float, end: float):
    with wave.open(str(path), "rb") as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise TranscriptionError("Временный WAV имеет неподдерживаемый формат")
        rate = source.getframerate()
        source.setpos(max(0, int(start * rate)))
        frames = source.readframes(max(1, int((end - start) * rate)))

    try:
        import numpy as np
    except ImportError as exc:
        raise TranscriptionError("Не установлен numpy. Установите requirements.txt.") from exc

    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0


def resolve_model_path(model_size: str) -> str:
    if getattr(sys, "frozen", False):
        base = Path(sys._MEIPASS)
    else:
        base = Path(__file__).resolve().parent.parent
    candidate = base / "models" / model_size
    if (candidate / "model.bin").is_file():
        return str(candidate)
    return model_size


def model_device_and_compute() -> tuple[str, str]:
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def cpu_thread_count() -> int:
    return max(1, min(8, os.cpu_count() or 4))


def use_fast_mode(duration: float) -> bool:
    return duration >= FAST_MODE_THRESHOLD_SECONDS


def is_cuda_error(error: Exception) -> bool:
    message = str(error).lower()
    return any(
        marker in message
        for marker in ("cublas", "cuda", "cudnn", "cufft", "curand", "cusparse")
    )


def load_model(model_size: str, force_cpu: bool = False):
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise TranscriptionError(
            "Не установлен faster-whisper. Установите requirements.txt."
        ) from exc

    model_path = resolve_model_path(model_size)
    if force_cpu:
        device, compute_type = "cpu", "int8"
    else:
        device, compute_type = model_device_and_compute()
    options = {"device": device, "compute_type": compute_type}
    if device == "cpu":
        options["cpu_threads"] = cpu_thread_count()
    try:
        return WhisperModel(model_path, **options)
    except Exception as exc:
        if device == "cpu":
            raise TranscriptionError(
                f"Не удалось загрузить модель {model_size}: {exc}"
            ) from exc
        try:
            return WhisperModel(
                model_path,
                device="cpu",
                compute_type="int8",
                cpu_threads=cpu_thread_count(),
            )
        except Exception as cpu_exc:
            raise TranscriptionError(
                f"Не удалось загрузить модель {model_size} на GPU или CPU: {cpu_exc}"
            ) from cpu_exc


def transcribe_chunk(model, audio, fast: bool = False) -> list[tuple[float, float, str]]:
    try:
        segments, _ = model.transcribe(
            audio,
            beam_size=1 if fast else 5,
            vad_filter=True,
            word_timestamps=False,
        )
        result = []
        for segment in segments:
            text = " ".join(segment.text.split())
            if text:
                result.append((segment.start, segment.end, text))
        return result
    except Exception as exc:
        message = f"Ошибка распознавания речи: {exc}"
        if is_cuda_error(exc):
            raise CudaTranscriptionError(message) from exc
        raise TranscriptionError(message) from exc


def select_speaker(turns, start: float, end: float) -> str | None:
    best_speaker = None
    best_overlap = 0.0
    for turn in turns:
        overlap = min(end, turn.end) - max(start, turn.start)
        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = turn.speaker
    return best_speaker


def check_cancelled(cancel_event) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise TranscriptionCancelled()


def notify(callback: ProgressCallback | None, message: str, percent: float) -> None:
    if callback is not None:
        callback(message, max(0.0, min(100.0, percent)))


def transcribe_file(
    input_path: str,
    output_path: str,
    model_size: str = DEFAULT_MODEL_SIZE,
    diarize: bool = DEFAULT_DIARIZE,
    progress_callback: ProgressCallback | None = None,
    cancel_event=None,
    chunk_seconds: float = 600.0,
    overlap_seconds: float = 30.0,
) -> TranscriptionResult:
    source = Path(input_path)
    destination = Path(output_path)

    if not source.is_file():
        raise TranscriptionError(f"Файл не найден: {source}")
    if source.suffix.lower() not in AUDIO_EXTENSIONS:
        raise TranscriptionError("Неподдерживаемый аудио- или видеофайл")
    if destination.suffix.lower() != ".txt":
        raise TranscriptionError("Выходной файл должен иметь расширение .txt")

    check_cancelled(cancel_event)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    os.close(descriptor)

    try:
        with tempfile.TemporaryDirectory(prefix="speech_to_text_") as temp_dir:
            wav_path = Path(temp_dir) / "audio.wav"
            notify(progress_callback, "Конвертация аудио...", 2)
            convert_to_wav(source, wav_path)
            check_cancelled(cancel_event)

            duration = wav_duration(wav_path)
            fast_mode = use_fast_mode(duration)
            ranges = chunk_ranges(duration, chunk_seconds, overlap_seconds)
            turns = []

            if diarize:
                notify(progress_callback, "Определение спикеров...", 5)
                from .diarization import OfflineDiarizer

                turns = OfflineDiarizer().diarize(wav_path)
                check_cancelled(cancel_event)

            mode = "ускоренный" if fast_mode else "стандартный"
            notify(progress_callback, f"Загрузка модели {model_size} ({mode} режим)...", 10)
            model = load_model(model_size)
            check_cancelled(cancel_event)

            segment_count = 0
            cuda_fallback_attempted = False
            with open(temporary_name, "w", encoding="utf-8") as output:
                for index, (start, end, keep_start, keep_end) in enumerate(ranges):
                    check_cancelled(cancel_event)
                    audio = read_chunk(wav_path, start, end)
                    try:
                        recognized = transcribe_chunk(model, audio, fast=fast_mode)
                    except CudaTranscriptionError:
                        if cuda_fallback_attempted:
                            raise
                        cuda_fallback_attempted = True
                        notify(
                            progress_callback,
                            "GPU недоступен. Переключаюсь на CPU...",
                            10 + 90 * index / len(ranges),
                        )
                        model = load_model(model_size, force_cpu=True)
                        check_cancelled(cancel_event)
                        recognized = transcribe_chunk(model, audio, fast=fast_mode)

                    for relative_start, relative_end, text in recognized:
                        absolute_start = start + relative_start
                        absolute_end = start + relative_end
                        midpoint = (absolute_start + absolute_end) / 2
                        if midpoint < keep_start or midpoint >= keep_end:
                            continue
                        speaker = (
                            select_speaker(turns, absolute_start, absolute_end)
                            if turns
                            else None
                        )
                        output.write(
                            format_segment(
                                Segment(
                                    start=absolute_start,
                                    end=absolute_end,
                                    text=text,
                                    speaker=speaker,
                                )
                            )
                        )
                        segment_count += 1

                    percent = 10 + 90 * (index + 1) / len(ranges)
                    notify(
                        progress_callback,
                        f"Обработка части {index + 1} из {len(ranges)}",
                        percent,
                    )

        os.replace(temporary_name, destination)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise

    return TranscriptionResult(
        output_path=str(destination),
        segments=segment_count,
        duration=duration,
    )


def is_youtube_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    host = (parsed.hostname or "").lower()
    return parsed.scheme in {"http", "https"} and (
        host == "youtu.be"
        or host == "youtube.com"
        or host.endswith(".youtube.com")
    )


def download_youtube_audio(
    url: str,
    destination_dir: Path,
    progress_callback: ProgressCallback | None = None,
    cancel_event=None,
) -> Path:
    if not is_youtube_url(url):
        raise TranscriptionError("Укажите корректную публичную YouTube-ссылку")
    try:
        from yt_dlp import YoutubeDL
    except ImportError as exc:
        raise TranscriptionError("Для YouTube установите yt-dlp") from exc

    destination_dir = Path(destination_dir)
    output_template = str(destination_dir / "audio.%(ext)s")

    def progress_hook(status) -> None:
        check_cancelled(cancel_event)
        if status.get("status") == "downloading":
            total = status.get("total_bytes") or status.get("total_bytes_estimate")
            downloaded = status.get("downloaded_bytes", 0)
            if total:
                notify(
                    progress_callback,
                    "Скачивание видео с YouTube...",
                    20 * downloaded / total,
                )
        elif status.get("status") == "finished":
            notify(progress_callback, "Видео скачано. Подготовка audio...", 20)

    options = {
        "format": "bestaudio/best",
        "outtmpl": output_template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "retries": 3,
        "socket_timeout": 30,
        "concurrent_fragment_downloads": 4,
        "http_chunk_size": 10 * 1024 * 1024,
        "progress_hooks": [progress_hook],
    }
    try:
        with YoutubeDL(options) as downloader:
            downloader.download([url])
    except TranscriptionCancelled:
        raise
    except Exception as exc:
        raise TranscriptionError(f"Не удалось скачать видео: {exc}") from exc

    files = [
        path
        for path in destination_dir.iterdir()
        if path.is_file() and path.suffix.lower() not in {".part", ".ytdl", ".json"}
    ]
    if not files:
        raise TranscriptionError("YouTube не вернул аудиофайл для транскрипции")
    return max(files, key=lambda path: path.stat().st_size)


def transcribe_url(
    url: str,
    output_path: str,
    model_size: str = DEFAULT_MODEL_SIZE,
    diarize: bool = DEFAULT_DIARIZE,
    progress_callback: ProgressCallback | None = None,
    cancel_event=None,
    chunk_seconds: float = 600.0,
    overlap_seconds: float = 30.0,
) -> TranscriptionResult:
    if not is_youtube_url(url):
        raise TranscriptionError("Укажите корректную публичную YouTube-ссылку")
    destination = Path(output_path)
    if destination.suffix.lower() != ".txt":
        raise TranscriptionError("Выходной файл должен иметь расширение .txt")

    with tempfile.TemporaryDirectory(prefix="speech_youtube_") as temp_dir:
        audio_path = download_youtube_audio(
            url,
            Path(temp_dir),
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )

        def transcription_progress(message: str, percent: float) -> None:
            notify(progress_callback, message, 20 + percent * 0.8)

        return transcribe_file(
            str(audio_path),
            str(destination),
            model_size=model_size,
            diarize=diarize,
            progress_callback=transcription_progress,
            cancel_event=cancel_event,
            chunk_seconds=chunk_seconds,
            overlap_seconds=overlap_seconds,
        )
