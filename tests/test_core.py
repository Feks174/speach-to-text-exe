import importlib.util
import importlib.util
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from speech_to_text.core import (
    DEFAULT_DIARIZE,
    DEFAULT_MODEL_SIZE,
    Segment,
    TranscriptionCancelled,
    chunk_ranges,
    format_segment,
    format_timestamp,
    read_chunk,
    resolve_model_path,
    select_speaker,
    transcribe_chunk,
    transcribe_file,
    use_fast_mode,
)


class CoreTests(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(DEFAULT_MODEL_SIZE, "medium")
        self.assertTrue(DEFAULT_DIARIZE)

    def test_resolve_bundled_model_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir) / "models" / "medium"
            model_dir.mkdir(parents=True)
            (model_dir / "model.bin").write_bytes(b"model")
            with (
                patch("speech_to_text.core.sys.frozen", True, create=True),
                patch("speech_to_text.core.sys._MEIPASS", temp_dir, create=True),
            ):
                self.assertEqual(resolve_model_path("medium"), str(model_dir))

    def test_fast_mode_threshold(self):
        self.assertFalse(use_fast_mode(3599))
        self.assertTrue(use_fast_mode(3600))

    def test_transcribe_chunk_beam_size(self):
        class FakeModel:
            def transcribe(self, audio, **kwargs):
                self.kwargs = kwargs
                return [], None

        model = FakeModel()
        transcribe_chunk(model, object(), fast=True)
        self.assertEqual(model.kwargs["beam_size"], 1)
        transcribe_chunk(model, object())
        self.assertEqual(model.kwargs["beam_size"], 5)

    def test_format_timestamp(self):
        self.assertEqual(format_timestamp(0), "00:00:00")
        self.assertEqual(format_timestamp(65.9), "00:01:05")
        self.assertEqual(format_timestamp(3661), "01:01:01")

    def test_format_segment(self):
        segment = Segment(65.9, 70, " Привет,\nкак дела? ", "Спикер 1")
        self.assertEqual(
            format_segment(segment),
            "[00:01:05] Спикер 1: Привет, как дела?\n",
        )

    def test_chunk_ranges_single_chunk(self):
        self.assertEqual(chunk_ranges(100), [(0.0, 100.0, 0.0, 100.0)])

    def test_chunk_ranges_cover_long_audio(self):
        ranges = chunk_ranges(1200, chunk_seconds=600, overlap_seconds=30)
        self.assertEqual(ranges[0][0], 0)
        self.assertEqual(ranges[-1][1], 1200)
        for previous, current in zip(ranges, ranges[1:]):
            self.assertLess(current[0], previous[1])
            self.assertAlmostEqual(previous[3], current[2])

    def test_chunk_ranges_reject_invalid_values(self):
        with self.assertRaises(ValueError):
            chunk_ranges(0)
        with self.assertRaises(ValueError):
            chunk_ranges(100, chunk_seconds=10, overlap_seconds=10)

    def test_select_speaker_uses_largest_overlap(self):
        turns = [
            SimpleNamespace(start=0, end=10, speaker="Спикер 1"),
            SimpleNamespace(start=10, end=20, speaker="Спикер 2"),
        ]
        self.assertEqual(select_speaker(turns, 12, 18), "Спикер 2")
        self.assertIsNone(select_speaker(turns, 30, 40))

    @unittest.skipIf(importlib.util.find_spec("numpy") is None, "numpy is not installed")
    def test_read_chunk(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "audio.wav"
            with wave.open(str(path), "wb") as target:
                target.setnchannels(1)
                target.setsampwidth(2)
                target.setframerate(16000)
                target.writeframes(b"\x00\x00" * 16000)
            audio = read_chunk(path, 0, 1)
            self.assertEqual(len(audio), 16000)

    def test_transcribe_file_writes_txt(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "input.mp3"
            destination = Path(temp_dir) / "output.txt"
            source.write_bytes(b"test")

            def create_wav(_, output_path):
                with wave.open(str(output_path), "wb") as target:
                    target.setnchannels(1)
                    target.setsampwidth(2)
                    target.setframerate(16000)
                    target.writeframes(b"\x00\x00" * 16000)

            with (
                patch("speech_to_text.core.convert_to_wav", side_effect=create_wav),
                patch("speech_to_text.core.load_model", return_value=object()),
                patch("speech_to_text.core.read_chunk", return_value=object()),
                patch(
                    "speech_to_text.core.transcribe_chunk",
                    return_value=[(0.0, 0.5, "Привет")],
                ),
            ):
                result = transcribe_file(str(source), str(destination), diarize=False)

            self.assertEqual(result.segments, 1)
            self.assertEqual(destination.read_text(encoding="utf-8"), "[00:00:00] Привет\n")

    def test_transcribe_file_falls_back_to_cpu_on_cuda_error(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "input.mp3"
            destination = Path(temp_dir) / "output.txt"
            source.write_bytes(b"test")

            def create_wav(_, output_path):
                with wave.open(str(output_path), "wb") as target:
                    target.setnchannels(1)
                    target.setsampwidth(2)
                    target.setframerate(16000)
                    target.writeframes(b"\x00\x00" * 16000)

            class CudaModel:
                def transcribe(self, audio, **kwargs):
                    raise RuntimeError(
                        "Library cublas64_12.dll is not found or cannot be loaded"
                    )

            class CpuModel:
                def transcribe(self, audio, **kwargs):
                    return [
                        SimpleNamespace(start=0.0, end=0.5, text="Привет")
                    ], None

            with (
                patch("speech_to_text.core.convert_to_wav", side_effect=create_wav),
                patch(
                    "speech_to_text.core.load_model",
                    side_effect=[CudaModel(), CpuModel()],
                ) as load_model,
                patch("speech_to_text.core.read_chunk", return_value=object()),
            ):
                result = transcribe_file(str(source), str(destination), diarize=False)

            self.assertEqual(result.segments, 1)
            self.assertEqual(load_model.call_count, 2)
            self.assertTrue(load_model.call_args_list[1].kwargs["force_cpu"])
            self.assertEqual(
                destination.read_text(encoding="utf-8"),
                "[00:00:00] Привет\n",
            )

    def test_transcribe_file_writes_speaker(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "input.mp4"
            destination = Path(temp_dir) / "output.txt"
            source.write_bytes(b"test")

            def create_wav(_, output_path):
                with wave.open(str(output_path), "wb") as target:
                    target.setnchannels(1)
                    target.setsampwidth(2)
                    target.setframerate(16000)
                    target.writeframes(b"\x00\x00" * 16000)

            class FakeDiarizer:
                def diarize(self, _):
                    return [SimpleNamespace(start=0, end=1, speaker="Спикер 1")]

            with (
                patch("speech_to_text.core.convert_to_wav", side_effect=create_wav),
                patch("speech_to_text.core.load_model", return_value=object()),
                patch("speech_to_text.core.read_chunk", return_value=object()),
                patch(
                    "speech_to_text.core.transcribe_chunk",
                    return_value=[(0.0, 0.5, "Привет")],
                ),
                patch(
                    "speech_to_text.diarization.OfflineDiarizer",
                    return_value=FakeDiarizer(),
                ) as diarizer,
            ):
                result = transcribe_file(
                    str(source),
                    str(destination),
                    diarize=True,
                )

            diarizer.assert_called_once_with()
            self.assertEqual(result.segments, 1)
            self.assertEqual(
                destination.read_text(encoding="utf-8"),
                "[00:00:00] Спикер 1: Привет\n",
            )

    def test_cancelled_task_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "input.mp3"
            destination = Path(temp_dir) / "output.txt"
            source.write_bytes(b"test")
            with patch("speech_to_text.core.convert_to_wav") as convert:
                with self.assertRaises(TranscriptionCancelled):
                    transcribe_file(
                        str(source),
                        str(destination),
                        cancel_event=SimpleNamespace(is_set=lambda: True),
                    )
            convert.assert_not_called()
            self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()
