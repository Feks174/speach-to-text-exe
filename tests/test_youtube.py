import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from speech_to_text.core import (
    TranscriptionResult,
    download_youtube_audio,
    is_youtube_url,
    transcribe_url,
)


class FakeYoutubeDL:
    last_options = None

    def __init__(self, options):
        self.options = options
        type(self).last_options = options

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def download(self, urls):
        output = Path(self.options["outtmpl"].replace("%(ext)s", "webm"))
        output.write_bytes(b"audio")


class YouTubeTests(unittest.TestCase):
    def test_youtube_url_validation(self):
        self.assertTrue(is_youtube_url("https://www.youtube.com/watch?v=abc"))
        self.assertTrue(is_youtube_url("https://youtu.be/abc"))
        self.assertFalse(is_youtube_url("https://example.com/watch?v=abc"))
        self.assertFalse(is_youtube_url("not a url"))

    def test_download_youtube_audio_uses_temporary_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.dict(sys.modules, {"yt_dlp": SimpleNamespace(YoutubeDL=FakeYoutubeDL)}):
                result = download_youtube_audio(
                    "https://www.youtube.com/watch?v=abc",
                    Path(temp_dir),
                )
            self.assertEqual(result.suffix, ".webm")
            self.assertEqual(result.read_bytes(), b"audio")

    def test_download_youtube_audio_enables_parallel_download(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.dict(sys.modules, {"yt_dlp": SimpleNamespace(YoutubeDL=FakeYoutubeDL)}):
                download_youtube_audio(
                    "https://www.youtube.com/watch?v=abc",
                    Path(temp_dir),
                )
            options = FakeYoutubeDL.last_options
            self.assertEqual(options["concurrent_fragment_downloads"], 4)
            self.assertEqual(options["http_chunk_size"], 10 * 1024 * 1024)

    def test_transcribe_url_passes_audio_to_transcription(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.mp3"
            destination = Path(temp_dir) / "output.txt"
            source.write_bytes(b"audio")
            expected = TranscriptionResult(str(destination), 1, 1.0)
            with (
                patch("speech_to_text.core.download_youtube_audio", return_value=source),
                patch("speech_to_text.core.transcribe_file", return_value=expected) as transcribe,
            ):
                result = transcribe_url(
                    "https://youtu.be/abc",
                    str(destination),
                    diarize=False,
                )
            self.assertEqual(result, expected)
            transcribe.assert_called_once()
            self.assertEqual(transcribe.call_args.args[0], str(source))
            self.assertFalse(transcribe.call_args.kwargs["diarize"])


if __name__ == "__main__":
    unittest.main()
