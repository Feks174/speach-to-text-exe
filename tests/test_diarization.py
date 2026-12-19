import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from speech_to_text.diarization import SpeakerDiarizer, safe_error


class FakeDiarization:
    def itertracks(self, yield_label=True):
        return iter(
            [
                (SimpleNamespace(start=0, end=2), None, "first"),
                (SimpleNamespace(start=2, end=4), None, "second"),
                (SimpleNamespace(start=4, end=6), None, "first"),
            ]
        )


class FakePipeline:
    def __call__(self, _):
        return FakeDiarization()


class DiarizationTests(unittest.TestCase):
    def test_speaker_labels_are_consistent(self):
        diarizer = SpeakerDiarizer.__new__(SpeakerDiarizer)
        diarizer.pipeline = FakePipeline()
        turns = diarizer.diarize(Path("audio.wav"))
        self.assertEqual(
            [turn.speaker for turn in turns],
            ["Спикер 1", "Спикер 2", "Спикер 1"],
        )

    def test_token_is_hidden_from_errors(self):
        with patch.dict(os.environ, {"HF_TOKEN": "secret-token"}):
            self.assertEqual(safe_error(Exception("secret-token")), "***")
        self.assertEqual(safe_error(Exception("secret-token"), "secret-token"), "***")


if __name__ == "__main__":
    unittest.main()
