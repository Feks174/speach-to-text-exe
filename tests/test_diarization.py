import importlib.util
import unittest

from speech_to_text.diarization import SpeakerTurn, cluster_embeddings, merge_turns


class DiarizationTests(unittest.TestCase):
    def test_merge_turns_groups_consecutive_speakers(self):
        windows = [(0.0, 3.0), (1.5, 4.5), (4.5, 7.5)]
        turns = merge_turns(windows, [1, 1, 2])
        self.assertEqual(
            turns,
            [
                SpeakerTurn(0.0, 4.5, "Спикер 1"),
                SpeakerTurn(4.5, 7.5, "Спикер 2"),
            ],
        )

    @unittest.skipIf(importlib.util.find_spec("scipy") is None, "scipy is not installed")
    def test_cluster_embeddings_separates_different_voices(self):
        import numpy as np

        embeddings = np.array(
            [
                [1.0, 0.0],
                [0.9, 0.1],
                [0.0, 1.0],
            ]
        )
        labels = cluster_embeddings(embeddings)
        self.assertEqual(labels[0], labels[1])
        self.assertNotEqual(labels[0], labels[2])


if __name__ == "__main__":
    unittest.main()
