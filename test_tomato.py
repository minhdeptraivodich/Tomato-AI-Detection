import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import joblib
import numpy as np

import tomato


class TestTomato(unittest.TestCase):
    def test_skip_second_stage(self):
        detector, classifier = Mock(), Mock()
        detector.predict.return_value = ["not_tomato"]
        hsv = tomato.preprocess(np.zeros((80, 90, 3), np.uint8))
        self.assertEqual(tomato.predict((detector, classifier), hsv), "not_tomato")
        classifier.predict.assert_not_called()

    def test_training_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            examples = {}
            for label, color in zip(tomato.LABELS, [(255, 0, 0), (0, 0, 255), (0, 255, 0)]):
                (root / label).mkdir()
                for i in range(10):
                    image = np.zeros((120, 120, 3), np.uint8)
                    if label == "not_tomato":
                        cv2.rectangle(image, (20, 20), (100, 100), color, -1)
                    else:
                        cv2.circle(image, (60, 60), 45, color, -1)
                    image[0, 0] = i
                    cv2.imencode(".png", image)[1].tofile(root / label / f"{i}.png")
                examples[label] = image
            output = root / "models/test.joblib"
            tomato.train(root, output)
            models = joblib.load(output)
            for label, image in examples.items():
                self.assertEqual(tomato.predict(models, tomato.preprocess(image)), label)
