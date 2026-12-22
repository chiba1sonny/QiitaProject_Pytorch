import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from dataset import mydata
from QP_simple.net_made_of_mdl import Classifier


class TutorialTest(unittest.TestCase):
    def test_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "ants"
            folder.mkdir()
            Image.new("L", (8, 8)).save(folder / "a.png")
            (folder / "notes.txt").touch()
            ds = mydata(tmp, "ants")
            self.assertEqual(len(ds), 1)
            self.assertEqual((ds[0][0].mode, ds[0][1]), ("RGB", "ants"))

    def test_backward(self):
        model = Classifier()
        output = model(torch.ones(3, 1000))
        self.assertEqual(tuple(output.shape), (3, 10))
        output.sum().backward()
        self.assertIsNotNone(model.hidden.weight.grad)
