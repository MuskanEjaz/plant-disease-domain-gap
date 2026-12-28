import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
from io import BytesIO
from PIL import Image
import numpy as np
import classical as ml


class TestClassical(unittest.TestCase):
    def test_manifests(self):
        for healthy, sizes in [(False, (9796, 1729, 2757, 530)), (True, (13165, 2324, 3755, 742))]:
            lab, wild = ml.manifests(healthy)
            self.assertEqual(tuple((lab.split == s).sum() for s in ("train", "val", "test"))
                             + (len(wild),), sizes)
            self.assertEqual(set(lab.label), set(wild.label))

    def test_field_audit(self):
        rng = np.random.default_rng(5)
        with TemporaryDirectory() as tmp, patch.object(ml, "DOC", Path(tmp)):
            for split, count in [("train", 6), ("test", 1)]:
                for name in ml.MAPPING:
                    folder = Path(tmp) / split / name
                    folder.mkdir(parents=True)
                    for i in range(count):
                        pixels = rng.integers(0, 256, (20, 20), dtype=np.uint8)
                        Image.fromarray(pixels).save(folder / f"{i}.png")
            (Path(tmp) / "train" / name / "copy.png").write_bytes((folder / "0.png").read_bytes())
            train, val, test = ml.field_splits(set())
            self.assertEqual((len(train), len(val), len(test)), (57, 15, 12))

    def test_pipeline(self):
        rng = np.random.default_rng(42)
        vectors = []
        for i in range(72):
            buf = BytesIO()
            pixels = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(buf, format="PNG")
            vectors.append(ml.features(buf.getvalue()))
        self.assertEqual(np.shape(vectors), (72, 46))
        chunks = [(x, np.arange(12)) for x in np.split(np.array(vectors), 6)]
        for field in (chunks[3:], None):
            with TemporaryDirectory() as tmp:
                frame = ml.pd.DataFrame({"path": [str(i) for i in range(12)]})
                images = {name:(frame, lambda _:buf.getvalue()) for name in ("PlantVillage","PlantDoc","PlantWild")}
                results = ml.evaluate(chunks[:3], field, chunks[-1], Path(tmp), images)
                prefix = Path(tmp) / "lab_logistic_PlantVillage"
                for suffix in ("_classes.csv","_errors.csv","_confidence.csv","_heatmap.png","_mistakes.png"):
                    self.assertTrue(Path(str(prefix)+suffix).is_file())
                self.assertEqual(ml.pd.read_csv(str(prefix)+"_classes.csv").support.sum(),12)
                self.assertAlmostEqual(ml.pd.read_csv(Path(tmp)/"lab_forest_importance.csv").importance.sum(),1)
                self.assertTrue(results.macro_f1.between(0, 1).all())
                self.assertEqual(results.selected.sum(), 3 if field else 2)
                self.assertEqual(len(ml.pd.read_csv(Path(tmp) / "validation.csv")), 6 if field else 3)
