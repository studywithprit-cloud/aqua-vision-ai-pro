from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
from src.backend import main


class Predictions(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)
        self.photo = Path("examples/lake-mcdonald.jpg").read_bytes()
        main._masks.clear()
        self.addCleanup(main._masks.clear)

    def test_expiry_and_eviction(self):
        photo = BytesIO()
        Image.new("RGB", (2, 2)).save(photo, "PNG")
        result = dict(mask=np.zeros((2, 2)), score=0, model="test")
        with patch.object(main, "MASK_LIMIT", 1), patch.object(main, "predict_image", return_value=result):
            first, last = [self.send(photo.getvalue()).json()["mask_url"] for _ in range(2)]
        self.assertEqual(self.client.get(first).status_code, 404)
        self.assertEqual(self.client.get(last).headers["cache-control"], "no-store")
        with patch.object(main, "monotonic", return_value=float("inf")):
            self.assertEqual(self.client.get(last).status_code, 404)

    def test_model_error(self):
        with patch.object(main, "predict_image", side_effect=main.ModelNotConfiguredError("/private")):
            response = self.send(self.photo)
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("/private", response.text)

    def send(self, data):
        return self.client.post("/predict",files={"file":("sample.jpg",data,"image/jpeg")})

    def test_validation(self):
        self.assertEqual(self.send(b"broken").status_code,400)
        self.assertEqual(self.client.get("/mask/unknown.png").status_code,404)
        with patch.object(main,"MAX_UPLOAD_BYTES",8):
            self.assertEqual(self.send(self.photo).status_code,413)

    def test_bad_shape(self):
        with patch.object(main, "predict_image",return_value={"mask":np.zeros((2,3)), "score":0.5}):
            self.assertEqual(self.send(self.photo).status_code,500)
        self.assertFalse(main._masks)

    def test_lake(self):
        if not main.configured_checkpoint().is_file():
            self.skipTest("Run python fetch_model.py first")
        response = self.send(self.photo)
        self.assertEqual(response.status_code,200,response.text)
        data = response.json()
        result = self.client.get(data["mask_url"])
        with Image.open(BytesIO(result.content)) as image:
            mask = np.array(image)
        with Image.open("examples/lake-mcdonald-mask.png") as reference:
            expected = np.array(reference.convert("L"))
        self.assertEqual(mask.shape,expected.shape)
        agreement = float(np.mean(mask==expected))
        print("Water fraction",data["water_fraction"],"Reference agreement",agreement)
        self.assertAlmostEqual(data["water_fraction"],np.mean(mask>0))
        self.assertGreater(agreement,0.99)

    def test_reject_multiple_frames(self):
        buf = BytesIO()
        Image.new("RGB", (12, 12), "red").save(
            buf, format="PNG", save_all=True,
            append_images=[Image.new("RGB", (12, 12), "blue")])
        self.assertEqual(self.send(buf.getvalue()).status_code, 415)
