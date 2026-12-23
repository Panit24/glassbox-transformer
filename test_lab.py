import io
import unittest
from unittest.mock import patch
import httpx
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from main import app

client = TestClient(app)


class Tests(unittest.TestCase):
    def test_attention(self):
        d = client.post("/inspect", json={}).json()
        self.assertEqual(d["completion"], "bangkok")
        a = np.array(d["trace"][0]["attention"])
        np.testing.assert_allclose(a.sum(axis=1), 1)
        self.assertFalse(np.triu(a, 1).any())
        self.assertLess(d["training_loss"]["600"], d["training_loss"]["0"])

    def test_code(self):
        result = client.post("/inspect", json={"prompt": "select *"}).json()
        self.assertEqual(result["completion"], "from tickets")

    def test_invalid(self):
        self.assertEqual(client.post("/chat").status_code, 422)
        self.assertEqual(client.post("/chat", files={"photo": ("bad.jpg", b"bad")}).status_code, 422)
        self.assertEqual(client.post("/inspect", json={"prompt": " "}).status_code, 422)

    @patch("main.httpx.post")
    def test_ollama(self, post):
        post.return_value.json.return_value = {"message": {"content": "example"}}
        buf = io.BytesIO()
        Image.new("RGB", (20, 10)).save(buf, "PNG")
        r = client.post("/chat", data={"prompt": "Explain", "code": "print(1)"},
                        files={"photo": ("test.png", buf.getvalue())})
        self.assertEqual(r.json()["image_size"], [20, 10])
        msg = post.call_args.kwargs["json"]["messages"][0]
        self.assertIn("print(1)", msg["content"])
        self.assertTrue(msg["images"][0])
        post.side_effect = httpx.ConnectError("offline")
        self.assertEqual(client.post("/chat", data={"prompt": "hi"}).status_code, 502)
