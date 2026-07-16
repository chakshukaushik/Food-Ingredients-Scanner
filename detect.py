"""
Vercel Python Serverless Function
POST /api/detect

Accepts a base64-encoded food photo and returns:
  - a guessed dish name (food image classification)
  - a list of likely ingredients with confidence scores (CLIP zero-shot
    image classification against a curated ingredient vocabulary)

Both inferences run on Hugging Face's free Inference API, so this function
stays tiny (just the `requests` library) and fits comfortably inside
Vercel's serverless function size limits.

Environment variable required:
  HF_API_TOKEN  - a free Hugging Face access token (https://huggingface.co/settings/tokens)
"""

import os
import json
import base64
import binascii
import traceback
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler

import requests

HF_API_TOKEN = os.environ.get("HF_API_TOKEN", "")

DISH_MODEL = "nateraw/food"
ZERO_SHOT_MODEL = "openai/clip-vit-base-patch32"
HF_BASE_URL = "https://api-inference.huggingface.co/models"

REQUEST_TIMEOUT = 15  # seconds per HF call; the two calls run in parallel (see below)

# Curated ingredient vocabulary used for zero-shot matching.
# Feel free to extend this list — it is intentionally broad but not
# exhaustive, since huge candidate lists slow down zero-shot inference.
INGREDIENT_VOCAB = [
    # Vegetables
    "tomato", "onion", "garlic", "bell pepper", "carrot", "broccoli",
    "spinach", "lettuce", "cucumber", "potato", "sweet potato", "zucchini",
    "mushroom", "corn", "peas", "cabbage", "cauliflower", "eggplant",
    "avocado", "chili pepper", "ginger", "green beans", "asparagus",
    "beetroot", "celery",
    # Fruits
    "lemon", "lime", "apple", "banana", "strawberry", "blueberry",
    "orange", "mango", "pineapple", "grapes", "pomegranate", "watermelon",
    # Proteins
    "chicken", "beef", "pork", "bacon", "shrimp", "salmon", "tuna", "egg",
    "tofu", "sausage", "ham", "turkey", "lamb",
    # Dairy
    "cheese", "mozzarella cheese", "parmesan cheese", "butter", "milk",
    "cream", "yogurt",
    # Grains & starches
    "rice", "pasta", "bread", "noodles", "quinoa", "oats", "flour",
    "tortilla",
    # Legumes & nuts
    "black beans", "chickpeas", "lentils", "peanuts", "almonds",
    "walnuts", "cashews",
    # Herbs & spices
    "basil", "parsley", "cilantro", "mint", "rosemary", "thyme",
    "black pepper", "cinnamon", "paprika", "cumin", "chili flakes",
    "salt",
    # Condiments & extras
    "olive oil", "soy sauce", "vinegar", "honey", "mustard", "mayonnaise",
    "ketchup", "chocolate", "sugar", "vanilla",
]


def _cors_headers():
    return {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type",
    }


def _hf_headers(content_type=None):
    headers = {}
    if HF_API_TOKEN:
        headers["Authorization"] = f"Bearer {HF_API_TOKEN}"
    if content_type:
        headers["Content-Type"] = content_type
    return headers


def _decode_image(data_url_or_b64):
    """Strip an optional data: URL prefix and return raw image bytes."""
    if "," in data_url_or_b64 and data_url_or_b64.strip().startswith("data:"):
        data_url_or_b64 = data_url_or_b64.split(",", 1)[1]
    try:
        return base64.b64decode(data_url_or_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 image data") from exc


def _classify_dish(image_bytes):
    """Best-effort dish name guess. Never raises — returns None on failure."""
    try:
        resp = requests.post(
            f"{HF_BASE_URL}/{DISH_MODEL}",
            headers=_hf_headers("application/octet-stream"),
            data=image_bytes,
            timeout=REQUEST_TIMEOUT,
        )
        if resp.status_code != 200:
            return None
        result = resp.json()
        if isinstance(result, list) and result:
            top = max(result, key=lambda r: r.get("score", 0))
            label = top.get("label", "").replace("_", " ").title()
            return {"label": label, "score": round(top.get("score", 0), 4)}
    except requests.RequestException:
        return None
    return None


def _detect_ingredients(image_bytes):
    """Zero-shot classify the image against INGREDIENT_VOCAB using CLIP."""
    b64_image = base64.b64encode(image_bytes).decode("utf-8")
    payload = {
        "inputs": b64_image,
        "parameters": {"candidate_labels": INGREDIENT_VOCAB},
    }
    resp = requests.post(
        f"{HF_BASE_URL}/{ZERO_SHOT_MODEL}",
        headers=_hf_headers("application/json"),
        data=json.dumps(payload),
        timeout=REQUEST_TIMEOUT,
    )

    if resp.status_code == 503:
        raise RuntimeError(
            "The AI model is warming up on Hugging Face's servers. "
            "This happens on the first request — please try again in about 20 seconds."
        )
    if resp.status_code == 401:
        raise RuntimeError(
            "Hugging Face rejected the request (invalid or missing HF_API_TOKEN). "
            "Set a valid token in your Vercel project's environment variables."
        )
    if resp.status_code != 200:
        raise RuntimeError(f"Hugging Face API error ({resp.status_code}): {resp.text[:200]}")

    result = resp.json()
    if not isinstance(result, list):
        raise RuntimeError("Unexpected response shape from the ingredient model.")

    result = sorted(result, key=lambda r: r.get("score", 0), reverse=True)

    threshold = 0.045
    filtered = [r for r in result if r.get("score", 0) >= threshold]
    if len(filtered) < 5:
        filtered = result[:8]

    return [
        {"ingredient": r["label"], "confidence": round(r["score"], 4)}
        for r in filtered[:15]
    ]


class handler(BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        self.send_response(204)
        for k, v in _cors_headers().items():
            self.send_header(k, v)
        self.end_headers()

    def do_GET(self):
        self._send_json(200, {
            "status": "ok",
            "message": "POST a JSON body {\"image\": \"<base64>\"} to this endpoint.",
        })

    def do_POST(self):
        # Everything is wrapped so that no matter what goes wrong, we always
        # write back a JSON body. An unhandled exception here would otherwise
        # cause Vercel to return an empty response, which breaks res.json()
        # on the client with "Unexpected end of JSON input".
        try:
            self._handle_detect()
        except Exception:  # noqa: BLE001 - last-resort safety net
            traceback.print_exc()
            self._send_json(500, {
                "error": "The scanner hit an unexpected server error. Please try again."
            })

    def _handle_detect(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw_body = self.rfile.read(length) if length else b""
            body = json.loads(raw_body or "{}")
        except (ValueError, json.JSONDecodeError):
            self._send_json(400, {"error": "Request body must be valid JSON."})
            return

        image_field = body.get("image")
        if not image_field:
            self._send_json(400, {"error": "Missing 'image' field (base64-encoded photo)."})
            return

        try:
            image_bytes = _decode_image(image_field)
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return

        if len(image_bytes) > 6 * 1024 * 1024:
            self._send_json(413, {"error": "Image too large. Please use a photo under 6MB."})
            return

        # Run both Hugging Face calls concurrently instead of back-to-back.
        # This roughly halves total wall-clock time, which matters a lot on
        # Vercel's default 10s function timeout (Hobby plan without Fluid
        # Compute) — two sequential 15s-timeout calls would almost always
        # get killed mid-flight and return an empty body to the client.
        with ThreadPoolExecutor(max_workers=2) as pool:
            ingredients_future = pool.submit(_detect_ingredients, image_bytes)
            dish_future = pool.submit(_classify_dish, image_bytes)

            try:
                ingredients = ingredients_future.result()
            except RuntimeError as exc:
                self._send_json(502, {"error": str(exc)})
                return
            except requests.RequestException:
                self._send_json(502, {"error": "Could not reach the Hugging Face inference API."})
                return

            dish = dish_future.result()  # _classify_dish never raises

        self._send_json(200, {
            "dish": dish,
            "ingredients": ingredients,
        })

    def _send_json(self, status, payload):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        for k, v in _cors_headers().items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode("utf-8"))
