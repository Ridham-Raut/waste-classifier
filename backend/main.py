"""
Waste classification API (FastAPI)

Endpoints
    GET  /health    -> is the server up and the model loaded?
    POST /predict   -> upload an image (form field "file"), get the category + confidence

Run (from the backend/ folder):
    pip install -r requirements.txt
    uvicorn main:app --reload --port 8000

Then open http://localhost:8000 for the website (served from ../frontend),
or http://localhost:8000/docs to test the API directly.

Configuration (environment variables, all optional)
    MODEL_PATH          path to the model            default: first .keras/.h5 file in models/
    LABELS_PATH         JSON list of class names     default: models/labels.json
    PREPROCESS          auto | none | zero_one | minus_one_one     default: auto
    ALLOWED_ORIGINS     comma-separated frontend URLs for CORS     default: *
    CONFIDENCE_THRESHOLD  below this, "low_confidence" is true     default: 0.6
"""

import io
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # quieter TensorFlow logs
import tensorflow as tf  # noqa: E402  (import after setting the log level)

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger("waste-api")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
FRONTEND_DIR = Path(os.getenv("FRONTEND_DIR", BASE_DIR.parent / "frontend"))


def find_model_path() -> Path:
    """Use MODEL_PATH if set; otherwise pick up whatever model is in backend/models/."""
    if os.getenv("MODEL_PATH"):
        return Path(os.environ["MODEL_PATH"])
    for name in ("waste_model.keras", "waste_classifier.keras", "waste_classifier.h5", "waste_model.h5"):
        if (MODELS_DIR / name).exists():
            return MODELS_DIR / name
    others = sorted(MODELS_DIR.glob("*.keras")) + sorted(MODELS_DIR.glob("*.h5"))
    return others[0] if others else MODELS_DIR / "waste_model.keras"


MODEL_PATH = find_model_path()
LABELS_PATH = Path(os.getenv("LABELS_PATH", BASE_DIR / "models" / "labels.json"))
PREPROCESS = os.getenv("PREPROCESS", "auto").lower()
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.6"))

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}

# Used only if labels.json is missing. Keras' image_dataset_from_directory sorts
# class folders alphabetically, so this matches the usual training order.
DEFAULT_LABELS = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


# ---------------------------------------------------------------------------
# Model wrapper
# ---------------------------------------------------------------------------
class WasteClassifier:
    def __init__(self, model_path: Path, labels_path: Path, preprocess: str):
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. Put your model there or set MODEL_PATH."
            )
        log.info("Loading model from %s ...", model_path)
        self.model = tf.keras.models.load_model(model_path, compile=False)

        # Read the expected input size straight from the model, e.g. (None, 224, 224, 3).
        _, height, width, channels = self.model.input_shape
        self.input_size = (int(width), int(height))
        self.channels = int(channels)

        self.labels = self._load_labels(labels_path)
        num_outputs = int(self.model.output_shape[-1])
        if len(self.labels) != num_outputs:
            raise ValueError(
                f"labels.json has {len(self.labels)} classes but the model outputs {num_outputs}."
            )

        self.preprocess = self._resolve_preprocess(preprocess)
        log.info(
            "Model ready: input %sx%s, %d classes %s, preprocessing=%s",
            width, height, num_outputs, self.labels, self.preprocess,
        )

        # Warm-up: the first prediction is slow, so do it now instead of on a user's request.
        self.model.predict(np.zeros((1, height, width, channels), dtype=np.float32), verbose=0)

    @staticmethod
    def _load_labels(labels_path: Path):
        if labels_path.exists():
            with open(labels_path) as f:
                return json.load(f)
        log.warning("%s not found, using default labels %s", labels_path, DEFAULT_LABELS)
        return DEFAULT_LABELS

    def _resolve_preprocess(self, mode: str) -> str:
        """Pixel normalisation must match what was used in training.

        auto:  if the model already contains a Rescaling layer (like the train.py
               model does), feed raw 0-255 pixels; otherwise scale to 0-1.
        none:  raw 0-255 pixels
        zero_one:       pixels / 255           -> [0, 1]
        minus_one_one:  pixels / 127.5 - 1     -> [-1, 1]  (MobileNetV2 style)
        """
        if mode != "auto":
            if mode not in {"none", "zero_one", "minus_one_one"}:
                raise ValueError(f"Unknown PREPROCESS value: {mode}")
            return mode
        has_rescaling = any(
            isinstance(layer, tf.keras.layers.Rescaling) for layer in self._all_layers(self.model)
        )
        return "none" if has_rescaling else "zero_one"

    @classmethod
    def _all_layers(cls, model):
        for layer in model.layers:
            yield layer
            if hasattr(layer, "layers"):  # nested models / Sequential blocks
                yield from cls._all_layers(layer)

    def prepare_image(self, image_bytes: bytes) -> np.ndarray:
        """bytes -> (1, H, W, C) float32 array ready for the model."""
        img = Image.open(io.BytesIO(image_bytes))
        img = ImageOps.exif_transpose(img)  # fix sideways phone photos
        img = img.convert("RGB" if self.channels == 3 else "L")
        img = img.resize(self.input_size, Image.BILINEAR)

        arr = np.asarray(img, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[..., np.newaxis]

        if self.preprocess == "zero_one":
            arr = arr / 255.0
        elif self.preprocess == "minus_one_one":
            arr = arr / 127.5 - 1.0

        return np.expand_dims(arr, axis=0)

    def predict(self, image_bytes: bytes, top_k: int = 3) -> dict:
        batch = self.prepare_image(image_bytes)
        probs = self.model.predict(batch, verbose=0)[0]

        top_indices = np.argsort(probs)[::-1][:top_k]
        best = int(top_indices[0])
        confidence = float(probs[best])

        return {
            "category": self.labels[best],
            "confidence": round(confidence, 4),
            "low_confidence": confidence < CONFIDENCE_THRESHOLD,
            "top_predictions": [
                {"category": self.labels[int(i)], "confidence": round(float(probs[i]), 4)}
                for i in top_indices
            ],
        }


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model ONCE when the server starts, not on every request.
    # If it's missing or broken, keep the server (and website) running and
    # explain the problem on /predict instead of crashing.
    app.state.classifier = None
    app.state.model_error = None
    try:
        app.state.classifier = WasteClassifier(MODEL_PATH, LABELS_PATH, PREPROCESS)
    except FileNotFoundError:
        app.state.model_error = (
            f"No trained model found in {MODELS_DIR.name}/. Train one with ml/train.py "
            "(or the Colab notebook), then put waste_model.keras and labels.json in backend/models/ "
            "and restart the server."
        )
        log.warning(app.state.model_error)
    except Exception as exc:
        app.state.model_error = f"The model at {MODEL_PATH.name} couldn't be loaded: {exc}"
        log.exception("Model failed to load")

    if FRONTEND_DIR.exists():
        url = f"http://localhost:{os.getenv('PORT', '8000')}"
        log.info("Website ready at %s  (press Ctrl+C to stop)", url)
        if os.getenv("OPEN_BROWSER") == "1":  # set by start.bat / start.sh
            import threading
            import webbrowser

            threading.Timer(1.5, webbrowser.open, args=[url]).start()
    yield


app = FastAPI(
    title="Waste Classification API",
    description="Upload a photo of waste and get its category.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS: lets a frontend on a different origin (e.g. http://127.0.0.1:5500 from
# VS Code Live Server, or your Netlify site) call this API from the browser.
# "*" is fine for development; list your real frontend URL(s) in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health(request: Request):
    clf = request.app.state.classifier
    if clf is None:
        return {"status": "no_model", "model_loaded": False, "detail": request.app.state.model_error}
    return {
        "status": "ok",
        "model_loaded": True,
        "model_file": MODEL_PATH.name,
        "classes": clf.labels,
        "input_size": clf.input_size,
    }


@app.post("/predict")
def predict(request: Request, file: UploadFile = File(...)):
    # A plain `def` (not `async def`) makes FastAPI run this in a worker thread,
    # so a slow prediction doesn't block other requests.
    if request.app.state.classifier is None:
        raise HTTPException(status_code=503, detail=request.app.state.model_error)

    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{file.content_type}'. Upload a JPG, PNG, WebP or BMP image.",
        )

    image_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not image_bytes:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is too large (max 10 MB).")

    try:
        result = request.app.state.classifier.predict(image_bytes)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Could not read the image. Is the file corrupted?")
    except Exception:
        log.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed on the server.")

    result["filename"] = file.filename
    return result


# ---------------------------------------------------------------------------
# Website: serve frontend/ at http://localhost:8000/ so one server runs everything.
# Mounted last, so /predict, /health and /docs still take priority.
# ---------------------------------------------------------------------------
if FRONTEND_DIR.exists():
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=False)
