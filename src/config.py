"""Central configuration for the sign language application."""

from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
EXPORTS_DIR = ROOT / "exports"
NOTEBOOKS_DIR = ROOT / "notebooks"

MODEL_PATH = MODELS_DIR / "best_model.pth"
HOLISTIC_MODEL_PATH = MODELS_DIR / "holistic_landmarker.task"

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = (
    "hello", "please", "sorry", "yes", "no", "help", "water", "food",
    "mother", "father", "good", "bad", "happy", "sad", "where", "name",
    "like", "eat", "time", "drink", "go", "what", "cold", "walk",
    "woman", "dog", "family", "play", "why", "deaf",
)
SIGN_TO_INDEX = {sign: index for index, sign in enumerate(CLASSES)}
N_CLASSES = len(CLASSES)

N_FRAMES = 30
N_LEFT = 21
N_RIGHT = 21
N_POSE = 33
COORDS = 3
FEATURE_DIM = (N_LEFT + N_RIGHT + N_POSE) * COORDS

HIDDEN_SIZE = 64
N_LAYERS = 1
DROPOUT = 0.5

WINDOW_SIZE = 30
SLIDE_STEP = 15
MIN_CONFIDENCE = 0.25
PREDICTION_HISTORY_SIZE = 3
COOLDOWN_FRAMES = 15

MP_FACE_CONF = 0.3
MP_POSE_CONF = 0.3
MP_HAND_CONF = 0.3
MEDIAPIPE_MIN_FACE_CONFIDENCE = MP_FACE_CONF
MEDIAPIPE_MIN_POSE_CONFIDENCE = MP_POSE_CONF
MEDIAPIPE_MIN_HAND_CONFIDENCE = MP_HAND_CONF

OLLAMA_MODEL = "gemma3:4b"
OLLAMA_TIMEOUT = 8.0
OLLAMA_TIMEOUT_SECONDS = OLLAMA_TIMEOUT

TTS_RATE = 150
TTS_VOLUME = 1.0
TTS_VOICE_INDEX = 0

SIGN_HINTS = {
    "hello": "Wave an open hand near the temple",
    "please": "Move a flat hand in a circle on the chest",
    "sorry": "Circle a fist on the chest",
    "yes": "Move a fist up and down",
    "no": "Close the index and middle finger toward the thumb",
    "help": "Place a fist on a flat palm and lift upward",
    "water": "Tap a W-shaped hand under the chin",
    "food": "Move pinched fingers repeatedly to the mouth",
    "mother": "Tap an open hand on the chin",
    "father": "Tap an open hand on the forehead",
    "good": "Move a flat hand forward from the chin",
    "bad": "Move a flat hand downward from the chin",
    "happy": "Brush flat hands upward on the chest twice",
    "sad": "Move open hands downward over the face",
    "where": "Move an index finger side to side",
    "name": "Tap two fingers against two fingers",
    "like": "Pinch the thumb and fingers and move outward",
    "eat": "Move pinched fingers repeatedly to the mouth",
    "time": "Tap an index finger on the wrist",
    "drink": "Tip a C-shaped hand toward the mouth",
    "go": "Point both index fingers forward and move them",
    "what": "Drag an index finger across the other fingers",
    "cold": "Shake closed fists near the shoulders",
    "walk": "Move two fingers alternately like legs",
    "woman": "Trace the jaw from ear to chin",
    "dog": "Snap the fingers, then pat the leg",
    "family": "Move F-shaped hands in a circle",
    "play": "Shake Y-shaped hands near the wrists",
    "why": "Move a Y-shaped hand away from the forehead",
    "deaf": "Touch the ear and then the mouth",
}
