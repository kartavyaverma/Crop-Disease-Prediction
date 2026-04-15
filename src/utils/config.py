import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / os.getenv("MODEL_DIR", "models")
DATA_DIR = BASE_DIR / "data"

VISION_MODEL_PATH = MODEL_DIR / "efficientnet_plantvillage.pt"
FAISS_INDEX_PATH = MODEL_DIR / "faiss_index.bin"
FAQ_CHUNKS_PATH = MODEL_DIR / "faq_chunks.pkl"
DISTILBERT_QA_PATH = MODEL_DIR / "distilbert_qa"
FAQ_DATA_PATH = DATA_DIR / "faq" / "crop_faq.json"

DISTILBERT_MODEL_NAME = "distilbert-base-uncased"
DISTILBERT_QA_MODEL_NAME = "distilbert-base-cased-distilled-squad"

IMAGE_SIZE = 224
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]

NUM_CLASSES = 38
BATCH_SIZE = 32
PHASE1_LR = 1e-3
PHASE2_LR = 1e-4
PHASE1_EPOCHS = 5
PHASE2_EPOCHS = 15
EARLY_STOPPING_PATIENCE = 3
DROPOUT_RATE = 0.3

FAQ_CHUNK_SIZE = 200
FAQ_CHUNK_OVERLAP = 50
FAISS_TOP_K = int(os.getenv("FAISS_TOP_K", 3))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", 0.4))
SIMILARITY_THRESHOLD = 0.3
AMBIGUITY_MARGIN = 0.05

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

PLANTVILLAGE_CLASSES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(PLANTVILLAGE_CLASSES)}
IDX_TO_CLASS = {idx: cls for cls, idx in CLASS_TO_IDX.items()}

HEALTHY_KEYWORDS = ["healthy"]
