from pathlib import Path
import shutil
import uuid

from fastapi import FastAPI, File, UploadFile, HTTPException
from ultralytics import YOLO

from utils.ppe_analyzer import (
    analyze_ppe,
    create_annotated_image
)

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best.pt"
UPLOAD_DIR = BASE_DIR / "uploads"
RESULTS_DIR = BASE_DIR / "results"

UPLOAD_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

app = FastAPI(
    title="AI PPE Compliance Monitoring API",
    description="YOLOv8-based construction PPE detection and worker safety analysis",
    version="1.0.0"
)


print("Loading YOLO model...")

model = YOLO(str(MODEL_PATH))

print("YOLO model loaded successfully")


@app.get("/")
def root():
    return {
        "message": "AI PPE Compliance Monitoring API",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    allowed_types = {
        "image/jpeg",
        "image/png"
    }

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG and PNG images are supported"
        )

    extension = Path(file.filename).suffix

    image_name = f"{uuid.uuid4()}{extension}"
    image_path = UPLOAD_DIR / image_name

    try:
        with open(image_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        analysis = analyze_ppe(
            image_path=image_path,
            model=model,
            conf=0.25
        )

        annotated_image_path = create_annotated_image(
    image_path=image_path,
    analysis_result=analysis
)

        analysis["result_image"] = Path(
            annotated_image_path
        ).name

        analysis["image"] = file.filename

        return analysis

    finally:
        if image_path.exists():
            image_path.unlink()