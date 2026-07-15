from pathlib import Path

from ultralytics import YOLO

from utils.ppe_analyzer import (
    analyze_ppe,
    create_annotated_image
)


MODEL_PATH = Path(
    "models/best.pt"
)

TEST_IMAGES_DIR = Path(
    "data/construction_ppe/test/images"
)


print("Loading YOLO model...")

model = YOLO(str(MODEL_PATH))

print("Model loaded successfully")


test_images = list(
    TEST_IMAGES_DIR.glob("*")
)

if not test_images:
    raise FileNotFoundError(
        "No test images found"
    )


image_path = test_images[0]

print(
    "Testing image:",
    image_path
)


analysis_result = analyze_ppe(
    image_path=image_path,
    model=model
)

print(
    "PPE analysis completed"
)


output_path = create_annotated_image(
    image_path=image_path,
    analysis_result=analysis_result
)


print(
    "Annotated image saved to:",
    output_path
)

print(
    "Analysis result:"
)

print(
    analysis_result
)