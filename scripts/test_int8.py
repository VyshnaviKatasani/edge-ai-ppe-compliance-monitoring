import os

os.environ["YOLO_AUTOINSTALL"] = "false"

from pathlib import Path
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "best_int8.onnx"

TEST_IMAGES = (
    PROJECT_ROOT
    / "data"
    / "construction_ppe"
    / "test"
    / "images"
)


def main():

    images = list(TEST_IMAGES.glob("*"))

    if not images:
        raise RuntimeError("No test images found")

    image_path = images[0]

    print("Loading INT8 ONNX model...")

    model = YOLO(
        str(MODEL_PATH),
        task="detect"
    )

    print(f"Testing image: {image_path.name}")

    results = model.predict(
        source=str(image_path),
        imgsz=640,
        device="cpu",
        conf=0.25,
        verbose=False
    )

    result = results[0]

    print("\nINT8 inference completed successfully")
    print("Detections:", len(result.boxes))

    for box in result.boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        print(
            model.names[class_id],
            round(confidence, 3)
        )


if __name__ == "__main__":
    main()