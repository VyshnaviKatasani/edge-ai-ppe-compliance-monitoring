from pathlib import Path
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"


def main():

    print("Loading trained YOLOv8 model...")
    print(f"Model path: {MODEL_PATH}")

    model = YOLO(str(MODEL_PATH))

    print("Exporting model to ONNX...")

    exported_model = model.export(
        format="onnx",
        imgsz=640,
        dynamic=False,
        simplify=True,
        opset=17
    )

    print("ONNX export completed successfully")
    print(f"Exported model: {exported_model}")


if __name__ == "__main__":
    main()