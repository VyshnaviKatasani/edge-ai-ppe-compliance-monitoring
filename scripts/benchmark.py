import os

os.environ["YOLO_AUTOINSTALL"] = "false"

import time
from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent.parent

PT_MODEL = PROJECT_ROOT / "models" / "best.pt"
ONNX_MODEL = PROJECT_ROOT / "models" / "best.onnx"
INT8_MODEL = PROJECT_ROOT / "models" / "best_int8.onnx"

TEST_IMAGES = (
    PROJECT_ROOT
    / "data"
    / "construction_ppe"
    / "test"
    / "images"
)

NUM_RUNS = 50


def benchmark(model_path, model_name):

    print(f"\nBenchmarking {model_name}...")

    model = YOLO(
        str(model_path),
        task="detect"
    )

    images = list(TEST_IMAGES.glob("*"))

    if not images:
        raise RuntimeError("No test images found")

    image_path = images[0]

    print(f"Test image: {image_path.name}")

    for _ in range(5):
        model.predict(
            source=str(image_path),
            imgsz=640,
            device="cpu",
            verbose=False
        )

    start_time = time.perf_counter()

    for _ in range(NUM_RUNS):
        model.predict(
            source=str(image_path),
            imgsz=640,
            device="cpu",
            verbose=False
        )

    end_time = time.perf_counter()

    latency_ms = (
        (end_time - start_time)
        / NUM_RUNS
    ) * 1000

    fps = 1000 / latency_ms

    size_mb = (
        model_path.stat().st_size
        / (1024 * 1024)
    )

    return {
        "model": model_name,
        "size": round(size_mb, 2),
        "latency": round(latency_ms, 2),
        "fps": round(fps, 2)
    }


def main():

    results = [
        benchmark(PT_MODEL, "PyTorch CPU"),
        benchmark(ONNX_MODEL, "ONNX FP32"),
        benchmark(INT8_MODEL, "ONNX INT8")
    ]

    print("\nBENCHMARK RESULTS")
    print("=" * 70)

    print(
        f"{'Model':<20}"
        f"{'Size (MB)':<15}"
        f"{'Latency (ms)':<18}"
        f"{'FPS':<10}"
    )

    print("-" * 70)

    for result in results:

        print(
            f"{result['model']:<20}"
            f"{result['size']:<15}"
            f"{result['latency']:<18}"
            f"{result['fps']:<10}"
        )


if __name__ == "__main__":
    main()