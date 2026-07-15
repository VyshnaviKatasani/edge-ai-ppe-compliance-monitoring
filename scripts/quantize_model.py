from pathlib import Path

from onnxruntime.quantization import (
    quantize_dynamic,
    QuantType
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_MODEL = PROJECT_ROOT / "models" / "best.onnx"
OUTPUT_MODEL = PROJECT_ROOT / "models" / "best_int8.onnx"


def main():

    print("Starting ONNX dynamic INT8 quantization...")

    print(f"Input model: {INPUT_MODEL}")
    print(f"Output model: {OUTPUT_MODEL}")

    quantize_dynamic(
        model_input=str(INPUT_MODEL),
        model_output=str(OUTPUT_MODEL),
        weight_type=QuantType.QInt8
    )

    input_size = INPUT_MODEL.stat().st_size / (1024 * 1024)
    output_size = OUTPUT_MODEL.stat().st_size / (1024 * 1024)

    reduction = (
        (input_size - output_size)
        / input_size
    ) * 100

    print("\nQuantization completed successfully")

    print(f"Original ONNX size: {input_size:.2f} MB")
    print(f"INT8 ONNX size: {output_size:.2f} MB")
    print(f"Model size reduction: {reduction:.2f}%")


if __name__ == "__main__":
    main()