from ultralytics import YOLO


def detect_persons(model, image_path, conf=0.4):
    """
    Detect all persons in an image.
    Returns a list of detected person bounding boxes.
    """

    results = model(image_path)[0]

    persons = []

    for box in results.boxes:

        cls = int(box.cls.item())

        # Human class is 3 in your dataset
        if cls != 3:
            continue

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        persons.append({
            "bbox": [x1, y1, x2, y2],
            "confidence": float(box.conf.item())
        })

    return persons