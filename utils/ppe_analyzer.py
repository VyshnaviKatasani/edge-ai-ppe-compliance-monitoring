import cv2
import uuid
from pathlib import Path


# ============================================================
# PPE POLICY
# ============================================================

REQUIRED_PPE = {
    "helmet",
    "vest",
    "gloves",
    "boots",
}


# ============================================================
# BOUNDING BOX UTILITIES
# ============================================================

def get_center(bbox):
    """
    Calculate the center point of a bounding box.
    """

    x1, y1, x2, y2 = bbox

    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    return center_x, center_y


def point_inside_box(point, bbox):
    """
    Check whether a point lies inside a bounding box.
    """

    px, py = point
    x1, y1, x2, y2 = bbox

    return (
        x1 <= px <= x2
        and y1 <= py <= y2
    )


# ============================================================
# PPE ANALYSIS
# ============================================================

def analyze_ppe(image_path, model, conf=0.15):
    """
    Detect workers and PPE items.

    PPE items are associated with workers using
    bounding-box center point logic.

    PPE confidence policy:

    >= 0.50  -> PRESENT
    < 0.50   -> UNCERTAIN
    None     -> MISSING
    """

    results = model.predict(
        source=str(image_path),
        conf=conf,
        imgsz=640,
        device=0,
        verbose=False,
    )

    result = results[0]

    humans = []
    ppe_items = []

    # --------------------------------------------------------
    # EXTRACT YOLO DETECTIONS
    # --------------------------------------------------------

    for box in result.boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        class_name = model.names[class_id]

        x1, y1, x2, y2 = map(
            float,
            box.xyxy[0],
        )

        detection = {
            "class": class_name,
            "confidence": round(confidence, 3),
            "bbox": [x1, y1, x2, y2],
        }

        if class_name == "human":
            humans.append(detection)
        else:
            ppe_items.append(detection)

    workers = []

    # --------------------------------------------------------
    # ANALYZE EACH WORKER
    # --------------------------------------------------------

    for worker_id, human in enumerate(
        humans,
        start=1,
    ):

        human_bbox = human["bbox"]

        ppe_confidence = {
            "helmet": None,
            "vest": None,
            "gloves": None,
            "boots": None,
        }

        # ----------------------------------------------------
        # ASSOCIATE PPE WITH WORKER
        # ----------------------------------------------------

        for item in ppe_items:

            ppe_class = item["class"]

            if ppe_class not in REQUIRED_PPE:
                continue

            ppe_center = get_center(
                item["bbox"]
            )

            if point_inside_box(
                ppe_center,
                human_bbox,
            ):

                confidence = item["confidence"]

                current_confidence = (
                    ppe_confidence[ppe_class]
                )

                if (
                    current_confidence is None
                    or confidence > current_confidence
                ):
                    ppe_confidence[ppe_class] = (
                        confidence
                    )

        # ----------------------------------------------------
        # PPE CONFIDENCE CLASSIFICATION
        # ----------------------------------------------------

        present_ppe = []
        uncertain_ppe = []
        missing_ppe = []

        for ppe, confidence in (
            ppe_confidence.items()
        ):

            if confidence is None:
                missing_ppe.append(ppe)

            elif confidence >= 0.50:
                present_ppe.append(ppe)

            else:
                uncertain_ppe.append(ppe)

        # ----------------------------------------------------
        # COMPLIANCE STATUS
        # ----------------------------------------------------

        if missing_ppe or uncertain_ppe:
            status = "REVIEW REQUIRED"
        else:
            status = "COMPLIANT"

        workers.append(
            {
                "worker_id": worker_id,
                "bbox": human_bbox,
                "ppe_confidence": ppe_confidence,
                "present_ppe": sorted(
                    present_ppe
                ),
                "uncertain_ppe": sorted(
                    uncertain_ppe
                ),
                "missing_ppe": sorted(
                    missing_ppe
                ),
                "status": status,
            }
        )

    # --------------------------------------------------------
    # FINAL ANALYSIS RESULT
    # --------------------------------------------------------

    return {
        "image": str(image_path),
        "workers_detected": len(humans),
        "workers": workers,
        "detections": ppe_items,
    }


# ============================================================
# ANNOTATED RESULT IMAGE
# ============================================================

def create_annotated_image(
    image_path,
    analysis_result,
):
    """
    Create an annotated safety monitoring image.
    """

    image = cv2.imread(
        str(image_path)
    )

    if image is None:
        raise ValueError(
            f"Could not read image: {image_path}"
        )

    for item in analysis_result["detections"]:

        x1, y1, x2, y2 = map(int, item["bbox"])

        color = (255, 0, 0)

        if item["class"] == "helmet":
            color = (0, 255, 255)

        elif item["class"] == "vest":
            color = (0, 255, 0)

        elif item["class"] == "boots":
            color = (255, 0, 255)

        elif item["class"] == "gloves":
            color = (255, 255, 0)

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            image,
            item["class"],
            (x1, y1 - 5),
           cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
          color,
            2
        )

    for worker in analysis_result["workers"]:

        x1, y1, x2, y2 = map(
            int,
            worker["bbox"],
        )

        status = worker["status"]

        # ----------------------------------------------------
        # WORKER BOX COLOR
        # ----------------------------------------------------

        if status == "COMPLIANT":
            color = (0, 255, 0)
        else:
            color = (0, 0, 255)

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color,
            3,
        )

        # ----------------------------------------------------
        # STATUS LABEL
        # ----------------------------------------------------

        label = (
            f"Person {worker['worker_id']} | {status}"
        )

        cv2.putText(
            image,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

        y_position = y1 + 30

        # ----------------------------------------------------
        # MISSING PPE
        # ----------------------------------------------------

        for ppe in worker["missing_ppe"]:

            text = f"MISSING: {ppe}"

            cv2.putText(
                image,
                text,
                (x1 + 5, y_position),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
            )

            y_position += 25

        # ----------------------------------------------------
        # UNCERTAIN PPE
        # ----------------------------------------------------

        for ppe in worker["uncertain_ppe"]:

            confidence = worker[
                "ppe_confidence"
            ][ppe]

            text = (
                f"UNCERTAIN: {ppe} "
                f"({confidence:.2f})"
            )

            cv2.putText(
                image,
                text,
                (x1 + 5, y_position),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 165, 255),
                2,
            )

            y_position += 25

    # ========================================================
    # SAVE RESULT IMAGE
    # ========================================================

    results_dir = Path("results")

    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_filename = (
        f"result_{uuid.uuid4().hex}.jpg"
    )

    result_path = (
        results_dir / result_filename
    )

    success = cv2.imwrite(
        str(result_path),
        image,
    )

    if not success:
        raise RuntimeError(
            "Failed to save annotated image"
        )

    return result_path

