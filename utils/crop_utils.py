import cv2


def crop_person(image_path, bbox, padding=15):
    """
    Crop a detected worker from an image.

    Args:
        image_path
        bbox -> [x1,y1,x2,y2]

    Returns:
        cropped image (numpy array)
    """

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Image not found")

    h, w = image.shape[:2]

    x1, y1, x2, y2 = map(int, bbox)

    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(w, x2 + padding)
    y2 = min(h, y2 + padding)

    return image[y1:y2, x1:x2]