from ultralytics import YOLO
from utils.person_detector import detect_persons

model = YOLO("models/best.pt")

persons = detect_persons(
    model,
    "data/construction_ppe/test/images/KakaoTalk_20221018_001219713_24_jpg.rf.fd0822e15bd6c8eae0d19fc791c69a18.jpg"
)

print(persons)