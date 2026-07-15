# AI-Based PPE Compliance Monitoring System

An end-to-end computer vision system for detecting workers and monitoring Personal Protective Equipment (PPE) compliance in construction-site images.

The system uses YOLOv8 for PPE detection, a confidence-aware compliance engine for worker-level safety analysis, FastAPI for model serving, and Streamlit for interactive visualization.

---

## Project Objective

The objective of this project is to automatically analyze construction-site images and determine whether workers are wearing the required Personal Protective Equipment.

The required PPE classes are:

- Helmet
- Safety Vest
- Gloves
- Boots

Instead of performing only object detection, the system associates detected PPE items with individual workers and generates a worker-level compliance decision.

---

## Key Features

- Real-time PPE object detection using YOLOv8
- Worker detection and worker-level PPE analysis
- PPE-to-worker association using spatial bounding-box logic
- Confidence-aware PPE classification
- PRESENT, UNCERTAIN, and MISSING PPE states
- Automated compliance decision engine
- Annotated safety result generation
- FastAPI inference backend
- Streamlit monitoring dashboard
- GPU-accelerated inference
- Human-in-the-loop review workflow

---

## System Architecture

```text
Construction-Site Image
          |
          v
     YOLOv8 Model
          |
          v
Worker + PPE Detection
          |
          v
PPE-to-Worker Association
          |
          v
Confidence-Aware PPE Analysis
          |
          v
Compliance Decision Engine
          |
          +-------------------+
          |                   |
          v                   v
Annotated Image          JSON Response
          |                   |
          +---------+---------+
                    |
                    v
            Streamlit Dashboard
```

---

## PPE Compliance Logic

The system maintains a required PPE policy:

```python
REQUIRED_PPE = {
    "helmet",
    "vest",
    "gloves",
    "boots"
}
```

Each detected PPE item is spatially associated with a worker.

The confidence-aware policy classifies PPE as:

| Detection Condition | PPE State |
|---|---|
| Confidence >= 0.50 | PRESENT |
| Confidence < 0.50 | UNCERTAIN |
| No detection | MISSING |

A worker is classified as:

```text
COMPLIANT
```

when all required PPE items are confidently detected.

Otherwise:

```text
REVIEW REQUIRED
```

This supports a human-in-the-loop safety monitoring workflow.

---

## Dataset

The project uses the Construction PPE Detection dataset in YOLO format.

Dataset distribution:

| Split | Images |
|---|---:|
| Training | 4,380 |
| Validation | 420 |
| Testing | 211 |

Detection classes:

```text
boots
gloves
helmet
human
vest
```

---

## Model

The object detector is based on YOLOv8 Nano.

```text
Model: YOLOv8n
Task: Object Detection
Input Resolution: 640 x 640
Training Epochs: 50
Best Epoch: 40
Classes: 5
```

The pretrained YOLOv8 model was fine-tuned on the construction PPE dataset.

---

## Model Performance

Validation performance of the trained model:

| Metric | Score |
|---|---:|
| Precision | 94.33% |
| Recall | 86.65% |
| mAP@50 | 93.06% |
| mAP@50-95 | 74.26% |

The best validation performance was observed at epoch 40.

---

## Project Structure

```text
edgeai_project/
|
|-- app/
|   |-- dashboard.py
|   `-- main.py
|
|-- models/
|   `-- best.pt
|
|-- notebooks/
|   |-- dataset_exploration.ipynb
|   `-- training.ipynb
|
|-- results/
|   `-- .gitkeep
|
|-- scripts/
|   |-- inference.py
|   `-- train.py
|
|-- tests/
|   |-- __init__.py
|   `-- test_annotation.py
|
|-- utils/
|   |-- __init__.py
|   `-- ppe_analyzer.py
|
|-- .gitignore
|-- README.md
`-- requirements.txt
```

---

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd edgeai_project
```

Create a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

> Note: The project was developed with a CUDA-enabled PyTorch environment. CUDA-specific PyTorch installation may depend on the target GPU and CUDA environment.

---

## Run the FastAPI Backend

Start the inference API:

```bash
uvicorn app.main:app --reload
```

The API runs on port `8000`.

Interactive API documentation is available through the FastAPI `/docs` endpoint.

---

## Run the Streamlit Dashboard

Open another terminal and activate the virtual environment:

```bash
source venv/bin/activate
```

Run:

```bash
streamlit run app/dashboard.py
```

Open the Streamlit application on port `8501`.

Upload a construction-site image and run PPE compliance analysis.

---

## API Workflow

The `/predict` endpoint accepts an image.

Example analysis response:

```json
{
    "workers_detected": 1,
    "workers": [
        {
            "worker_id": 1,
            "ppe_confidence": {
                "helmet": 0.905,
                "vest": 0.920,
                "gloves": null,
                "boots": 0.907
            },
            "present_ppe": [
                "boots",
                "helmet",
                "vest"
            ],
            "uncertain_ppe": [],
            "missing_ppe": [
                "gloves"
            ],
            "status": "REVIEW REQUIRED"
        }
    ]
}
```

---

## Current Limitation

Glove detection remains challenging in some images.

Gloves are often:

- Small relative to the full image
- Partially occluded
- Visually similar to hands
- Low resolution
- Affected by worker pose

In some test samples, gloves are visually present but the detector produces no glove bounding box.

The compliance engine therefore correctly reports the PPE item as missing based on the model output and flags the worker for manual review.

---

## Future Improvements

- Improve glove detection using targeted data augmentation
- Increase glove-class training samples
- Perform class-wise error analysis
- Evaluate higher-resolution inference
- Compare YOLO model variants
- Export the model to ONNX
- Apply model quantization
- Benchmark inference latency and FPS
- Deploy on Raspberry Pi or NVIDIA Jetson
- Add video and live camera PPE monitoring
- Add safety event logging
- Add compliance analytics and reporting

---

## Technology Stack

- Python
- PyTorch
- Ultralytics YOLOv8
- OpenCV
- FastAPI
- Uvicorn
- Streamlit
- NumPy
- CUDA

---

## Use Case

The system can support automated safety monitoring in:

- Construction sites
- Industrial plants
- Manufacturing facilities
- Warehouses
- High-risk work environments

The goal is to assist safety personnel by automatically identifying workers who require PPE compliance review.

---

## Author

**Katasani Vyshnavi**

Electronics and Communication Engineering  
Machine Learning | Computer Vision | Edge AI | Robotics