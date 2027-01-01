# Road-Scene Detection and Instance Segmentation

A road-scene detection and instance-segmentation system using
YOLO26n-seg, developed with road-scene images collected in Debre Birhan.

## Project Overview

The system detects and segments 17 road-scene classes. It provides a
dashboard for processing images, uploaded videos, and live-camera
frames.

## Features

- Road-scene object detection
- Instance segmentation with colored masks
- Bounding boxes and class labels
- Confidence scores
- Image and video processing
- Live-camera processing
- English and Amharic speech alerts
- Voice commands and alert controls
- Approximate distance estimation
- Object-position guidance

## Model

The project uses YOLO26n-seg with transfer learning and additional
fine-tuning.

| Parameter | Value |
|---|---|
| Model | YOLO26n-seg |
| Classes | 17 |
| Image size | 640 × 640 |
| Optimizer | AdamW |
| Batch size | 4 |
| Training device | CPU |
| Original training epochs | 50 maximum |
| Fine-tuning epochs | 10 maximum |

The original checkpoint was selected based on its higher aggregate
validation mAP scores compared with the additionally fine-tuned
checkpoint.

## Test Results

The original checkpoint was evaluated on 106 test images containing
474 annotated instances.

| Metric | Detection | Segmentation |
|---|---:|---:|
| Precision | 0.463 | 0.397 |
| Recall | 0.346 | 0.290 |
| mAP50 | 0.3418 | 0.2689 |
| mAP50–95 | 0.1512 | 0.1096 |

These results indicate that further improvements are needed,
particularly for segmentation at stricter IoU thresholds.

## Technologies

- Python
- Ultralytics
- PyTorch
- YOLO26n-seg

## Installation

### 1. Clone the repository

Replace `YOUR_REPOSITORY_URL` with your GitHub repository URL.

    git clone YOUR_REPOSITORY_URL
    cd YOUR_REPOSITORY_FOLDER

### 2. Create a virtual environment

    python -m venv .venv

Activate it on Windows PowerShell

    .\.venv\Scripts\Activate.ps1

On Linux or macOS

    source .venv/bin/activate

### 3. Install dependencies

If the repository includes a requirements.txt file, run

    pip install -r requirements.txt

### 4. Configure the model

Place the selected model checkpoint in the location configured by
the application. Update the checkpoint path if necessary.

### 5. Launch the dashboard

Run the project's launcher and open the local address displayed
in the terminal.

## Checkpoints

- `best.pt` — Model checkpoint selected by validation fitness.
- `last.pt` — Most recently saved training checkpoint.

Use the original best checkpoint for the final system according to
the recorded validation comparison.

## Evaluation

The model is evaluated using

- Precision
- Recall
- Intersection over Union (IoU)
- Mean Average Precision (mAP)
- mAP50
- mAP50–95
- Processing time, when measured

## Limitations

- Performance varies across road-scene classes.
- Some classes have relatively few annotated examples.
- CPU processing can limit video and live-camera speed.
- Distance estimates are approximate.
- Additional fine-tuning did not improve the recorded aggregate
  validation mAP scores.

## Future Work

- Collect more examples of underrepresented classes.
- Improve annotation consistency.
- Evaluate additional training configurations.
- Compare checkpoints under controlled conditions.
- Measure processing speed on the intended deployment hardware.
- Improve distance estimation and validate it against measured distances.

## Safety and Privacy

This system is intended for research and educational use. Predictions
and distance estimates may be inaccurate. The system should not be
relied on for driving decisions or collision avoidance.

Use appropriate permissions when collecting or sharing images and
videos containing identifiable people or vehicle information.

## Project Location

Debre Birhan, Ethiopia.
