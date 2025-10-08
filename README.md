# YOLOv8 Segmentation for Rip Current Detection 🌊

**Task Description:** Rip current detection using segmentation algorithm

This project implements a YOLOv8 instance segmentation model to detect and segment rip currents in beach/ocean images. Rip currents are dangerous water currents that can pose serious safety risks to swimmers. This AI-powered detection system can help improve beach safety by automatically identifying these hazardous conditions.

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Dataset Structure](#dataset-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Training Details](#training-details)
- [Results](#results)
- [Model Inference](#model-inference)
- [Troubleshooting](#troubleshooting)

## 🎯 Project Overview

### What are Rip Currents?

Rip currents are powerful, narrow channels of fast-moving water that flow away from the shore. They are a leading cause of beach rescues and can be difficult to spot with the naked eye. This project uses computer vision to automatically detect these dangerous currents.

### Model Architecture

- **Framework:** YOLOv8 (Ultralytics)
- **Task:** Instance Segmentation
- **Input:** RGB images of beach/ocean scenes
- **Output:** Segmentation masks highlighting rip current regions

## 📁 Dataset Structure

### Original Data Structure
```
data/
├── images/
│   ├── rip-001.jpg      # Images WITH rip currents (2,466 images)
│   ├── rip-002.jpg
│   ├── ...
│   ├── img_1.jpg        # Images WITHOUT rip currents (1,307 images)
│   ├── img_2.jpg
│   └── ...
└── labels/
    ├── rip-001.txt      # Polygon annotations for rip current images
    ├── rip-002.txt
    └── ...
```

### Dataset Statistics
- **Total Images:** 3,773
- **Images with Rip Currents:** 2,466 (65.4%)
- **Images without Rip Currents:** 1,307 (34.6%)
- **Annotation Format:** YOLOv8 segmentation format (normalized polygon coordinates)

### YOLOv8 Dataset Structure (After Splitting)
```
dataset/
├── images/
│   ├── train/           # 80% of data (3,018 images)
│   ├── val/             # 10% of data (377 images)
│   └── test/            # 10% of data (378 images)
└── labels/
    ├── train/           # Corresponding label files
    ├── val/
    └── test/
```

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- CUDA-capable GPU (recommended for training)
- 8GB+ RAM (16GB+ recommended)

### Step 1: Clone or Download the Project
```bash
cd detect_rip
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

## 📊 Usage

### Step 1: Split the Dataset

Run the dataset splitting script to create train/val/test splits with stratified sampling:

```bash
python split_dataset.py
```

**What this does:**
- Creates YOLOv8-compatible directory structure
- Splits data into 80% train, 10% validation, 10% test
- Maintains class balance across all splits (stratified split)
- Creates empty label files for negative samples (images without rip currents)

**Expected Output:**
```
======================================================================
YOLOv8 Segmentation Dataset Splitter - Rip Current Detection
======================================================================

[Step 1/4] Creating directory structure...
✓ Created directory structure at: dataset

[Step 2/4] Analyzing dataset...

📊 Dataset Statistics:
   Total images: 3773
   Images WITH rip currents: 2466
   Images WITHOUT rip currents: 1307
   Class balance: 65.4% positive

[Step 3/4] Performing stratified split...

📈 Split Statistics:
   TRAIN: 3018 images (1973 with rip, 1045 without) - 65.4% positive
   VAL  :  377 images ( 246 with rip,  131 without) - 65.3% positive
   TEST :  378 images ( 247 with rip,  131 without) - 65.3% positive

[Step 4/4] Copying files...
   Processing train split...
   Processing val split...
   Processing test split...
✓ All files copied successfully!

======================================================================
✅ Dataset splitting completed successfully!
======================================================================
```

### Step 2: Train the Model

Run the training script:

```bash
python train.py
```

**Training Configuration:**
- **Model:** YOLOv8n-seg (nano - fastest, good for testing)
- **Epochs:** 100
- **Image Size:** 640x640
- **Batch Size:** 16 (adjust based on GPU memory)
- **Optimizer:** Auto (AdamW)
- **Learning Rate:** 0.01

**To modify training parameters**, edit the `main()` function in `train.py`:

```python
model = train_rip_current_model(
    model_size='s',      # Change to 's', 'm', 'l', or 'x' for larger models
    epochs=150,          # Increase for more training
    batch_size=8,        # Reduce if GPU memory error
    imgsz=640,          # Increase to 1280 for higher resolution
)
```

### Step 3: Monitor Training

Training progress will be displayed in the console. Key metrics include:
- **Box Loss:** Bounding box regression loss
- **Seg Loss:** Segmentation mask loss
- **mAP50:** Mean Average Precision at IoU=0.50
- **mAP50-95:** Mean Average Precision at IoU=0.50:0.95

Training artifacts are saved in:
```
runs/segment/rip_current_detection/
├── weights/
│   ├── best.pt          # Best model weights
│   └── last.pt          # Last epoch weights
├── results.png          # Training curves
├── confusion_matrix.png # Confusion matrix
├── val_batch*_pred.jpg  # Validation predictions
└── args.yaml           # Training arguments
```

## 🎓 Training Details

### Model Sizes

| Model | Size | Speed | mAP | Parameters |
|-------|------|-------|-----|------------|
| YOLOv8n-seg | Nano | Fastest | Good | 3.4M |
| YOLOv8s-seg | Small | Fast | Better | 11.8M |
| YOLOv8m-seg | Medium | Moderate | Great | 27.3M |
| YOLOv8l-seg | Large | Slow | Excellent | 46.0M |
| YOLOv8x-seg | XLarge | Slowest | Best | 71.8M |

### Data Augmentation

The training script includes various augmentation techniques:
- HSV color space augmentation
- Random horizontal flipping
- Translation and scaling
- Mosaic augmentation

### Early Stopping

Training includes early stopping with patience=50 epochs. If validation performance doesn't improve for 50 consecutive epochs, training stops automatically.

## 📈 Results

After training, review the results:

1. **Training Curves** (`results.png`):
   - Loss curves (box, seg, cls)
   - Precision, Recall, mAP curves
   - Learning rate schedule

2. **Validation Predictions** (`val_batch*_pred.jpg`):
   - Visual inspection of model predictions
   - Ground truth vs. predictions

3. **Confusion Matrix** (`confusion_matrix.png`):
   - Classification performance breakdown

## 🔮 Model Inference

### Using the Trained Model

```python
from ultralytics import YOLO
from PIL import Image

# Load the trained model
model = YOLO('runs/segment/rip_current_detection/weights/best.pt')

# Run inference on a single image
results = model('path/to/test_image.jpg')

# Display results
results[0].show()

# Save results
results[0].save('output.jpg')

# Access segmentation masks
masks = results[0].masks.data  # Segmentation masks
boxes = results[0].boxes.data  # Bounding boxes
```

### Batch Inference

```python
# Run inference on multiple images
results = model(['image1.jpg', 'image2.jpg', 'image3.jpg'])

# Process results
for i, result in enumerate(results):
    result.save(f'output_{i}.jpg')
```

### Export Model

Export to different formats for deployment:

```python
# Export to ONNX
model.export(format='onnx')

# Export to TensorRT (requires TensorRT)
model.export(format='engine')

# Export to CoreML (for iOS)
model.export(format='coreml')
```

## 🛠️ Troubleshooting

### Common Issues

**1. GPU Out of Memory Error**
```
Solution: Reduce batch size in train.py
batch_size=8  # or even smaller (4, 2)
```

**2. CUDA Not Available**
```
Solution: Training will use CPU (slower). To use GPU:
- Install CUDA toolkit
- Install PyTorch with CUDA support:
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**3. Dataset Not Found Error**
```
Solution: Ensure you've run split_dataset.py first
python split_dataset.py
```

**4. Import Error: No module named 'ultralytics'**
```
Solution: Install requirements
pip install -r requirements.txt
```

## 📚 Additional Resources

- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [YOLOv8 Segmentation Guide](https://docs.ultralytics.com/tasks/segment/)
- [Ultralytics GitHub](https://github.com/ultralytics/ultralytics)

## 📝 Label Format

YOLOv8 segmentation labels use normalized polygon coordinates:

```
<class_id> <x1> <y1> <x2> <y2> <x3> <y3> ... <xn> <yn>
```

Where:
- `class_id`: 0 for rip_current
- `x, y`: Normalized coordinates (0-1) of polygon vertices
- Minimum 3 points required per polygon

Example:
```
0 0.681 0.485 0.670 0.487 0.676 0.487 0.665 0.490
```

## 🤝 Contributing

Feel free to improve this project by:
- Adding more training data
- Experimenting with different model sizes
- Tuning hyperparameters
- Implementing post-processing techniques

## 📄 License

This project uses the Ultralytics YOLOv8 framework, which is licensed under AGPL-3.0.

## ⚠️ Disclaimer

This model is for research and educational purposes. While it can assist in identifying rip currents, it should not be the sole method for beach safety decisions. Always follow official beach safety guidelines and warnings.

---

**Happy Training! 🚀**

