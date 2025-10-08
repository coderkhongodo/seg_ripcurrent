# YOLOv8 Segmentation Project - Rip Current Detection
## Project Summary and Implementation Guide

---

## 📋 Project Overview

**Task Description:** Rip current detection using segmentation algorithm

This project implements a complete YOLOv8 instance segmentation pipeline for detecting and segmenting rip currents in beach/ocean images. The implementation follows best practices and includes all necessary components for data preparation, training, and inference.

---

## 📁 Files Created

### 1. **split_dataset.py** ⭐
**Purpose:** Split the dataset into train/validation/test sets with stratified sampling

**Key Features:**
- Maintains class balance across all splits (80% train, 10% val, 10% test)
- Handles both positive samples (with rip currents) and negative samples (without)
- Creates YOLOv8-compatible directory structure
- Generates empty label files for negative samples
- Provides detailed statistics about the split

**Usage:**
```bash
python split_dataset.py
```

**Output:**
```
dataset/
├── images/
│   ├── train/    # 3,018 images
│   ├── val/      # 377 images
│   └── test/     # 378 images
└── labels/
    ├── train/
    ├── val/
    └── test/
```

---

### 2. **data.yaml** ⭐
**Purpose:** YOLOv8 dataset configuration file

**Key Features:**
- Defines dataset paths (train/val/test)
- Specifies number of classes (nc: 1)
- Maps class IDs to names (0: rip_current)
- Includes documentation about label format

**Content:**
```yaml
path: dataset
train: images/train
val: images/val
test: images/test
nc: 1
names:
  0: rip_current
```

---

### 3. **train.py** ⭐
**Purpose:** Train YOLOv8 segmentation model for rip current detection

**Key Features:**
- Uses YOLOv8 segmentation architecture (yolov8n-seg.pt)
- Includes comprehensive error checking and validation
- Configurable hyperparameters (epochs, batch size, learning rate, etc.)
- Automatic GPU/CPU detection
- Data augmentation (HSV, flipping, mosaic, etc.)
- Early stopping with patience
- Generates training plots and metrics
- Saves best and last model weights

**Usage:**
```bash
python train.py
```

**Customization:**
Edit the `main()` function in train.py to adjust:
- Model size: 'n', 's', 'm', 'l', 'x'
- Epochs: 100 (default)
- Batch size: 16 (reduce if GPU memory error)
- Image size: 640 (can increase to 1280)

**Output:**
```
runs/segment/rip_current_detection/
├── weights/
│   ├── best.pt
│   └── last.pt
├── results.png
├── confusion_matrix.png
└── val_batch*_pred.jpg
```

---

### 4. **inference.py** ⭐
**Purpose:** Run inference on new images using trained model

**Key Features:**
- Single image or batch inference
- Visualize results with segmentation masks
- Save annotated images
- Evaluate on test set
- Command-line interface with arguments
- Configurable confidence and IoU thresholds

**Usage:**
```bash
# Single image
python inference.py --source path/to/image.jpg

# Batch inference
python inference.py --source path/to/images/

# Evaluate on test set
python inference.py --evaluate

# Custom thresholds
python inference.py --source image.jpg --conf 0.5 --iou 0.5
```

---

### 5. **visualize_dataset.py**
**Purpose:** Visualize dataset and verify annotations

**Key Features:**
- Display sample images with segmentation masks
- Verify label file format
- Check dataset statistics
- Generate visualization images

**Usage:**
```bash
python visualize_dataset.py
```

**Output:**
- visualization_train_samples.png
- visualization_val_samples.png
- Console statistics about the dataset

---

### 6. **quick_start.py**
**Purpose:** Interactive menu for the entire workflow

**Key Features:**
- Check prerequisites
- Guided workflow from data preparation to inference
- User-friendly interface
- Step-by-step instructions

**Usage:**
```bash
python quick_start.py
```

**Menu Options:**
1. Check Prerequisites
2. Split Dataset
3. Visualize Dataset
4. Train Model
5. Run Inference
6. Evaluate Model
7. View Project Structure
8. Install Dependencies

---

### 7. **requirements.txt**
**Purpose:** Python package dependencies

**Key Packages:**
- ultralytics>=8.0.0 (YOLOv8 framework)
- torch>=2.0.0 (PyTorch)
- opencv-python>=4.8.0 (Computer vision)
- scikit-learn>=1.3.0 (Data splitting)
- matplotlib>=3.7.0 (Visualization)

**Installation:**
```bash
pip install -r requirements.txt
```

---

### 8. **README.md**
**Purpose:** Comprehensive project documentation

**Sections:**
- Project overview
- Dataset structure
- Installation instructions
- Usage guide
- Training details
- Model inference
- Troubleshooting
- FAQ

---

## 🚀 Quick Start Guide

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Split Dataset
```bash
python split_dataset.py
```

### Step 3: (Optional) Visualize Dataset
```bash
python visualize_dataset.py
```

### Step 4: Train Model
```bash
python train.py
```

### Step 5: Run Inference
```bash
python inference.py --source dataset/images/test
```

---

## 📊 Dataset Information

### Original Structure
```
data/
├── images/
│   ├── rip-*.jpg    # 2,466 images WITH rip currents
│   └── img_*.jpg    # 1,307 images WITHOUT rip currents
└── labels/
    └── rip-*.txt    # Polygon annotations
```

### Statistics
- **Total Images:** 3,773
- **Positive Samples:** 2,466 (65.4%)
- **Negative Samples:** 1,307 (34.6%)

### After Splitting (80/10/10)
- **Train:** 3,018 images (1,973 with rip, 1,045 without)
- **Val:** 377 images (246 with rip, 131 without)
- **Test:** 378 images (247 with rip, 131 without)

---

## 🎯 YOLOv8 Segmentation Format

### Label Format
Each line in a label file represents one object:
```
<class_id> <x1> <y1> <x2> <y2> <x3> <y3> ... <xn> <yn>
```

Where:
- `class_id`: 0 for rip_current
- `x, y`: Normalized coordinates (0-1) of polygon vertices
- Minimum 3 points required per polygon

### Example
```
0 0.681 0.485 0.670 0.487 0.676 0.487 0.665 0.490
```

This represents a rip current polygon with 4 vertices.

---

## 🔧 Training Configuration

### Default Parameters
- **Model:** YOLOv8n-seg (nano - fastest)
- **Epochs:** 100
- **Image Size:** 640x640
- **Batch Size:** 16
- **Optimizer:** Auto (AdamW)
- **Learning Rate:** 0.01
- **Early Stopping:** 50 epochs patience

### Model Sizes
| Model | Parameters | Speed | Accuracy |
|-------|-----------|-------|----------|
| n (nano) | 3.4M | Fastest | Good |
| s (small) | 11.8M | Fast | Better |
| m (medium) | 27.3M | Moderate | Great |
| l (large) | 46.0M | Slow | Excellent |
| x (xlarge) | 71.8M | Slowest | Best |

---

## 📈 Expected Results

### Training Metrics
- **Box Loss:** Bounding box regression loss
- **Seg Loss:** Segmentation mask loss
- **mAP50:** Mean Average Precision at IoU=0.50
- **mAP50-95:** Mean Average Precision at IoU=0.50:0.95

### Output Files
- `best.pt`: Best model weights (use for inference)
- `last.pt`: Last epoch weights
- `results.png`: Training curves
- `confusion_matrix.png`: Classification performance
- `val_batch*_pred.jpg`: Validation predictions

---

## 🛠️ Troubleshooting

### GPU Out of Memory
**Solution:** Reduce batch size in train.py
```python
batch_size=8  # or smaller (4, 2)
```

### CUDA Not Available
**Solution:** Install PyTorch with CUDA support
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Dataset Not Found
**Solution:** Run split_dataset.py first
```bash
python split_dataset.py
```

---

## 📚 Key Implementation Details

### 1. Stratified Splitting
The dataset splitter ensures class balance is maintained across all splits:
- Uses sklearn's train_test_split with stratification
- Splits positive and negative samples separately
- Combines and shuffles the results

### 2. Negative Sample Handling
Images without rip currents (img_*.jpg) are important for reducing false positives:
- Empty label files are created for these images
- YOLOv8 treats empty labels as valid negative samples

### 3. Data Augmentation
Training includes various augmentation techniques:
- HSV color space augmentation
- Random horizontal flipping (50% probability)
- Translation and scaling
- Mosaic augmentation

### 4. Model Architecture
YOLOv8-seg uses:
- Backbone: CSPDarknet
- Neck: PANet
- Head: Segmentation head with mask prediction
- Task: Instance segmentation (not semantic segmentation)

---

## 🎓 Next Steps

1. **Review Training Results**
   - Check training curves in results.png
   - Examine validation predictions
   - Analyze confusion matrix

2. **Optimize Hyperparameters**
   - Try different model sizes (s, m, l)
   - Adjust learning rate
   - Experiment with augmentation

3. **Deploy Model**
   - Export to ONNX for production
   - Integrate with web application
   - Create real-time detection system

4. **Improve Dataset**
   - Collect more training data
   - Add data from different beaches
   - Include various weather conditions

---

## ✅ Checklist

- [x] Dataset splitting script with stratified sampling
- [x] YOLOv8 configuration file (data.yaml)
- [x] Training script with comprehensive features
- [x] Inference script with visualization
- [x] Dataset visualization tool
- [x] Interactive quick start menu
- [x] Requirements file
- [x] Comprehensive documentation

---

## 📝 Notes

- All scripts include detailed comments and docstrings
- Error handling and validation are implemented throughout
- The code follows Python best practices
- YOLOv8 segmentation format is properly implemented
- Class balance is maintained in all splits

---

**Project Status:** ✅ Complete and Ready for Use

**Author:** AI Assistant
**Date:** 2025-10-08
**Framework:** YOLOv8 (Ultralytics)
**Task:** Rip Current Detection using Segmentation Algorithm

