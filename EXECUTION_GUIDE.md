# Step-by-Step Execution Guide
## YOLOv8 Segmentation - Rip Current Detection

This guide provides detailed instructions for executing the project from start to finish.

---

## 🎯 Prerequisites

Before starting, ensure you have:
- ✅ Python 3.8 or higher installed
- ✅ Original dataset in `data/` directory with `images/` and `labels/` subdirectories
- ✅ At least 8GB RAM (16GB recommended)
- ✅ GPU with CUDA support (optional but recommended for faster training)

---

## 📦 Step 1: Install Dependencies

### Option A: Using pip (Recommended)
```bash
pip install -r requirements.txt
```

### Option B: Manual Installation
```bash
pip install ultralytics>=8.0.0
pip install torch>=2.0.0 torchvision>=0.15.0
pip install opencv-python>=4.8.0
pip install scikit-learn>=1.3.0
pip install matplotlib>=3.7.0
pip install PyYAML>=6.0
```

### Verify Installation
```bash
python -c "import ultralytics; print(ultralytics.__version__)"
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
```

**Expected Output:**
```
8.x.x
PyTorch: 2.x.x, CUDA: True
```

---

## 📊 Step 2: Examine Your Dataset

### Check Dataset Structure
```bash
# Windows PowerShell
Get-ChildItem -Path "data\images" | Measure-Object | Select-Object Count
Get-ChildItem -Path "data\labels" | Measure-Object | Select-Object Count

# Linux/Mac
ls data/images | wc -l
ls data/labels | wc -l
```

**Expected:**
- Images: 3,773 files
- Labels: 2,466 files

### Verify File Naming
- Images WITH rip currents: `rip-*.jpg`
- Images WITHOUT rip currents: `img_*.jpg`
- Label files: `rip-*.txt` (only for images with rip currents)

---

## 🔀 Step 3: Split the Dataset

### Run the Splitting Script
```bash
python split_dataset.py
```

### What This Does:
1. ✅ Creates `dataset/` directory with YOLOv8 structure
2. ✅ Splits data into 80% train, 10% val, 10% test
3. ✅ Maintains class balance (stratified split)
4. ✅ Creates empty label files for negative samples
5. ✅ Copies all files to appropriate directories

### Expected Output:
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
✓ All files copied successfully!

✅ Dataset splitting completed successfully!
```

### Verify the Split:
```bash
# Check directory structure
ls dataset/images/
ls dataset/labels/

# Count files in each split
ls dataset/images/train | wc -l    # Should be ~3018
ls dataset/images/val | wc -l      # Should be ~377
ls dataset/images/test | wc -l     # Should be ~378
```

---

## 👁️ Step 4: Visualize the Dataset (Optional but Recommended)

### Run Visualization Script
```bash
python visualize_dataset.py
```

### What This Does:
1. ✅ Analyzes dataset statistics
2. ✅ Creates visualization of training samples
3. ✅ Creates visualization of validation samples
4. ✅ Saves images: `visualization_train_samples.png` and `visualization_val_samples.png`

### Expected Output:
```
======================================================================
Dataset Visualization and Verification Tool
======================================================================

[1/3] Analyzing dataset statistics...

Dataset Statistics Analysis
======================================================================

TRAIN Split:
  Total images: 3018
  Images with rip currents: 1973 (65.4%)
  Images without rip currents: 1045 (34.6%)
  Total rip current instances: XXXX
  Average instances per positive image: X.XX

[2/3] Visualizing training samples...
✓ Saved: visualization_train_samples.png

[3/3] Visualizing validation samples...
✓ Saved: visualization_val_samples.png

✅ Visualization completed!
```

### Review the Visualizations:
- Open `visualization_train_samples.png` to see training samples
- Open `visualization_val_samples.png` to see validation samples
- Verify that annotations look correct

---

## 🎓 Step 5: Train the Model

### Run Training Script
```bash
python train.py
```

### What This Does:
1. ✅ Loads YOLOv8n-seg pretrained model
2. ✅ Configures training parameters
3. ✅ Trains for 100 epochs with early stopping
4. ✅ Validates after each epoch
5. ✅ Saves best and last model weights
6. ✅ Generates training plots and metrics

### Expected Output (Start):
```
================================================================================
YOLOv8 Segmentation Training - Rip Current Detection
================================================================================

📋 Task Description:
   Rip current detection using segmentation algorithm
   Detecting and segmenting dangerous rip current patterns in ocean images
================================================================================

[Step 1/5] Checking dataset configuration...
✓ Dataset configuration loaded successfully
  - Dataset path: dataset
  - Number of classes: 1
  - Class names: {0: 'rip_current'}

[Step 2/5] Checking hardware...
✓ GPU available: NVIDIA GeForce RTX 3080
  - GPU memory: 10.00 GB

[Step 3/5] Loading YOLOv8n-seg model...
✓ Model loaded: yolov8n-seg.pt
  - Using pretrained weights (transfer learning)

[Step 4/5] Configuring training parameters...
  - Epochs: 100
  - Image size: 640x640
  - Batch size: 16
  - Device: cuda
  - Optimizer: auto
  - Initial learning rate: 0.01
  - Early stopping patience: 50 epochs

[Step 5/5] Starting training...
================================================================================
```

### Training Progress:
You'll see output like:
```
Epoch    GPU_mem   box_loss   seg_loss   cls_loss   Instances  Size
  1/100     2.5G      1.234      0.567      0.123        45     640
  2/100     2.5G      1.123      0.534      0.098        45     640
  ...
```

### Training Time:
- **With GPU:** 2-4 hours (depending on GPU)
- **With CPU:** 12-24 hours (much slower)

### Expected Output (End):
```
================================================================================
✅ Training completed successfully!
================================================================================

📊 Training Results:
  - Best model saved at: runs/segment/rip_current_detection/weights/best.pt
  - Last model saved at: runs/segment/rip_current_detection/weights/last.pt
  - Results directory: runs/segment/rip_current_detection

📈 Performance Metrics:
  - Best epoch: XX
  - Best fitness: X.XXXX

📁 Generated Files:
  - Training plots: runs/segment/rip_current_detection/results.png
  - Confusion matrix: runs/segment/rip_current_detection/confusion_matrix.png
  - Validation predictions: runs/segment/rip_current_detection/val_batch*_pred.jpg

🎯 Next Steps:
  1. Review training plots and metrics
  2. Validate model on test set
  3. Run inference on new images
  4. Export model for deployment (ONNX, TensorRT, etc.)
================================================================================
```

### Review Training Results:
```bash
# View training curves
start runs/segment/rip_current_detection/results.png

# View confusion matrix
start runs/segment/rip_current_detection/confusion_matrix.png

# View validation predictions
start runs/segment/rip_current_detection/val_batch0_pred.jpg
```

---

## 🔮 Step 6: Run Inference

### Option A: Single Image
```bash
python inference.py --source path/to/test_image.jpg
```

### Option B: Batch Inference on Test Set
```bash
python inference.py --source dataset/images/test --output test_results
```

### Option C: Evaluate on Test Set
```bash
python inference.py --evaluate
```

### Expected Output (Single Image):
```
======================================================================
YOLOv8 Segmentation Inference - Rip Current Detection
======================================================================
Loading model from: runs/segment/rip_current_detection/weights/best.pt
✓ Model loaded successfully

Running inference on: test_image.jpg
✓ Saved visualization to: inference_results/test_image_result.jpg

✓ Detected 2 rip current(s)
```

### Expected Output (Batch):
```
Processing 378 images...
======================================================================
[1/378] Processing: rip-001.jpg
  - Detected 1 rip current(s)
[2/378] Processing: rip-002.jpg
  - Detected 2 rip current(s)
...
======================================================================
✅ Batch inference completed!
Results saved to: test_results

📊 Summary:
  - Total images processed: 378
  - Images with rip currents: XXX
  - Total rip currents detected: XXX
  - Average per image: X.XX
```

---

## 📈 Step 7: Evaluate Model Performance

### Run Evaluation
```bash
python inference.py --evaluate
```

### Expected Metrics:
```
📊 Test Set Results:
  - mAP50: 0.XXXX
  - mAP50-95: 0.XXXX
  - Precision: 0.XXXX
  - Recall: 0.XXXX

  Segmentation Metrics:
  - Seg mAP50: 0.XXXX
  - Seg mAP50-95: 0.XXXX
```

### Understanding Metrics:
- **mAP50:** Mean Average Precision at IoU=0.50 (higher is better)
- **mAP50-95:** Mean Average Precision averaged over IoU thresholds 0.50-0.95
- **Precision:** Percentage of correct positive predictions
- **Recall:** Percentage of actual positives detected

---

## 🎯 Common Issues and Solutions

### Issue 1: GPU Out of Memory
**Error:** `CUDA out of memory`

**Solution:**
Edit `train.py` and reduce batch size:
```python
batch_size=8  # or even smaller (4, 2)
```

### Issue 2: CUDA Not Available
**Warning:** `No GPU detected. Training will use CPU`

**Solution:**
Install PyTorch with CUDA:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Issue 3: Dataset Not Found
**Error:** `Dataset configuration file not found`

**Solution:**
Ensure you've run the splitting script:
```bash
python split_dataset.py
```

### Issue 4: Import Error
**Error:** `No module named 'ultralytics'`

**Solution:**
Install dependencies:
```bash
pip install -r requirements.txt
```

---

## 🚀 Alternative: Use Quick Start Menu

For a guided experience, use the interactive menu:

```bash
python quick_start.py
```

This provides a user-friendly interface for all steps.

---

## ✅ Success Checklist

After completing all steps, you should have:

- [x] Installed all dependencies
- [x] Split dataset into train/val/test (80/10/10)
- [x] Visualized dataset samples
- [x] Trained YOLOv8 segmentation model
- [x] Generated training plots and metrics
- [x] Run inference on test images
- [x] Evaluated model performance

---

## 📚 Next Steps

1. **Optimize Model:**
   - Try larger model sizes (s, m, l)
   - Adjust hyperparameters
   - Increase training epochs

2. **Deploy Model:**
   - Export to ONNX format
   - Create web application
   - Integrate with real-time system

3. **Improve Dataset:**
   - Collect more training data
   - Add diverse conditions
   - Refine annotations

---

**Happy Training! 🌊**

