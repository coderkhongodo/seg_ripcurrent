# YOLOv8 Segmentation for Rip Current Detection

**Task Description:** Rip current detection using segmentation algorithm

This project implements a YOLOv8 instance segmentation model to detect and segment rip currents in beach/ocean images. Rip currents are dangerous water currents that can pose serious safety risks to swimmers. This AI-powered detection system can help improve beach safety by automatically identifying these hazardous conditions.

## IMPORTANT: Label Format Issue Fixed

**The original dataset had mixed label formats (bounding boxes + polygons). This has been fixed!**

- **Solution:** Run `fix_labels.py` to convert all labels to proper YOLOv8 segmentation format
- **Status:** All 2,466 label files have been corrected
- **Backup:** Original labels saved in `data/labels_backup/`

## Training Results

**Model:** YOLOv8n-seg (Best Epoch: 154)

```
Mask Segmentation Metrics:
  mAP50-95:  47.15%
  mAP50:     91.99%
  Precision: 88.69%
  Recall:    86.42%
  Speed:     ~2ms (Real-time)
```

**Best Model:** `runs/segment/rip_current_detection2/weights/best.pt`

## Mục Lục

- [Tổng Quan Dự Án](#tổng-quan-dự-án)
- [Cài Đặt](#cài-đặt)
- [Sử Dụng Model](#sử-dụng-model)
- [Training Model](#training-model)
- [Thay Đổi Model](#thay-đổi-model)
- [Cấu Trúc Dataset](#cấu-trúc-dataset)
- [Troubleshooting](#troubleshooting)

## Tổng Quan Dự Án

### Rip Current (Vùng Biển Xa Bờ) là gì?

Rip current là dòng nước mạnh, hẹp chảy ra xa bờ biển. Chúng là nguyên nhân chính gây đuối nước và rất khó phát hiện bằng mắt thường. Dự án này sử dụng AI để tự động phát hiện các dòng nước nguy hiểm này.

### Kiến Trúc Model

- **Framework:** YOLOv8 (Ultralytics)
- **Task:** Instance Segmentation (Phân đoạn thực thể)
- **Input:** Ảnh RGB của bãi biển/đại dương
- **Output:** Mask phân đoạn vùng rip current

### Ứng Dụng Thực Tế

- Hệ thống cảnh báo tự động tại bãi biển
- Hỗ trợ nhân viên cứu hộ phát hiện nguy hiểm
- Ứng dụng mobile cảnh báo cho người bơi
- Nghiên cứu khoa học về rip currents

## Cài Đặt

### Yêu Cầu Hệ Thống
- Python 3.8 trở lên
- CUDA-capable GPU (khuyến nghị, không bắt buộc)
- 8GB+ RAM (16GB+ khuyến nghị)

### Bước 1: Clone hoặc Download Project
```bash
cd seg_ripcurrent
```

### Bước 2: Cài Đặt Dependencies
```bash
pip install -r requirements.txt
```

### Bước 3: Kiểm Tra Cài Đặt
```bash
python -c "import ultralytics; print(ultralytics.__version__)"
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
```

---

## Sử Dụng Model

### Quick Start - Inference

Model đã được train sẵn và sẵn sàng sử dụng!

**Model location:** `runs/segment/rip_current_detection2/weights/best.pt`

#### 1. Inference trên ảnh đơn

```python
from ultralytics import YOLO

# Load model đã train
model = YOLO('runs/segment/rip_current_detection2/weights/best.pt')

# Chạy inference
results = model('path/to/image.jpg')

# Hiển thị kết quả
results[0].show()

# Lưu kết quả
results[0].save('output.jpg')

# Lấy thông tin chi tiết
for result in results:
    boxes = result.boxes      # Bounding boxes
    masks = result.masks      # Segmentation masks
    probs = result.probs      # Class probabilities
```

#### 2. Inference trên nhiều ảnh

```python
# Inference trên thư mục
results = model('dataset/images/test/')

# Hoặc dùng script có sẵn
```

```bash
python inference.py --source dataset/images/test --output test_results
```

#### 3. Inference trên video

```python
from ultralytics import YOLO

model = YOLO('runs/segment/rip_current_detection2/weights/best.pt')

# Process video
results = model('video.mp4', stream=True)

for result in results:
    result.show()  # Hiển thị từng frame
```

#### 4. Evaluate trên test set

```bash
python evaluate_model.py
```

Kết quả sẽ được lưu trong thư mục `test_predictions/`

**Đường dẫn đầy đủ:** `/root/seg_ripcurrent/test_predictions/`

---

## Training Model

### Lưu Ý Quan Trọng

Dataset gốc có vấn đề về label format (đã được sửa). Nếu bạn có dataset mới hoặc muốn train lại:

### Bước 1: Sửa Labels (Nếu Cần)

```bash
# Chỉ chạy nếu labels chưa được sửa
python fix_labels.py
```

Script này sẽ:
- Xóa bounding box annotations
- Giữ lại polygon annotations
- Chuyển tất cả class ID về 0
- Tạo backup tự động

### Bước 2: Split Dataset

```bash
python split_dataset.py
```

Tạo cấu trúc:
```
dataset/
├── images/
│   ├── train/    # 80% (3,017 ảnh)
│   ├── val/      # 10% (378 ảnh)
│   └── test/     # 10% (378 ảnh)
└── labels/
    ├── train/
    ├── val/
    └── test/
```

### Bước 3: Train Model

```bash
python train.py
```

**Cấu hình mặc định:**
- Model: YOLOv8n-seg (nano - nhanh nhất)
- Epochs: 300
- Batch size: 16
- Image size: 640x640
- Early stopping: 50 epochs

**Kết quả sẽ được lưu trong:**
```
runs/segment/rip_current_detection/
├── weights/
│   ├── best.pt          # Model tốt nhất
│   └── last.pt          # Epoch cuối
├── results.png          # Training curves
├── confusion_matrix.png # Confusion matrix
└── val_batch*_pred.jpg  # Validation predictions
```

---

## Thay Đổi Model

### Cách Thay Đổi Model Size

Mở file `train.py` và tìm dòng **256**:

```python
# File: train.py
# Dòng 256-272

def main():
    """
    Main function to execute training with default parameters.
    """

    # Training configuration
    # Adjust these parameters based on your hardware and requirements
    model = train_rip_current_model(
        model_size='n',              # THAY ĐỔI TẠI ĐÂY
        epochs=100,                  # Số epochs
        imgsz=640,                   # Kích thước ảnh
        batch_size=16,               # Batch size
        data_config='data.yaml',     # Dataset config
        project='runs/segment',      # Thư mục lưu kết quả
        name='rip_current_detection', # Tên experiment
        pretrained=True,             # Dùng pretrained weights
        device=None,                 # Auto-detect GPU/CPU
        patience=50,                 # Early stopping patience
        save_period=10,              # Lưu checkpoint mỗi 10 epochs
        workers=8,                   # Số workers
        optimizer='auto',            # Optimizer
        lr0=0.01,                    # Learning rate
        verbose=True                 # In chi tiết
    )

    return model
```

### Các Tùy Chọn Model Size

| Parameter | Model | Params | Speed | Accuracy | Khuyến Nghị |
|-----------|-------|--------|-------|----------|-------------|
| `'n'` | YOLOv8n-seg | 3.4M | Fastest | Good | Testing, Real-time |
| `'s'` | YOLOv8s-seg | 11.8M | Fast | Better | **Khuyến nghị** |
| `'m'` | YOLOv8m-seg | 27.3M | Moderate | Great | High accuracy |
| `'l'` | YOLOv8l-seg | 46.0M | Slow | Excellent | Best accuracy |
| `'x'` | YOLOv8x-seg | 71.8M | Slowest | Best | Maximum accuracy |

### Ví Dụ Cấu Hình

#### Cấu hình 1: Model Nhỏ, Nhanh (Hiện tại)
```python
model = train_rip_current_model(
    model_size='n',      # Nano - nhanh nhất
    epochs=300,
    batch_size=16,
    imgsz=640,
)
```

#### Cấu hình 2: Cân Bằng (Khuyến nghị)
```python
model = train_rip_current_model(
    model_size='s',      # Small - cân bằng tốt
    epochs=300,
    batch_size=16,       # Giảm xuống 8 nếu GPU out of memory
    imgsz=640,
)
```

#### Cấu hình 3: Độ Chính Xác Cao
```python
model = train_rip_current_model(
    model_size='m',      # Medium - accuracy cao
    epochs=300,
    batch_size=8,        # Giảm batch size
    imgsz=1280,          # Tăng resolution
)
```

#### Cấu hình 4: Maximum Accuracy
```python
model = train_rip_current_model(
    model_size='l',      # Large - accuracy tối đa
    epochs=500,          # Train lâu hơn
    batch_size=4,        # Batch size nhỏ
    imgsz=1280,          # Resolution cao
)
```

### Các Tham Số Khác

#### Thay đổi Epochs
```python
epochs=300,          # Mặc định
epochs=500,          # Train lâu hơn
epochs=100,          # Train nhanh (testing)
```

#### Thay đổi Batch Size
```python
batch_size=16,       # Mặc định (cần ~8GB GPU)
batch_size=8,        # Nếu GPU out of memory
batch_size=4,        # GPU nhỏ (<6GB)
batch_size=32,       # GPU lớn (>16GB)
```

#### Thay đổi Image Size
```python
imgsz=640,           # Mặc định - nhanh
imgsz=1280,          # Độ phân giải cao - chậm hơn
imgsz=320,           # Nhanh nhất - accuracy thấp
```

#### Thay đổi Learning Rate
```python
lr0=0.01,            # Mặc định
lr0=0.001,           # Learning rate thấp (stable)
lr0=0.1,             # Learning rate cao (risky)
```

### Khi Nào Dùng Model Nào?

| Tình Huống | Model Size | Lý Do |
|------------|------------|-------|
| Testing, thử nghiệm | `'n'` | Nhanh, ít tài nguyên |
| Production, real-time | `'s'` | Cân bằng tốt |
| Accuracy quan trọng | `'m'` hoặc `'l'` | Độ chính xác cao |
| Research, offline | `'l'` hoặc `'x'` | Accuracy tối đa |
| GPU nhỏ (<6GB) | `'n'` hoặc `'s'` | Ít memory |
| GPU lớn (>16GB) | `'m'`, `'l'`, `'x'` | Tận dụng GPU |

### So Sánh Kết Quả Dự Kiến

| Model | mAP50-95 | mAP50 | Training Time | Inference Speed |
|-------|----------|-------|---------------|-----------------|
| YOLOv8n-seg | 47% | 92% | ~1h | ~2ms |
| YOLOv8s-seg | 52% | 94% | ~2h | ~3ms |
| YOLOv8m-seg | 57% | 95% | ~4h | ~5ms |
| YOLOv8l-seg | 60% | 96% | ~6h | ~8ms |

*Thời gian training trên RTX 3090, 300 epochs*

---

## Cấu Trúc Dataset

### Dataset Gốc
```
data/
├── images/              # 3,773 ảnh
│   ├── rip-*.jpg       # 2,466 ảnh CÓ rip currents
│   └── img_*.jpg       # 1,307 ảnh KHÔNG CÓ rip currents
├── labels/             # 2,466 labels (đã sửa)
│   └── rip-*.txt       # Polygon annotations
└── labels_backup/      # Backup labels gốc
```

### Dataset Sau Khi Split
```
dataset/
├── images/
│   ├── train/          # 3,017 ảnh (80%)
│   ├── val/            # 378 ảnh (10%)
│   └── test/           # 378 ảnh (10%)
└── labels/
    ├── train/
    ├── val/
    └── test/
```

### Thống Kê Dataset
- **Tổng số ảnh:** 3,773
- **Ảnh có rip currents:** 2,466 (65.4%)
- **Ảnh không có rip currents:** 1,307 (34.6%)
- **Số instances:** 2,577 rip current instances
- **Định dạng:** YOLOv8 segmentation (polygon)

---

## Troubleshooting

### Lỗi: "no labels found in segment set"

**Nguyên nhân:** Labels chưa được sửa đúng format

**Giải pháp:**
```bash
python fix_labels.py
```

### Lỗi: "Dataset not found"

**Nguyên nhân:** Dataset chưa được split

**Giải pháp:**
```bash
python split_dataset.py
```

### Lỗi: "CUDA out of memory"

**Nguyên nhân:** GPU không đủ memory

**Giải pháp:** Giảm batch size trong `train.py`:
```python
batch_size=8,  # hoặc 4, 2
```

### Lỗi: "Model not found"

**Nguyên nhân:** Chưa train model

**Giải pháp:**
```bash
python train.py
```

### Warning: "No GPU detected"

**Nguyên nhân:** CUDA chưa được cài đặt

**Giải pháp:**
```bash
# Cài PyTorch với CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Không tìm thấy ảnh kết quả

**Vị trí ảnh inference:**
```
/root/seg_ripcurrent/test_predictions/
```

**Hoặc:**
```
runs/segment/rip_current_detection2/
```

---
