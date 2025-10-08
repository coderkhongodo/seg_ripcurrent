"""
YOLOv8 Segmentation Training Script for Rip Current Detection
==============================================================

Task Description: Rip current detection using segmentation algorithm

This script trains a YOLOv8 segmentation model to detect and segment rip currents
in beach/ocean images. The model learns to identify dangerous rip current patterns
that can help in beach safety applications.

Features:
- Uses YOLOv8 segmentation architecture (not detection or classification)
- Trains on custom rip current dataset
- Includes validation during training
- Saves best model weights
- Generates training metrics and visualizations
"""

from ultralytics import YOLO
import torch
from pathlib import Path
import yaml


def check_dataset_config(config_path='data.yaml'):
    """
    Verify that the dataset configuration file exists and is properly formatted.
    
    Args:
        config_path: Path to the YAML configuration file
    
    Returns:
        dict: Loaded configuration dictionary
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(
            f"Dataset configuration file not found: {config_path}\n"
            f"Please ensure data.yaml exists in the current directory."
        )
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Verify required fields
    required_fields = ['path', 'train', 'val', 'nc', 'names']
    missing_fields = [field for field in required_fields if field not in config]
    
    if missing_fields:
        raise ValueError(f"Missing required fields in {config_path}: {missing_fields}")
    
    print(f"✓ Dataset configuration loaded successfully")
    print(f"  - Dataset path: {config['path']}")
    print(f"  - Number of classes: {config['nc']}")
    print(f"  - Class names: {config['names']}")
    
    return config


def check_gpu_availability():
    """
    Check if GPU is available for training.
    
    Returns:
        str: Device string ('cuda' or 'cpu')
    """
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"✓ GPU available: {gpu_name}")
        print(f"  - GPU memory: {gpu_memory:.2f} GB")
        return 'cuda'
    else:
        print("⚠ No GPU detected. Training will use CPU (slower)")
        return 'cpu'


def train_rip_current_model(
    model_size='n',
    epochs=300,
    imgsz=640,
    batch_size=16,
    data_config='data.yaml',
    project='runs/segment',
    name='rip_current_detection',
    pretrained=True,
    device=None,
    patience=50,
    save_period=10,
    workers=8,
    optimizer='auto',
    lr0=0.01,
    verbose=True
):
    """
    Train YOLOv8 segmentation model for rip current detection.
    
    Args:
        model_size: YOLOv8 model size ('n', 's', 'm', 'l', 'x')
                   n=nano (fastest), s=small, m=medium, l=large, x=xlarge (most accurate)
        epochs: Number of training epochs
        imgsz: Input image size (must be multiple of 32)
        batch_size: Batch size for training
        data_config: Path to dataset YAML configuration
        project: Project directory for saving results
        name: Experiment name
        pretrained: Use pretrained weights (recommended)
        device: Device to use ('cuda', 'cpu', or None for auto-detect)
        patience: Early stopping patience (epochs without improvement)
        save_period: Save checkpoint every N epochs
        workers: Number of dataloader workers
        optimizer: Optimizer ('SGD', 'Adam', 'AdamW', 'auto')
        lr0: Initial learning rate
        verbose: Print verbose output
    
    Returns:
        YOLO: Trained model object
    """
    print("=" * 80)
    print("YOLOv8 Segmentation Training - Rip Current Detection")
    print("=" * 80)
    print("\n📋 Task Description:")
    print("   Rip current detection using segmentation algorithm")
    print("   Detecting and segmenting dangerous rip current patterns in ocean images")
    print("=" * 80)
    
    # Step 1: Check dataset configuration
    print("\n[Step 1/5] Checking dataset configuration...")
    config = check_dataset_config(data_config)
    
    # Step 2: Check GPU availability
    print("\n[Step 2/5] Checking hardware...")
    if device is None:
        device = check_gpu_availability()
    
    # Step 3: Load YOLOv8 segmentation model
    print(f"\n[Step 3/5] Loading YOLOv8{model_size}-seg model...")
    
    # Model naming: yolov8n-seg.pt, yolov8s-seg.pt, etc.
    # The '-seg' suffix indicates segmentation task (not detection or classification)
    model_name = f'yolov8{model_size}-seg.pt' if pretrained else f'yolov8{model_size}-seg.yaml'
    
    try:
        model = YOLO(model_name)
        print(f"✓ Model loaded: {model_name}")
        if pretrained:
            print("  - Using pretrained weights (transfer learning)")
        else:
            print("  - Training from scratch")
    except Exception as e:
        raise RuntimeError(f"Failed to load model: {e}")
    
    # Step 4: Configure training parameters
    print(f"\n[Step 4/5] Configuring training parameters...")
    print(f"  - Epochs: {epochs}")
    print(f"  - Image size: {imgsz}x{imgsz}")
    print(f"  - Batch size: {batch_size}")
    print(f"  - Device: {device}")
    print(f"  - Optimizer: {optimizer}")
    print(f"  - Initial learning rate: {lr0}")
    print(f"  - Early stopping patience: {patience} epochs")
    
    # Step 5: Start training
    print(f"\n[Step 5/5] Starting training...")
    print("=" * 80)
    
    try:
        results = model.train(
            data=data_config,           # Path to dataset YAML
            epochs=epochs,              # Number of epochs
            imgsz=imgsz,               # Image size
            batch=batch_size,          # Batch size
            device=device,             # Device (cuda/cpu)
            project=project,           # Project directory
            name=name,                 # Experiment name
            pretrained=pretrained,     # Use pretrained weights
            optimizer=optimizer,       # Optimizer
            lr0=lr0,                   # Initial learning rate
            patience=patience,         # Early stopping patience
            save=True,                 # Save checkpoints
            save_period=save_period,   # Save every N epochs
            workers=workers,           # Number of workers
            verbose=verbose,           # Verbose output
            plots=True,                # Generate plots
            
            # Augmentation parameters (can be adjusted)
            hsv_h=0.015,              # HSV-Hue augmentation
            hsv_s=0.7,                # HSV-Saturation augmentation
            hsv_v=0.4,                # HSV-Value augmentation
            degrees=0.0,              # Rotation augmentation
            translate=0.1,            # Translation augmentation
            scale=0.5,                # Scale augmentation
            shear=0.0,                # Shear augmentation
            perspective=0.0,          # Perspective augmentation
            flipud=0.0,               # Vertical flip probability
            fliplr=0.5,               # Horizontal flip probability
            mosaic=1.0,               # Mosaic augmentation probability
            mixup=0.0,                # Mixup augmentation probability
            
            # Additional settings
            val=True,                 # Validate during training
            rect=False,               # Rectangular training
            cos_lr=False,             # Cosine learning rate scheduler
            close_mosaic=10,          # Disable mosaic last N epochs
        )
        
        print("\n" + "=" * 80)
        print("✅ Training completed successfully!")
        print("=" * 80)
        
        # Print results summary
        print("\n📊 Training Results:")
        print(f"  - Best model saved at: {model.trainer.best}")
        print(f"  - Last model saved at: {model.trainer.last}")
        print(f"  - Results directory: {model.trainer.save_dir}")
        
        print("\n📈 Performance Metrics:")
        # Note: best_epoch attribute may not exist in all YOLOv8 versions
        if hasattr(model.trainer, 'best_epoch'):
            print(f"  - Best epoch: {model.trainer.best_epoch}")
        if hasattr(model.trainer, 'best_fitness'):
            print(f"  - Best fitness: {model.trainer.best_fitness:.4f}")
        print(f"  - Total epochs trained: {model.trainer.epoch + 1}")
        
        print("\n📁 Generated Files:")
        print(f"  - Training plots: {model.trainer.save_dir}/results.png")
        print(f"  - Confusion matrix: {model.trainer.save_dir}/confusion_matrix.png")
        print(f"  - Validation predictions: {model.trainer.save_dir}/val_batch*_pred.jpg")
        
        print("\n🎯 Next Steps:")
        print("  1. Review training plots and metrics")
        print("  2. Validate model on test set")
        print("  3. Run inference on new images")
        print("  4. Export model for deployment (ONNX, TensorRT, etc.)")
        print("=" * 80)
        
        return model
        
    except Exception as e:
        print("\n" + "=" * 80)
        print(f"❌ Training failed with error: {e}")
        print("=" * 80)
        raise


def main():
    """
    Main function to execute training with default parameters.
    
    You can modify these parameters based on your requirements:
    - model_size: 'n' (fastest) to 'x' (most accurate)
    - epochs: More epochs = better training (but risk of overfitting)
    - imgsz: Larger images = more detail (but slower training)
    - batch_size: Larger batch = faster training (but needs more GPU memory)
    """
    
    # Training configuration
    # Adjust these parameters based on your hardware and requirements
    model = train_rip_current_model(
        model_size='n',              # Options: 'n', 's', 'm', 'l', 'x'
        epochs=300,                  # Number of training epochs
        imgsz=640,                   # Input image size (640x640)
        batch_size=16,               # Batch size (reduce if GPU memory error)
        data_config='data.yaml',     # Dataset configuration file
        project='runs/segment',      # Results directory
        name='rip_current_detection', # Experiment name
        pretrained=True,             # Use pretrained weights (recommended)
        device=None,                 # Auto-detect GPU/CPU
        patience=50,                 # Early stopping patience
        save_period=10,              # Save checkpoint every 10 epochs
        workers=8,                   # Number of dataloader workers
        optimizer='auto',            # Optimizer (auto, SGD, Adam, AdamW)
        lr0=0.01,                    # Initial learning rate
        verbose=True                 # Print detailed output
    )
    
    return model


if __name__ == "__main__":
    main()

