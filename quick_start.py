"""
Quick Start Script for Rip Current Detection Project
=====================================================

This script provides an interactive menu to guide you through the entire
workflow from dataset preparation to model training and inference.

Usage:
    python quick_start.py
"""

import os
import sys
from pathlib import Path


def print_header(title):
    """Print a formatted header."""
    print("\n" + "=" * 70)
    print(title.center(70))
    print("=" * 70)


def print_menu():
    """Print the main menu."""
    print_header("Rip Current Detection - Quick Start Menu")
    print("\n📋 Available Options:\n")
    print("  1. Check Prerequisites")
    print("  2. Split Dataset (Train/Val/Test)")
    print("  3. Visualize Dataset")
    print("  4. Train Model")
    print("  5. Run Inference on Test Images")
    print("  6. Evaluate Model on Test Set")
    print("  7. View Project Structure")
    print("  8. Install Dependencies")
    print("  0. Exit")
    print("\n" + "=" * 70)


def check_prerequisites():
    """Check if all prerequisites are met."""
    print_header("Checking Prerequisites")
    
    issues = []
    
    # Check Python version
    print("\n[1/5] Checking Python version...")
    python_version = sys.version_info
    if python_version.major >= 3 and python_version.minor >= 8:
        print(f"  ✓ Python {python_version.major}.{python_version.minor}.{python_version.micro}")
    else:
        print(f"  ✗ Python version too old: {python_version.major}.{python_version.minor}")
        issues.append("Python 3.8+ required")
    
    # Check required packages
    print("\n[2/5] Checking required packages...")
    required_packages = ['ultralytics', 'torch', 'cv2', 'sklearn', 'yaml', 'matplotlib']
    
    for package in required_packages:
        try:
            if package == 'cv2':
                __import__('cv2')
            elif package == 'sklearn':
                __import__('sklearn')
            elif package == 'yaml':
                __import__('yaml')
            else:
                __import__(package)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} not found")
            issues.append(f"Package '{package}' not installed")
    
    # Check data directory
    print("\n[3/5] Checking data directory...")
    data_dir = Path('data')
    if data_dir.exists():
        images_dir = data_dir / 'images'
        labels_dir = data_dir / 'labels'
        
        if images_dir.exists() and labels_dir.exists():
            num_images = len(list(images_dir.glob('*.jpg'))) + len(list(images_dir.glob('*.png')))
            num_labels = len(list(labels_dir.glob('*.txt')))
            print(f"  ✓ Data directory found")
            print(f"    - Images: {num_images}")
            print(f"    - Labels: {num_labels}")
        else:
            print(f"  ✗ Missing images or labels directory")
            issues.append("Data directory structure incorrect")
    else:
        print(f"  ✗ Data directory not found")
        issues.append("Data directory not found")
    
    # Check required scripts
    print("\n[4/5] Checking required scripts...")
    required_scripts = ['split_dataset.py', 'train.py', 'inference.py', 'data.yaml']
    
    for script in required_scripts:
        if Path(script).exists():
            print(f"  ✓ {script}")
        else:
            print(f"  ✗ {script} not found")
            issues.append(f"Script '{script}' not found")
    
    # Check GPU availability
    print("\n[5/5] Checking GPU availability...")
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            print(f"  ✓ GPU available: {gpu_name}")
        else:
            print(f"  ⚠ No GPU detected (training will be slower on CPU)")
    except:
        print(f"  ⚠ Cannot check GPU (torch not installed)")
    
    # Summary
    print("\n" + "=" * 70)
    if issues:
        print("❌ Issues found:")
        for issue in issues:
            print(f"  - {issue}")
        print("\nPlease resolve these issues before proceeding.")
    else:
        print("✅ All prerequisites met! You're ready to start.")
    print("=" * 70)


def split_dataset():
    """Run the dataset splitting script."""
    print_header("Splitting Dataset")
    print("\nThis will split your data into train/val/test sets (80/10/10)...")
    
    confirm = input("\nProceed? (y/n): ").strip().lower()
    if confirm == 'y':
        os.system('python split_dataset.py')
    else:
        print("Cancelled.")


def visualize_dataset():
    """Run the dataset visualization script."""
    print_header("Visualizing Dataset")
    print("\nThis will create visualizations of your dataset...")
    
    if not Path('dataset').exists():
        print("\n❌ Dataset not found. Please split the dataset first (Option 2).")
        return
    
    confirm = input("\nProceed? (y/n): ").strip().lower()
    if confirm == 'y':
        os.system('python visualize_dataset.py')
    else:
        print("Cancelled.")


def train_model():
    """Run the training script."""
    print_header("Training Model")
    print("\nThis will train a YOLOv8 segmentation model on your dataset...")
    print("\n⚠ Training may take several hours depending on your hardware.")
    
    if not Path('dataset').exists():
        print("\n❌ Dataset not found. Please split the dataset first (Option 2).")
        return
    
    print("\nTraining Configuration:")
    print("  - Model: YOLOv8n-seg (nano)")
    print("  - Epochs: 100")
    print("  - Image Size: 640x640")
    print("  - Batch Size: 16")
    
    confirm = input("\nProceed? (y/n): ").strip().lower()
    if confirm == 'y':
        os.system('python train.py')
    else:
        print("Cancelled.")


def run_inference():
    """Run inference on test images."""
    print_header("Running Inference")
    
    model_path = Path('runs/segment/rip_current_detection/weights/best.pt')
    
    if not model_path.exists():
        print("\n❌ Trained model not found. Please train the model first (Option 4).")
        return
    
    print("\nSelect inference mode:")
    print("  1. Single image")
    print("  2. Batch (directory of images)")
    print("  3. Test set from dataset")
    
    choice = input("\nEnter choice (1-3): ").strip()
    
    if choice == '1':
        image_path = input("Enter image path: ").strip()
        os.system(f'python inference.py --model {model_path} --source "{image_path}"')
    
    elif choice == '2':
        dir_path = input("Enter directory path: ").strip()
        os.system(f'python inference.py --model {model_path} --source "{dir_path}"')
    
    elif choice == '3':
        test_dir = Path('dataset/images/test')
        if test_dir.exists():
            os.system(f'python inference.py --model {model_path} --source "{test_dir}"')
        else:
            print("\n❌ Test directory not found.")
    
    else:
        print("Invalid choice.")


def evaluate_model():
    """Evaluate model on test set."""
    print_header("Evaluating Model on Test Set")
    
    model_path = Path('runs/segment/rip_current_detection/weights/best.pt')
    
    if not model_path.exists():
        print("\n❌ Trained model not found. Please train the model first (Option 4).")
        return
    
    confirm = input("\nProceed with evaluation? (y/n): ").strip().lower()
    if confirm == 'y':
        os.system(f'python inference.py --model {model_path} --source dummy --evaluate')
    else:
        print("Cancelled.")


def view_project_structure():
    """Display the project structure."""
    print_header("Project Structure")
    
    structure = """
detect_rip/
│
├── data/                          # Original dataset
│   ├── images/                    # All images (rip-*.jpg and img_*.jpg)
│   └── labels/                    # Label files for images with rip currents
│
├── dataset/                       # Split dataset (created by split_dataset.py)
│   ├── images/
│   │   ├── train/                 # Training images (80%)
│   │   ├── val/                   # Validation images (10%)
│   │   └── test/                  # Test images (10%)
│   └── labels/
│       ├── train/                 # Training labels
│       ├── val/                   # Validation labels
│       └── test/                  # Test labels
│
├── runs/                          # Training results (created during training)
│   └── segment/
│       └── rip_current_detection/
│           ├── weights/
│           │   ├── best.pt        # Best model weights
│           │   └── last.pt        # Last epoch weights
│           ├── results.png        # Training curves
│           └── ...
│
├── split_dataset.py               # Dataset splitting script
├── train.py                       # Training script
├── inference.py                   # Inference script
├── visualize_dataset.py           # Dataset visualization script
├── quick_start.py                 # This script
├── data.yaml                      # Dataset configuration
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation
    """
    
    print(structure)


def install_dependencies():
    """Install required dependencies."""
    print_header("Installing Dependencies")
    
    print("\nThis will install all required Python packages...")
    confirm = input("\nProceed? (y/n): ").strip().lower()
    
    if confirm == 'y':
        os.system('pip install -r requirements.txt')
    else:
        print("Cancelled.")


def main():
    """Main function to run the interactive menu."""
    while True:
        print_menu()
        choice = input("\nEnter your choice (0-8): ").strip()
        
        if choice == '0':
            print("\n👋 Goodbye!")
            break
        
        elif choice == '1':
            check_prerequisites()
        
        elif choice == '2':
            split_dataset()
        
        elif choice == '3':
            visualize_dataset()
        
        elif choice == '4':
            train_model()
        
        elif choice == '5':
            run_inference()
        
        elif choice == '6':
            evaluate_model()
        
        elif choice == '7':
            view_project_structure()
        
        elif choice == '8':
            install_dependencies()
        
        else:
            print("\n❌ Invalid choice. Please enter a number between 0 and 8.")
        
        input("\nPress Enter to continue...")


if __name__ == "__main__":
    main()

