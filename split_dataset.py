"""
YOLOv8 Segmentation Dataset Splitter for Rip Current Detection
================================================================

This script splits the rip current dataset into train/validation/test sets
with stratified sampling to maintain class balance across all splits.

Dataset Structure:
- Images with rip currents: rip-*.jpg (with corresponding label files)
- Images without rip currents: img_*.jpg (no label files - negative samples)

Split Ratio: 80% train, 10% validation, 10% test
"""

import os
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split
import random
import numpy as np

# Set random seeds for reproducibility
random.seed(42)
np.random.seed(42)


def create_directory_structure(base_path):
    """
    Create YOLOv8 segmentation directory structure.
    
    YOLOv8 requires:
    - dataset/
        - images/
            - train/
            - val/
            - test/
        - labels/
            - train/
            - val/
            - test/
    """
    splits = ['train', 'val', 'test']
    
    for split in splits:
        # Create image directories
        img_dir = base_path / 'images' / split
        img_dir.mkdir(parents=True, exist_ok=True)
        
        # Create label directories
        label_dir = base_path / 'labels' / split
        label_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"✓ Created directory structure at: {base_path}")


def get_image_files(data_dir):
    """
    Categorize images into two classes:
    - Class 1 (with rip): Images starting with 'rip-'
    - Class 0 (without rip): Images starting with 'img_'
    
    Returns:
        tuple: (images_with_rip, images_without_rip)
    """
    images_dir = Path(data_dir) / 'images'
    
    # Get all image files
    all_images = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
    
    # Separate images by class
    images_with_rip = [img for img in all_images if img.stem.startswith('rip-')]
    images_without_rip = [img for img in all_images if img.stem.startswith('img_')]
    
    print(f"\n📊 Dataset Statistics:")
    print(f"   Total images: {len(all_images)}")
    print(f"   Images WITH rip currents: {len(images_with_rip)}")
    print(f"   Images WITHOUT rip currents: {len(images_without_rip)}")
    print(f"   Class balance: {len(images_with_rip)/(len(all_images))*100:.1f}% positive")
    
    return images_with_rip, images_without_rip


def stratified_split(images_with_rip, images_without_rip, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    """
    Perform stratified split to maintain class balance across all splits.
    
    Args:
        images_with_rip: List of image paths with rip currents
        images_without_rip: List of image paths without rip currents
        train_ratio: Proportion for training set (default: 0.8)
        val_ratio: Proportion for validation set (default: 0.1)
        test_ratio: Proportion for test set (default: 0.1)
    
    Returns:
        dict: Dictionary containing train, val, test splits
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"
    
    # Split images WITH rip currents
    # First split: separate test set
    train_val_with, test_with = train_test_split(
        images_with_rip, 
        test_size=test_ratio, 
        random_state=42
    )
    
    # Second split: separate train and val from remaining
    val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
    train_with, val_with = train_test_split(
        train_val_with, 
        test_size=val_ratio_adjusted, 
        random_state=42
    )
    
    # Split images WITHOUT rip currents (same ratios)
    train_val_without, test_without = train_test_split(
        images_without_rip, 
        test_size=test_ratio, 
        random_state=42
    )
    
    train_without, val_without = train_test_split(
        train_val_without, 
        test_size=val_ratio_adjusted, 
        random_state=42
    )
    
    # Combine both classes for each split
    splits = {
        'train': train_with + train_without,
        'val': val_with + val_without,
        'test': test_with + test_without
    }
    
    # Shuffle each split
    for split_name in splits:
        random.shuffle(splits[split_name])
    
    # Print split statistics
    print(f"\n📈 Split Statistics:")
    for split_name, images in splits.items():
        with_rip = sum(1 for img in images if img.stem.startswith('rip-'))
        without_rip = sum(1 for img in images if img.stem.startswith('img_'))
        total = len(images)
        print(f"   {split_name.upper():5s}: {total:4d} images "
              f"({with_rip:4d} with rip, {without_rip:4d} without) "
              f"- {with_rip/total*100:.1f}% positive")
    
    return splits


def copy_files(splits, source_data_dir, dest_dataset_dir):
    """
    Copy image and label files to the appropriate split directories.
    
    For images without rip currents (img_*.jpg), we create empty label files
    to indicate they are valid samples with no objects.
    """
    source_images_dir = Path(source_data_dir) / 'images'
    source_labels_dir = Path(source_data_dir) / 'labels'
    dest_dataset_dir = Path(dest_dataset_dir)
    
    print(f"\n📁 Copying files to dataset directory...")
    
    for split_name, image_list in splits.items():
        print(f"   Processing {split_name} split...")
        
        dest_images_dir = dest_dataset_dir / 'images' / split_name
        dest_labels_dir = dest_dataset_dir / 'labels' / split_name
        
        for img_path in image_list:
            # Copy image file
            dest_img_path = dest_images_dir / img_path.name
            shutil.copy2(img_path, dest_img_path)
            
            # Handle label file
            label_filename = img_path.stem + '.txt'
            source_label_path = source_labels_dir / label_filename
            dest_label_path = dest_labels_dir / label_filename
            
            if source_label_path.exists():
                # Copy existing label file (for images with rip currents)
                shutil.copy2(source_label_path, dest_label_path)
            else:
                # Create empty label file (for images without rip currents)
                # Empty file indicates valid image with no objects
                dest_label_path.touch()
    
    print(f"✓ All files copied successfully!")


def main():
    """
    Main function to execute the dataset splitting process.
    """
    print("=" * 70)
    print("YOLOv8 Segmentation Dataset Splitter - Rip Current Detection")
    print("=" * 70)
    
    # Define paths
    source_data_dir = Path('data')
    dest_dataset_dir = Path('dataset')
    
    # Verify source directory exists
    if not source_data_dir.exists():
        raise FileNotFoundError(f"Source data directory not found: {source_data_dir}")
    
    # Step 1: Create directory structure
    print("\n[Step 1/4] Creating directory structure...")
    create_directory_structure(dest_dataset_dir)
    
    # Step 2: Get and categorize image files
    print("\n[Step 2/4] Analyzing dataset...")
    images_with_rip, images_without_rip = get_image_files(source_data_dir)
    
    # Step 3: Perform stratified split
    print("\n[Step 3/4] Performing stratified split...")
    splits = stratified_split(
        images_with_rip, 
        images_without_rip, 
        train_ratio=0.8, 
        val_ratio=0.1, 
        test_ratio=0.1
    )
    
    # Step 4: Copy files to destination
    print("\n[Step 4/4] Copying files...")
    copy_files(splits, source_data_dir, dest_dataset_dir)
    
    print("\n" + "=" * 70)
    print("✅ Dataset splitting completed successfully!")
    print("=" * 70)
    print(f"\nDataset location: {dest_dataset_dir.absolute()}")
    print("\nNext steps:")
    print("  1. Review the generated dataset structure")
    print("  2. Check the data.yaml configuration file")
    print("  3. Run the training script: python train.py")
    print("=" * 70)


if __name__ == "__main__":
    main()

