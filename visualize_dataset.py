"""
Dataset Visualization and Verification Script
==============================================

This script helps visualize the dataset and verify that the splitting
and labeling are correct before training.

Features:
- Display sample images with segmentation masks
- Verify label file format
- Check dataset statistics
- Visualize class distribution
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import random
from matplotlib.patches import Polygon as MplPolygon


def read_yolo_segmentation_label(label_path):
    """
    Read YOLOv8 segmentation label file.
    
    Args:
        label_path: Path to the label file
    
    Returns:
        list: List of (class_id, polygon_points) tuples
    """
    annotations = []
    
    if not label_path.exists():
        return annotations
    
    with open(label_path, 'r') as f:
        lines = f.readlines()
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        parts = line.split()
        if len(parts) < 7:  # Minimum: class_id + 3 points (x,y pairs)
            continue
        
        class_id = int(parts[0])
        coords = [float(x) for x in parts[1:]]
        
        # Group coordinates into (x, y) pairs
        points = [(coords[i], coords[i+1]) for i in range(0, len(coords), 2)]
        
        annotations.append((class_id, points))
    
    return annotations


def visualize_image_with_mask(image_path, label_path, class_names={0: 'rip_current'}):
    """
    Visualize an image with its segmentation mask overlay.
    
    Args:
        image_path: Path to the image file
        label_path: Path to the label file
        class_names: Dictionary mapping class IDs to names
    """
    # Read image
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Error: Could not read image {image_path}")
        return
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]
    
    # Read annotations
    annotations = read_yolo_segmentation_label(label_path)
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.imshow(image)
    
    # Draw polygons
    colors = plt.cm.rainbow(np.linspace(0, 1, len(class_names)))
    
    for class_id, points in annotations:
        # Convert normalized coordinates to pixel coordinates
        pixel_points = [(x * width, y * height) for x, y in points]
        
        # Create polygon
        polygon = MplPolygon(
            pixel_points,
            fill=True,
            alpha=0.4,
            facecolor=colors[class_id],
            edgecolor=colors[class_id],
            linewidth=2
        )
        ax.add_patch(polygon)
        
        # Add label
        centroid_x = np.mean([p[0] for p in pixel_points])
        centroid_y = np.mean([p[1] for p in pixel_points])
        
        class_name = class_names.get(class_id, f'Class {class_id}')
        ax.text(
            centroid_x, centroid_y,
            class_name,
            color='white',
            fontsize=12,
            fontweight='bold',
            ha='center',
            va='center',
            bbox=dict(boxstyle='round', facecolor=colors[class_id], alpha=0.7)
        )
    
    # Set title
    title = f"{image_path.name}"
    if annotations:
        title += f" - {len(annotations)} object(s)"
    else:
        title += " - No objects (negative sample)"
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.axis('off')
    
    plt.tight_layout()
    return fig


def visualize_random_samples(dataset_dir, split='train', num_samples=6, class_names={0: 'rip_current'}):
    """
    Visualize random samples from a dataset split.
    
    Args:
        dataset_dir: Path to the dataset directory
        split: Dataset split ('train', 'val', or 'test')
        num_samples: Number of samples to visualize
        class_names: Dictionary mapping class IDs to names
    """
    dataset_dir = Path(dataset_dir)
    images_dir = dataset_dir / 'images' / split
    labels_dir = dataset_dir / 'labels' / split
    
    # Get all image files
    image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
    
    if not image_files:
        print(f"No images found in {images_dir}")
        return
    
    # Randomly sample images
    sample_images = random.sample(image_files, min(num_samples, len(image_files)))
    
    # Create subplot grid
    rows = (num_samples + 2) // 3
    cols = min(3, num_samples)
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    if num_samples == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for idx, image_path in enumerate(sample_images):
        # Read image
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        
        # Read label
        label_path = labels_dir / (image_path.stem + '.txt')
        annotations = read_yolo_segmentation_label(label_path)
        
        # Display image
        axes[idx].imshow(image)
        
        # Draw polygons
        colors = plt.cm.rainbow(np.linspace(0, 1, max(len(class_names), 1)))
        
        for class_id, points in annotations:
            pixel_points = [(x * width, y * height) for x, y in points]
            
            polygon = MplPolygon(
                pixel_points,
                fill=True,
                alpha=0.4,
                facecolor=colors[class_id],
                edgecolor=colors[class_id],
                linewidth=2
            )
            axes[idx].add_patch(polygon)
        
        # Set title
        title = image_path.name
        if annotations:
            title += f"\n{len(annotations)} rip current(s)"
        else:
            title += "\nNo rip currents"
        
        axes[idx].set_title(title, fontsize=10)
        axes[idx].axis('off')
    
    # Hide unused subplots
    for idx in range(len(sample_images), len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle(f'Random Samples from {split.upper()} Set', fontsize=16, fontweight='bold')
    plt.tight_layout()
    return fig


def analyze_dataset_statistics(dataset_dir):
    """
    Analyze and display dataset statistics.
    
    Args:
        dataset_dir: Path to the dataset directory
    """
    dataset_dir = Path(dataset_dir)
    
    print("\n" + "=" * 70)
    print("Dataset Statistics Analysis")
    print("=" * 70)
    
    splits = ['train', 'val', 'test']
    stats = {}
    
    for split in splits:
        images_dir = dataset_dir / 'images' / split
        labels_dir = dataset_dir / 'labels' / split
        
        if not images_dir.exists():
            continue
        
        # Count images
        image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
        total_images = len(image_files)
        
        # Count images with/without objects
        images_with_objects = 0
        images_without_objects = 0
        total_objects = 0
        
        for img_file in image_files:
            label_file = labels_dir / (img_file.stem + '.txt')
            annotations = read_yolo_segmentation_label(label_file)
            
            if annotations:
                images_with_objects += 1
                total_objects += len(annotations)
            else:
                images_without_objects += 1
        
        stats[split] = {
            'total': total_images,
            'with_objects': images_with_objects,
            'without_objects': images_without_objects,
            'total_objects': total_objects
        }
        
        print(f"\n{split.upper()} Split:")
        print(f"  Total images: {total_images}")
        print(f"  Images with rip currents: {images_with_objects} ({images_with_objects/total_images*100:.1f}%)")
        print(f"  Images without rip currents: {images_without_objects} ({images_without_objects/total_images*100:.1f}%)")
        print(f"  Total rip current instances: {total_objects}")
        if images_with_objects > 0:
            print(f"  Average instances per positive image: {total_objects/images_with_objects:.2f}")
    
    print("\n" + "=" * 70)
    
    return stats


def main():
    """
    Main function to run dataset visualization and analysis.
    """
    print("=" * 70)
    print("Dataset Visualization and Verification Tool")
    print("=" * 70)
    
    dataset_dir = Path('dataset')
    
    if not dataset_dir.exists():
        print(f"\n❌ Dataset directory not found: {dataset_dir}")
        print("Please run split_dataset.py first to create the dataset.")
        return
    
    # Analyze statistics
    print("\n[1/3] Analyzing dataset statistics...")
    stats = analyze_dataset_statistics(dataset_dir)
    
    # Visualize training samples
    print("\n[2/3] Visualizing training samples...")
    fig_train = visualize_random_samples(dataset_dir, split='train', num_samples=6)
    plt.savefig('visualization_train_samples.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: visualization_train_samples.png")
    
    # Visualize validation samples
    print("\n[3/3] Visualizing validation samples...")
    fig_val = visualize_random_samples(dataset_dir, split='val', num_samples=6)
    plt.savefig('visualization_val_samples.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: visualization_val_samples.png")
    
    print("\n" + "=" * 70)
    print("✅ Visualization completed!")
    print("=" * 70)
    print("\nGenerated files:")
    print("  - visualization_train_samples.png")
    print("  - visualization_val_samples.png")
    print("\nYou can now review these visualizations to verify the dataset.")
    print("=" * 70)
    
    # Show plots
    plt.show()


if __name__ == "__main__":
    main()

