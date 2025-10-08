"""
YOLOv8 Segmentation Inference Script for Rip Current Detection
===============================================================

This script performs inference using a trained YOLOv8 segmentation model
to detect and segment rip currents in new images.

Features:
- Load trained model weights
- Run inference on single images or batches
- Visualize results with segmentation masks
- Save annotated images
- Export results to various formats
"""

from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon


def load_model(model_path='runs/segment/rip_current_detection/weights/best.pt'):
    """
    Load a trained YOLOv8 segmentation model.
    
    Args:
        model_path: Path to the model weights file
    
    Returns:
        YOLO: Loaded model object
    """
    model_path = Path(model_path)
    
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model weights not found: {model_path}\n"
            f"Please train the model first using train.py"
        )
    
    print(f"Loading model from: {model_path}")
    model = YOLO(str(model_path))
    print(f"✓ Model loaded successfully")
    
    return model


def run_inference(model, image_path, conf_threshold=0.25, iou_threshold=0.45):
    """
    Run inference on a single image.
    
    Args:
        model: Loaded YOLO model
        image_path: Path to the input image
        conf_threshold: Confidence threshold for detections
        iou_threshold: IoU threshold for NMS
    
    Returns:
        Results object containing predictions
    """
    results = model.predict(
        source=str(image_path),
        conf=conf_threshold,
        iou=iou_threshold,
        verbose=False
    )
    
    return results[0]


def visualize_results(image_path, results, save_path=None, show=True):
    """
    Visualize segmentation results with masks and labels.
    
    Args:
        image_path: Path to the original image
        results: Results object from inference
        save_path: Path to save the visualization (optional)
        show: Whether to display the image
    """
    # Read original image
    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.imshow(image)
    
    # Check if there are any detections
    if results.masks is not None and len(results.masks) > 0:
        masks = results.masks.data.cpu().numpy()
        boxes = results.boxes.data.cpu().numpy()
        
        # Color for rip current
        color = np.array([1.0, 0.0, 0.0])  # Red
        
        for idx, (mask, box) in enumerate(zip(masks, boxes)):
            # Get confidence score
            conf = box[4]
            
            # Resize mask to image size
            mask_resized = cv2.resize(mask, (width, height))
            
            # Create colored overlay
            colored_mask = np.zeros((height, width, 3))
            colored_mask[mask_resized > 0.5] = color
            
            # Overlay mask on image
            alpha = 0.4
            image_overlay = image.copy()
            image_overlay = (1 - alpha) * image + alpha * colored_mask * 255
            image_overlay = image_overlay.astype(np.uint8)
            
            # Update display
            ax.imshow(image_overlay)
            
            # Draw bounding box
            x1, y1, x2, y2 = box[:4]
            rect = plt.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                fill=False,
                edgecolor='red',
                linewidth=2
            )
            ax.add_patch(rect)
            
            # Add label
            label = f'Rip Current {conf:.2f}'
            ax.text(
                x1, y1 - 10,
                label,
                color='white',
                fontsize=12,
                fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='red', alpha=0.7)
            )
        
        title = f"{Path(image_path).name} - {len(masks)} Rip Current(s) Detected"
    else:
        title = f"{Path(image_path).name} - No Rip Currents Detected"
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.axis('off')
    
    plt.tight_layout()
    
    # Save if requested
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved visualization to: {save_path}")
    
    # Show if requested
    if show:
        plt.show()
    else:
        plt.close()
    
    return fig


def batch_inference(model, image_dir, output_dir, conf_threshold=0.25, iou_threshold=0.45):
    """
    Run inference on a batch of images.
    
    Args:
        model: Loaded YOLO model
        image_dir: Directory containing input images
        output_dir: Directory to save results
        conf_threshold: Confidence threshold for detections
        iou_threshold: IoU threshold for NMS
    """
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all image files
    image_files = list(image_dir.glob('*.jpg')) + list(image_dir.glob('*.png'))
    
    if not image_files:
        print(f"No images found in {image_dir}")
        return
    
    print(f"\nProcessing {len(image_files)} images...")
    print("=" * 70)
    
    results_summary = []
    
    for idx, image_path in enumerate(image_files, 1):
        print(f"[{idx}/{len(image_files)}] Processing: {image_path.name}")
        
        # Run inference
        results = run_inference(model, image_path, conf_threshold, iou_threshold)
        
        # Count detections
        num_detections = len(results.masks) if results.masks is not None else 0
        
        # Save visualization
        save_path = output_dir / f"{image_path.stem}_result.jpg"
        visualize_results(image_path, results, save_path=save_path, show=False)
        
        # Store summary
        results_summary.append({
            'image': image_path.name,
            'detections': num_detections
        })
        
        print(f"  - Detected {num_detections} rip current(s)")
    
    print("=" * 70)
    print(f"✅ Batch inference completed!")
    print(f"Results saved to: {output_dir}")
    
    # Print summary
    print("\n📊 Summary:")
    total_detections = sum(r['detections'] for r in results_summary)
    images_with_detections = sum(1 for r in results_summary if r['detections'] > 0)
    
    print(f"  - Total images processed: {len(image_files)}")
    print(f"  - Images with rip currents: {images_with_detections}")
    print(f"  - Total rip currents detected: {total_detections}")
    print(f"  - Average per image: {total_detections/len(image_files):.2f}")


def evaluate_on_test_set(model, data_yaml='data.yaml'):
    """
    Evaluate the model on the test set.
    
    Args:
        model: Loaded YOLO model
        data_yaml: Path to dataset configuration file
    """
    print("\nEvaluating model on test set...")
    print("=" * 70)
    
    # Run validation on test set
    results = model.val(
        data=data_yaml,
        split='test',
        save_json=True,
        save_hybrid=True,
        plots=True
    )
    
    print("\n📊 Test Set Results:")
    print(f"  - mAP50: {results.box.map50:.4f}")
    print(f"  - mAP50-95: {results.box.map:.4f}")
    print(f"  - Precision: {results.box.mp:.4f}")
    print(f"  - Recall: {results.box.mr:.4f}")
    
    if hasattr(results, 'seg'):
        print(f"\n  Segmentation Metrics:")
        print(f"  - Seg mAP50: {results.seg.map50:.4f}")
        print(f"  - Seg mAP50-95: {results.seg.map:.4f}")
    
    print("=" * 70)
    
    return results


def main():
    """
    Main function for command-line interface.
    """
    parser = argparse.ArgumentParser(
        description='YOLOv8 Segmentation Inference - Rip Current Detection'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        default='runs/segment/rip_current_detection/weights/best.pt',
        help='Path to model weights'
    )
    
    parser.add_argument(
        '--source',
        type=str,
        required=True,
        help='Path to input image or directory'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='inference_results',
        help='Path to output directory'
    )
    
    parser.add_argument(
        '--conf',
        type=float,
        default=0.25,
        help='Confidence threshold (default: 0.25)'
    )
    
    parser.add_argument(
        '--iou',
        type=float,
        default=0.45,
        help='IoU threshold for NMS (default: 0.45)'
    )
    
    parser.add_argument(
        '--evaluate',
        action='store_true',
        help='Evaluate on test set'
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("YOLOv8 Segmentation Inference - Rip Current Detection")
    print("=" * 70)
    
    # Load model
    model = load_model(args.model)
    
    # Evaluate on test set if requested
    if args.evaluate:
        evaluate_on_test_set(model)
        return
    
    # Check if source is a file or directory
    source_path = Path(args.source)
    
    if not source_path.exists():
        print(f"❌ Source not found: {source_path}")
        return
    
    if source_path.is_file():
        # Single image inference
        print(f"\nRunning inference on: {source_path}")
        results = run_inference(model, source_path, args.conf, args.iou)
        
        # Visualize and save
        output_path = Path(args.output) / f"{source_path.stem}_result.jpg"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        visualize_results(source_path, results, save_path=output_path, show=True)
        
        # Print detection count
        num_detections = len(results.masks) if results.masks is not None else 0
        print(f"\n✓ Detected {num_detections} rip current(s)")
        
    elif source_path.is_dir():
        # Batch inference
        batch_inference(model, source_path, args.output, args.conf, args.iou)
    
    else:
        print(f"❌ Invalid source: {source_path}")


if __name__ == "__main__":
    main()

