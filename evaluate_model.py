"""
Evaluate YOLOv8 Segmentation Model on Test Set
==============================================

This script evaluates the trained model on the test set and generates
detailed metrics and visualizations.
"""

from ultralytics import YOLO
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def evaluate_on_test_set(model_path, data_config='data.yaml'):
    """
    Evaluate model on test set.
    
    Args:
        model_path: Path to model weights
        data_config: Path to data.yaml
    """
    print("=" * 80)
    print("YOLOv8 Segmentation Model Evaluation - Rip Current Detection")
    print("=" * 80)
    
    # Load model
    print(f"\n[1/3] Loading model from: {model_path}")
    model = YOLO(model_path)
    print("✓ Model loaded successfully")
    
    # Run validation on test set
    print(f"\n[2/3] Running evaluation on test set...")
    print("This may take a few minutes...")
    
    results = model.val(
        data=data_config,
        split='test',  # Use test split
        batch=16,
        imgsz=640,
        plots=True,
        save_json=True,
        save_hybrid=True,
        conf=0.25,  # Confidence threshold
        iou=0.6,    # IoU threshold for NMS
        max_det=300,
        device='cuda' if model.device.type == 'cuda' else 'cpu'
    )
    
    print("✓ Evaluation completed")
    
    # Print results
    print(f"\n[3/3] Test Set Results:")
    print("=" * 80)
    
    print("\n📊 Box Detection Metrics:")
    print(f"   Precision:    {results.box.p[0]:.4f}")
    print(f"   Recall:       {results.box.r[0]:.4f}")
    print(f"   mAP50:        {results.box.map50:.4f}")
    print(f"   mAP50-95:     {results.box.map:.4f}")
    
    print("\n📊 Mask Segmentation Metrics:")
    print(f"   Precision:    {results.seg.p[0]:.4f}")
    print(f"   Recall:       {results.seg.r[0]:.4f}")
    print(f"   mAP50:        {results.seg.map50:.4f}")
    print(f"   mAP50-95:     {results.seg.map:.4f}")
    
    print("\n📈 Additional Metrics:")
    print(f"   Speed (preprocess):  {results.speed['preprocess']:.2f} ms")
    print(f"   Speed (inference):   {results.speed['inference']:.2f} ms")
    print(f"   Speed (postprocess): {results.speed['postprocess']:.2f} ms")
    
    print("\n" + "=" * 80)
    print("✅ Evaluation completed successfully!")
    print("=" * 80)
    
    return results


def compare_train_val_test(train_results_csv, test_results):
    """
    Compare training, validation, and test metrics.
    
    Args:
        train_results_csv: Path to training results CSV
        test_results: Test results from model.val()
    """
    print("\n" + "=" * 80)
    print("📊 Comparison: Train vs Val vs Test")
    print("=" * 80)
    
    # Read training results
    df = pd.read_csv(train_results_csv)
    df.columns = df.columns.str.strip()
    
    # Get best epoch metrics
    best_idx = df['metrics/mAP50-95(M)'].idxmax()
    
    # Create comparison table
    comparison = {
        'Split': ['Train (Best)', 'Validation (Best)', 'Test'],
        'Mask mAP50': [
            df.loc[best_idx, 'metrics/mAP50(M)'],
            df.loc[best_idx, 'metrics/mAP50(M)'],
            test_results.seg.map50
        ],
        'Mask mAP50-95': [
            df.loc[best_idx, 'metrics/mAP50-95(M)'],
            df.loc[best_idx, 'metrics/mAP50-95(M)'],
            test_results.seg.map
        ],
        'Precision': [
            df.loc[best_idx, 'metrics/precision(M)'],
            df.loc[best_idx, 'metrics/precision(M)'],
            test_results.seg.p[0]
        ],
        'Recall': [
            df.loc[best_idx, 'metrics/recall(M)'],
            df.loc[best_idx, 'metrics/recall(M)'],
            test_results.seg.r[0]
        ]
    }
    
    comp_df = pd.DataFrame(comparison)
    
    print("\n")
    print(comp_df.to_string(index=False))
    
    # Check for overfitting
    val_map = df.loc[best_idx, 'metrics/mAP50-95(M)']
    test_map = test_results.seg.map
    diff = abs(val_map - test_map)
    
    print(f"\n📉 Overfitting Analysis:")
    print(f"   Val mAP50-95:  {val_map:.4f}")
    print(f"   Test mAP50-95: {test_map:.4f}")
    print(f"   Difference:    {diff:.4f} ({diff/val_map*100:.2f}%)")
    
    if diff < 0.05:
        print("   Status: ✅ No significant overfitting")
    elif diff < 0.10:
        print("   Status: ⚠️  Slight overfitting")
    else:
        print("   Status: ❌ Significant overfitting detected")
    
    print("=" * 80)


def visualize_predictions(model_path, test_images_dir, output_dir='test_predictions', num_samples=10):
    """
    Visualize model predictions on test images.
    
    Args:
        model_path: Path to model weights
        test_images_dir: Path to test images directory
        output_dir: Output directory for predictions
        num_samples: Number of samples to visualize
    """
    print("\n" + "=" * 80)
    print("🎨 Generating Prediction Visualizations")
    print("=" * 80)
    
    # Load model
    model = YOLO(model_path)
    
    # Get test images
    test_images_dir = Path(test_images_dir)
    test_images = list(test_images_dir.glob('*.jpg'))[:num_samples]
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    print(f"\nProcessing {len(test_images)} test images...")
    
    for i, img_path in enumerate(test_images, 1):
        # Run inference
        results = model(img_path, conf=0.25, iou=0.6)
        
        # Save result
        output_path = output_dir / f"{img_path.stem}_pred.jpg"
        results[0].save(str(output_path))
        
        print(f"   [{i}/{len(test_images)}] Saved: {output_path.name}")
    
    print(f"\n✓ Predictions saved to: {output_dir}")
    print("=" * 80)


def main():
    """
    Main function to run evaluation.
    """
    print("\n" + "=" * 80)
    print("🎯 YOLOv8 Segmentation Model Evaluation")
    print("=" * 80)
    
    # Configuration
    model_path = 'runs/segment/rip_current_detection2/weights/best.pt'
    data_config = 'data.yaml'
    train_results_csv = 'runs/segment/rip_current_detection2/results.csv'
    test_images_dir = 'dataset/images/test'
    
    # Check if model exists
    if not Path(model_path).exists():
        print(f"\n❌ Error: Model not found at {model_path}")
        print("Please train the model first: python train.py")
        return
    
    # 1. Evaluate on test set
    test_results = evaluate_on_test_set(model_path, data_config)
    
    # 2. Compare with training/validation results
    if Path(train_results_csv).exists():
        compare_train_val_test(train_results_csv, test_results)
    
    # 3. Generate prediction visualizations
    response = input("\nGenerate prediction visualizations? (y/n): ")
    if response.lower() == 'y':
        num_samples = input("Number of samples to visualize (default: 10): ")
        num_samples = int(num_samples) if num_samples.isdigit() else 10
        visualize_predictions(model_path, test_images_dir, num_samples=num_samples)
    
    print("\n" + "=" * 80)
    print("✅ All evaluations completed!")
    print("=" * 80)
    print("\nNext steps:")
    print("  1. Review test set metrics")
    print("  2. Check prediction visualizations")
    print("  3. Deploy model if metrics are satisfactory")
    print("  4. Consider model improvements if needed")
    print("=" * 80)


if __name__ == "__main__":
    main()

