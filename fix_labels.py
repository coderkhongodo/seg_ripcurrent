"""
Fix Label Format for YOLOv8 Segmentation
=========================================

This script fixes the label files by:
1. Removing bounding box annotations (4 coordinates)
2. Keeping only polygon annotations (>4 coordinates)
3. Converting all class IDs to 0 (rip_current)

Original format issues:
- Mixed bounding box (class 0) and polygon (class 1) in same file
- Class ID should be 0 for all rip_current instances
- YOLOv8 segmentation only needs polygon coordinates
"""

import os
import shutil
from pathlib import Path


def fix_label_file(label_path):
    """
    Fix a single label file by removing bboxes and fixing class IDs.
    
    Args:
        label_path: Path to the label file
    
    Returns:
        tuple: (num_polygons_kept, num_bboxes_removed)
    """
    polygons = []
    bboxes_removed = 0
    
    with open(label_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split()
            if len(parts) < 3:
                continue
            
            class_id = parts[0]
            coords = parts[1:]
            
            # Check if it's a polygon (more than 4 coordinates = more than 2 points)
            if len(coords) > 4:
                # This is a polygon - keep it and set class_id to 0
                # Format: 0 x1 y1 x2 y2 x3 y3 ...
                polygon_line = '0 ' + ' '.join(coords)
                polygons.append(polygon_line)
            else:
                # This is a bounding box - remove it
                bboxes_removed += 1
    
    # Write back the fixed polygons
    with open(label_path, 'w') as f:
        for polygon in polygons:
            f.write(polygon + '\n')
    
    return len(polygons), bboxes_removed


def fix_all_labels(labels_dir, backup=True):
    """
    Fix all label files in the directory.
    
    Args:
        labels_dir: Path to labels directory
        backup: Whether to create backup before fixing
    """
    labels_dir = Path(labels_dir)
    
    if not labels_dir.exists():
        raise FileNotFoundError(f"Labels directory not found: {labels_dir}")
    
    # Create backup if requested
    if backup:
        backup_dir = labels_dir.parent / 'labels_backup'
        if backup_dir.exists():
            print(f"⚠️  Backup directory already exists: {backup_dir}")
            response = input("Overwrite backup? (y/n): ")
            if response.lower() != 'y':
                print("Backup skipped.")
                backup = False
        
        if backup:
            print(f"📦 Creating backup at: {backup_dir}")
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            shutil.copytree(labels_dir, backup_dir)
            print(f"✓ Backup created successfully")
    
    # Get all label files
    label_files = list(labels_dir.glob('*.txt'))
    
    print(f"\n🔧 Fixing {len(label_files)} label files...")
    print("=" * 70)
    
    total_polygons = 0
    total_bboxes_removed = 0
    files_with_no_polygons = []
    
    for i, label_file in enumerate(label_files, 1):
        num_polygons, num_bboxes = fix_label_file(label_file)
        total_polygons += num_polygons
        total_bboxes_removed += num_bboxes
        
        if num_polygons == 0:
            files_with_no_polygons.append(label_file.name)
        
        if i % 100 == 0:
            print(f"   Processed {i}/{len(label_files)} files...")
    
    print(f"✓ All files processed!")
    print("=" * 70)
    
    # Print summary
    print(f"\n📊 Summary:")
    print(f"   Total label files processed: {len(label_files)}")
    print(f"   Total polygons kept: {total_polygons}")
    print(f"   Total bounding boxes removed: {total_bboxes_removed}")
    print(f"   Files with no polygons: {len(files_with_no_polygons)}")
    
    if files_with_no_polygons:
        print(f"\n⚠️  Warning: {len(files_with_no_polygons)} files have no polygon annotations")
        print(f"   These files will be empty (which is OK if they're negative samples)")
        if len(files_with_no_polygons) <= 10:
            print(f"   Files: {', '.join(files_with_no_polygons)}")
    
    print(f"\n✅ Label fixing completed!")
    print(f"   All class IDs are now 0 (rip_current)")
    print(f"   All bounding boxes have been removed")
    print(f"   Only polygon segmentation annotations remain")
    
    if backup:
        print(f"\n💾 Original labels backed up to: {backup_dir}")


def verify_labels(labels_dir):
    """
    Verify that all labels are in correct format.
    
    Args:
        labels_dir: Path to labels directory
    """
    labels_dir = Path(labels_dir)
    label_files = list(labels_dir.glob('*.txt'))
    
    print(f"\n🔍 Verifying {len(label_files)} label files...")
    
    class_0_count = 0
    class_other_count = 0
    bbox_count = 0
    polygon_count = 0
    empty_files = 0
    
    for label_file in label_files:
        file_empty = True
        with open(label_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                file_empty = False
                parts = line.split()
                if len(parts) < 3:
                    continue
                
                class_id = parts[0]
                coords = parts[1:]
                
                if class_id == '0':
                    class_0_count += 1
                else:
                    class_other_count += 1
                
                if len(coords) == 4:
                    bbox_count += 1
                elif len(coords) > 4:
                    polygon_count += 1
        
        if file_empty:
            empty_files += 1
    
    print(f"\n📊 Verification Results:")
    print(f"   Class 0 (rip_current): {class_0_count}")
    print(f"   Other classes: {class_other_count}")
    print(f"   Bounding boxes: {bbox_count}")
    print(f"   Polygons: {polygon_count}")
    print(f"   Empty files: {empty_files}")
    
    if class_other_count == 0 and bbox_count == 0:
        print(f"\n✅ All labels are in correct format!")
        return True
    else:
        print(f"\n❌ Labels still have issues!")
        return False


def main():
    """
    Main function to fix label files.
    """
    print("=" * 70)
    print("YOLOv8 Segmentation Label Fixer")
    print("=" * 70)
    print("\nThis script will:")
    print("  1. Remove all bounding box annotations")
    print("  2. Keep only polygon segmentation annotations")
    print("  3. Convert all class IDs to 0 (rip_current)")
    print("  4. Create a backup of original labels")
    print("=" * 70)
    
    labels_dir = Path('data/labels')
    
    # Verify directory exists
    if not labels_dir.exists():
        print(f"\n❌ Error: Labels directory not found: {labels_dir}")
        return
    
    # Ask for confirmation
    print(f"\nLabels directory: {labels_dir.absolute()}")
    response = input("\nProceed with fixing labels? (y/n): ")
    
    if response.lower() != 'y':
        print("Operation cancelled.")
        return
    
    # Fix all labels
    fix_all_labels(labels_dir, backup=True)
    
    # Verify the fixes
    verify_labels(labels_dir)
    
    print("\n" + "=" * 70)
    print("Next steps:")
    print("  1. Run: python split_dataset.py")
    print("  2. Run: python train.py")
    print("=" * 70)


if __name__ == "__main__":
    main()

