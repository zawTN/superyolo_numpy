import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import shutil

def convert_images_to_numpy_same_structure(
    image_dir,
    output_dir=None,
    rgb_suffix='_co',
    ir_suffix='_ir',
    label_dir=None
):
    """
    Convert PNG images to numpy arrays while preserving the original file structure and naming.
    """
    image_dir = Path(image_dir)
    
    if output_dir is None:
        output_dir = image_dir  # Save numpy files in the same directory as images
    else:
        output_dir = Path(output_dir)
        # Copy the directory structure
        shutil.copytree(image_dir, output_dir, dirs_exist_ok=True)
    
    # Find all RGB images - FIXED: Only look for actual files, not multiple extensions
    rgb_files = []
    
    # First, try to find exact matches with common extensions
    for ext in ['.png', '.jpg', '.jpeg', '.tiff', '.bmp']:
        files = list(image_dir.rglob(f'*{rgb_suffix}{ext}'))
        rgb_files.extend(files)
        print(f"Found {len(files)} files with extension {ext}")
    
    # Remove duplicates and sort
    rgb_files = sorted(list(set(rgb_files)))
    print(f"Total unique RGB files found: {len(rgb_files)}")
    
    if len(rgb_files) == 0:
        # Alternative search pattern
        print("Trying alternative search pattern...")
        all_files = list(image_dir.rglob('*'))
        rgb_files = [f for f in all_files if rgb_suffix in f.stem and f.is_file()]
        print(f"Found {len(rgb_files)} RGB files with alternative search")
    
    # Verify files actually exist and are readable
    valid_rgb_files = []
    for f in rgb_files:
        if f.exists():
            try:
                img = cv2.imread(str(f))
                if img is not None:
                    valid_rgb_files.append(f)
            except:
                continue
    
    print(f"Valid readable RGB files: {len(valid_rgb_files)}")
    
    if len(valid_rgb_files) == 0:
        print("No valid RGB files found. Available files in directory:")
        for f in list(image_dir.rglob('*'))[:20]:  # Show first 20 files
            if f.is_file():
                print(f"  {f}")
        return output_dir
    
    # Convert images to numpy arrays
    successful_conversions = 0
    for rgb_file in tqdm(valid_rgb_files, desc="Converting images to numpy"):
        try:
            # Get the relative path to maintain directory structure
            if output_dir != image_dir:
                relative_path = rgb_file.relative_to(image_dir)
                rgb_output_path = output_dir / relative_path
            else:
                rgb_output_path = rgb_file
            
            # Load RGB image
            rgb_img = cv2.imread(str(rgb_file))
            if rgb_img is None:
                print(f"Warning: Could not load {rgb_file}")
                continue
                
            # Convert to [0,1] range and save as .npy with same name
            rgb_array = rgb_img.astype(np.float32) / 255.0
            npy_path = rgb_output_path.with_suffix('.npy')
            np.save(npy_path, rgb_array)
            
            # Find and convert corresponding IR image
            stem = rgb_file.stem.replace(rgb_suffix, '')
            ir_found = False
            
            # Look for IR file with same base name but different suffix
            for ext in ['.png', '.jpg', '.jpeg', '.tiff', '.bmp']:
                ir_file_candidate = rgb_file.parent / f"{stem}{ir_suffix}{ext}"
                if ir_file_candidate.exists():
                    ir_img = cv2.imread(str(ir_file_candidate), cv2.IMREAD_GRAYSCALE)
                    if ir_img is not None:
                        # Determine output path for IR
                        if output_dir != image_dir:
                            ir_relative_path = ir_file_candidate.relative_to(image_dir)
                            ir_output_path = output_dir / ir_relative_path
                        else:
                            ir_output_path = ir_file_candidate
                        
                        ir_array = ir_img.astype(np.float32) / 255.0
                        ir_array = np.expand_dims(ir_array, axis=-1)  # Add channel dimension
                        ir_npy_path = ir_output_path.with_suffix('.npy')
                        np.save(ir_npy_path, ir_array)
                        ir_found = True
                        successful_conversions += 1
                        break
            
            if not ir_found:
                print(f"Warning: No IR image found for {stem}")
                
            # Copy label file if available
            if label_dir:
                label_file = Path(label_dir) / f"{stem}.txt"
                if label_file.exists():
                    if output_dir != image_dir:
                        label_output_dir = output_dir / Path(label_dir).name
                        label_output_dir.mkdir(exist_ok=True)
                        label_save_path = label_output_dir / f"{stem}.txt"
                    else:
                        label_save_path = image_dir / f"{stem}.txt"
                    
                    shutil.copy2(label_file, label_save_path)
                    
        except Exception as e:
            print(f"Error processing {rgb_file}: {e}")
    
    print(f"Conversion complete. Successfully converted {successful_conversions} image pairs")
    print(f"Numpy files saved in {output_dir}")
    
    # Print sample of converted files
    sample_npy_files = list(output_dir.rglob('*_co.npy'))[:5]
    print("Sample converted files:")
    for f in sample_npy_files:
        print(f"  {f}")
        ir_npy = f.with_name(f.name.replace('_co.npy', '_ir.npy'))
        print(f"  IR: {ir_npy} - Exists: {ir_npy.exists()}")
    
    return output_dir
convert_images_to_numpy_same_structure(
    image_dir="/home/y0zoua01/Workspace/SuperYOLO/dataset/VEDAI_1024/images", 
    output_dir="/home/y0zoua01/Workspace/SuperYOLO/dataset/VEDAI_numpy/images",
    label_dir="/home/y0zoua01/Workspace/SuperYOLO/dataset/VEDAI_1024/labels" )