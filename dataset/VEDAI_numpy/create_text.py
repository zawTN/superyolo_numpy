import os
from pathlib import Path

def create_numpy_dataset_files():
    """Create dataset text files for numpy arrays in different folder"""
    
    # Original image text file
    original_file = "/home/y0zoua01/Workspace/SuperYOLO/dataset/VEDAI/fold01_write.txt"
    
    # New numpy text file
    numpy_file = "/home/y0zoua01/Workspace/SuperYOLO/dataset/VEDAI_numpy/fold01_write_numpy.txt"
    
    # Define numpy directory (change this to your actual numpy folder)
    numpy_dir = "/home/y0zoua01/Workspace/SuperYOLO/dataset/VEDAI_numpy/images"  # CHANGE THIS PATH
    
    print(f"Reading from: {original_file}")
    print(f"Writing to: {numpy_file}")
    print(f"Numpy directory: {numpy_dir}")
    
    # Read original file
    with open(original_file, 'r') as f:
        lines = f.readlines()
    
    # Filter lines that have corresponding numpy files
    valid_lines = []
    
    for line in lines:
        line = line.strip()
        if line:
            # Extract just the filename from the path (e.g., 00000000 from /home/.../images/00000000)
            filename = os.path.basename(line)
            
            # Create numpy file paths in the numpy directory
            rgb_npy_path = os.path.join(numpy_dir, filename + '_co.npy')
            ir_npy_path = os.path.join(numpy_dir, filename + '_ir.npy')
            
            if os.path.exists(rgb_npy_path) and os.path.exists(ir_npy_path):
                # Keep the same format as original but point to numpy directory
                numpy_path = os.path.join(numpy_dir, filename)
                valid_lines.append(numpy_path)
                print(f"✓ Found numpy files for: {filename}")
            else:
                print(f"✗ Missing numpy files for: {filename}")
                print(f"  RGB: {rgb_npy_path} - Exists: {os.path.exists(rgb_npy_path)}")
                print(f"  IR: {ir_npy_path} - Exists: {os.path.exists(ir_npy_path)}")
    
    # Write numpy file (same format as original but with numpy directory paths)
    with open(numpy_file, 'w') as f:
        for line in valid_lines:
            f.write(line + '\n')
    
    print(f"\nCreated numpy dataset file with {len(valid_lines)} entries")
    print(f"Original had {len(lines)} entries")
    
    # Show sample of created file
    print("\nSample entries in new numpy file:")
    for i, line in enumerate(valid_lines[:3]):
        print(f"  {i+1}. {line}")
    
    return len(valid_lines)

def verify_numpy_files():
    """Verify that numpy files are properly formatted"""
    import numpy as np
    
    numpy_file = "/home/y0zoua01/Workspace/SuperYOLO/dataset/VEDAI_numpy/fold01_write_numpy.txt"
    
    with open(numpy_file, 'r') as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
    
    print(f"\nVerifying {len(lines)} numpy files...")
    
    for i, line in enumerate(lines[:3]):  # Check first 3
        rgb_path = line + '_co.npy'
        ir_path = line + '_ir.npy'
        
        try:
            rgb_array = np.load(rgb_path)
            ir_array = np.load(ir_path)
            
            print(f"{i+1}. {os.path.basename(line)}:")
            print(f"   RGB shape: {rgb_array.shape}, range: [{rgb_array.min():.3f}, {rgb_array.max():.3f}]")
            print(f"   IR shape: {ir_array.shape}, range: [{ir_array.min():.3f}, {ir_array.max():.3f}]")
            
        except Exception as e:
            print(f"Error loading {os.path.basename(line)}: {e}")

if __name__ == "__main__":
    print("Creating numpy dataset files...")
    count = create_numpy_dataset_files()
    
    if count > 0:
        verify_numpy_files()
    else:
        print("No valid numpy files found. Please check the numpy directory path.")