# utils/datasets_numpy.py
import os
import math
import random
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import cv2

# Essential functions that are missing from your general.py
def img2label_paths(img_paths):
    """Define label paths as images/*.txt"""
    sa, sb = os.sep + 'images' + os.sep, os.sep + 'labels' + os.sep
    return [sb.join(x.rsplit(sa, 1)).rsplit('.', 1)[0] + '.txt' for x in img_paths]

def letterbox(img, new_shape=(640, 640), color=114, auto=True, scaleFill=False, scaleup=True):
    """
    Resize image to a 32-pixel-multiple rectangle 
    https://github.com/ultralytics/yolov3/issues/232
    """
    shape = img.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:  # only scale down, do not scale up (for better test mAP)
        r = min(r, 1.0)

    # Compute padding
    ratio = r, r  # width, height ratios
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
    if auto:  # minimum rectangle
        dw, dh = np.mod(dw, 32), np.mod(dh, 32)  # wh padding
    elif scaleFill:  # stretch
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]  # width, height ratios

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)  # add border
    return img, ratio, (dw, dh)

def xyxy2xywh(x):
    """
    Convert nx4 boxes from [x1, y1, x2, y2] to [x, y, w, h] 
    where xy1=top-left, xy2=bottom-right
    """
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[:, 0] = (x[:, 0] + x[:, 2]) / 2  # x center
    y[:, 1] = (x[:, 1] + x[:, 3]) / 2  # y center
    y[:, 2] = x[:, 2] - x[:, 0]  # width
    y[:, 3] = x[:, 3] - x[:, 1]  # height
    return y

def xywh2xyxy(x):
    """
    Convert nx4 boxes from [x, y, w, h] to [x1, y1, x2, y2] 
    where xy1=top-left, xy2=bottom-right
    """
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2  # top left x
    y[:, 1] = x[:, 1] - x[:, 3] / 2  # top left y
    y[:, 2] = x[:, 0] + x[:, 2] / 2  # bottom right x
    y[:, 3] = x[:, 1] + x[:, 3] / 2  # bottom right y
    return y

def scale_coords(img1_shape, coords, img0_shape, ratio_pad=None):
    """
    Rescale coords (xyxy) from img1_shape to img0_shape
    """
    if ratio_pad is None:  # calculate from img0_shape
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])  # gain  = old / new
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2  # wh padding
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]

    coords[:, [0, 2]] -= pad[0]  # x padding
    coords[:, [1, 3]] -= pad[1]  # y padding
    coords[:, :4] /= gain
    clip_coords(coords, img0_shape)
    return coords

def clip_coords(boxes, img_shape):
    """
    Clip bounding xyxy bounding boxes to image shape (height, width)
    """
    boxes[:, 0].clamp_(0, img_shape[1])  # x1
    boxes[:, 1].clamp_(0, img_shape[0])  # y1
    boxes[:, 2].clamp_(0, img_shape[1])  # x2
    boxes[:, 3].clamp_(0, img_shape[0])  # y2

class LoadNumpyArraysAndLabels(Dataset):
    def __init__(self, path, img_size=640, batch_size=16, augment=False, hyp=None, rect=False, 
                 cache_images=False, single_cls=False, stride=32, pad=0.0, prefix=''):
        self.img_size = img_size
        self.augment = augment
        self.rect = rect
        
        # Read the text file with base paths
        with open(path, "r") as file:
            self.img_files = [line.strip() for line in file.readlines() if line.strip()]
        
        print(f"{prefix}Found {len(self.img_files)} entries in dataset file")
        
        # Create numpy file paths by appending extensions
        self.rgb_files = [f + '_co.npy' for f in self.img_files]
        self.ir_files = [f + '_ir.npy' for f in self.img_files]
        self.label_files = img2label_paths(self.img_files)
        
        # Verify numpy files exist
        valid_indices = []
        for i, (rgb_file, ir_file) in enumerate(zip(self.rgb_files, self.ir_files)):
            if os.path.exists(rgb_file) and os.path.exists(ir_file):
                valid_indices.append(i)
            else:
                print(f"{prefix}WARNING: Missing numpy files for {os.path.basename(self.img_files[i])}")
        
        # Keep only valid entries
        if len(valid_indices) < len(self.img_files):
            self.img_files = [self.img_files[i] for i in valid_indices]
            self.rgb_files = [self.rgb_files[i] for i in valid_indices]
            self.ir_files = [self.ir_files[i] for i in valid_indices]
            self.label_files = [self.label_files[i] for i in valid_indices]
            print(f"{prefix}Filtered to {len(self.img_files)} valid numpy array pairs")
        
        # Load labels and shapes
        self.labels = []
        self.shapes = []

        for i, (rgb_file, label_file) in enumerate(zip(self.rgb_files, self.label_files)):
            try:
                # Load numpy array to get shape
                rgb_array = np.load(rgb_file)
                self.shapes.append(rgb_array.shape[:2])  # (height, width)
                
                # Load labels - ALWAYS create 2D arrays, even when empty
                labels = np.zeros((0, 5), dtype=np.float32)  # Default empty 2D array
                
                if os.path.exists(label_file):
                    with open(label_file, 'r') as f:
                        lines = f.read().strip().splitlines()
                        if lines:  # If file has content
                            labels_data = np.array([x.split() for x in lines], dtype=np.float32)
                            if labels_data.size > 0 and labels_data.ndim == 2:
                                labels = labels_data
                
                self.labels.append(labels)  # Always 2D array
                            
            except Exception as e:
                print(f"{prefix}Error loading {rgb_file}: {e}")
                self.shapes.append((640, 640))
                self.labels.append(np.zeros((0, 5), dtype=np.float32))
        
        self.n = len(self.img_files)
        self.indices = range(self.n)
        
        print(f"{prefix}Final dataset: {self.n} numpy array pairs")

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        # Load RGB numpy array (already in [0,1] range)
        rgb_array = np.load(self.rgb_files[index])
        h0, w0 = rgb_array.shape[:2]  # original height, width
        
        # Load IR numpy array (already in [0,1] range)
        ir_array = np.load(self.ir_files[index])
        if len(ir_array.shape) == 2:
            ir_array = np.expand_dims(ir_array, axis=2)  # Add channel dimension if needed
        
        # Letterbox (resize and pad) - use 114 for grayscale padding
        rgb_array, ratio, pad = letterbox(rgb_array, self.img_size, color=114, auto=False, scaleup=self.augment)
        ir_array, _, _ = letterbox(ir_array, self.img_size, color=114, auto=False, scaleup=self.augment)
        
        # Load and transform labels
        labels = self.labels[index].copy()
        if labels.size:
            # Labels are in YOLO format: [class, x_center, y_center, width, height] (normalized 0-1)
            
            # Convert from normalized to pixel coordinates for letterbox transformation
            x_center = labels[:, 1] * w0
            y_center = labels[:, 2] * h0  
            width = labels[:, 3] * w0
            height = labels[:, 4] * h0
            
            # Convert to x1, y1, x2, y2 in pixel coordinates
            x1 = x_center - width / 2
            y1 = y_center - height / 2
            x2 = x_center + width / 2
            y2 = y_center + height / 2
            
            # Apply letterbox transformation (resize + padding)
            x1 = ratio[0] * x1 + pad[0]
            y1 = ratio[1] * y1 + pad[1]
            x2 = ratio[0] * x2 + pad[0] 
            y2 = ratio[1] * y2 + pad[1]
            
            # Convert back to normalized YOLO format for the model
            new_width = x2 - x1
            new_height = y2 - y1
            x_center = (x1 + x2) / 2
            y_center = (y1 + y2) / 2
            
            # Normalize to new image size
            labels[:, 1] = x_center / rgb_array.shape[1]  # x_center
            labels[:, 2] = y_center / rgb_array.shape[0]  # y_center  
            labels[:, 3] = new_width / rgb_array.shape[1]  # width
            labels[:, 4] = new_height / rgb_array.shape[0]  # height
            
            # Clip coordinates to ensure they're within [0,1]
            labels[:, 1:5] = np.clip(labels[:, 1:5], 0, 1)
        
        # Convert to tensors (already in [0,1] range, no normalization needed)
        rgb_tensor = torch.from_numpy(rgb_array.transpose(2, 0, 1)).float()  # HWC to CHW
        ir_tensor = torch.from_numpy(ir_array.transpose(2, 0, 1) if len(ir_array.shape) == 3 
                                else ir_array[np.newaxis, :, :]).float()
        
        labels_out = torch.zeros((len(labels), 6))
        if len(labels):
            labels_out[:, 1:] = torch.from_numpy(labels)
        
        return rgb_tensor, ir_tensor, labels_out, self.img_files[index], ((h0, w0), (ratio, pad))

    @staticmethod
    def collate_fn(batch):
        img, ir, label, path, shapes = zip(*batch)
        for i, l in enumerate(label):
            l[:, 0] = i  # add target image index for build_targets()
        return torch.stack(img, 0), torch.stack(ir, 0), torch.cat(label, 0), path, shapes


def create_numpy_dataloader(path, img_size, batch_size, stride, opt, hyp=None, augment=False, 
                           cache=False, rect=False, workers=8, image_weights=False, quad=False, 
                           prefix='', pad=0.0):
    """
    Create a DataLoader for numpy arrays
    """
    
    dataset = LoadNumpyArraysAndLabels(
        path, 
        img_size=img_size, 
        batch_size=batch_size, 
        augment=augment, 
        hyp=hyp,
        rect=rect, 
        cache_images=cache,
        prefix=prefix
    )
    
    batch_size = min(batch_size, len(dataset))
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, workers])
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=not rect,
        num_workers=nw,
        pin_memory=True,
        collate_fn=LoadNumpyArraysAndLabels.collate_fn,
    )
    
    return dataloader, dataset