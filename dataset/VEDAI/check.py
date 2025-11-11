import cv2


# Read as a grayscale image (1 channel)
thermal_img = cv2.imread('/home/y0zoua01/Workspace/SuperYOLO/dataset/VEDAI/images/00000000_ir.png', cv2.IMREAD_UNCHANGED)  # keeps original bit depth
print("Shape:", thermal_img.shape)
print("Dtype:", thermal_img.dtype) 

# Output will be (height, width, channels)
print("Number of channels:", thermal_img.shape[2] if len(thermal_img.shape) == 3 else 1)
