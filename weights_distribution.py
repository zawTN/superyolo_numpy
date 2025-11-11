import torch
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Load YOLO model (replace with your model path)
model_path = "/home/y0zoua01/Workspace/SuperYOLO/runs/kaist/IR_only/exp/weights/IR_only.pt"   # or your custom trained model
model = torch.load(model_path, map_location="cpu")
#print(model)
# Some YOLO checkpoints save model in a dict
if isinstance(model, dict) and "model" in model:
    model = model["model"]

# Collect all weights
weights = []
for param in model.parameters():
    weights.extend(param.detach().cpu().numpy().ravel())

weights = np.array(weights)
print(weights.min())
print(weights.max())

# Plot histogram
sns.histplot(weights, bins=100,kde=False)
plt.title("YOLO Model Weights Distribution")
plt.xlabel("Weight Value")
plt.ylabel("Frequency")

# Save instead of showing
plt.savefig("/home/y0zoua01/Workspace/SuperYOLO/yolo_weights_histogram.png")
plt.close()