# Install required libs
#!pip install -q pillow torch torchvision transformers timm matplotlib

import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import torch
from torchvision import transforms
from timm import create_model

# Upload image
from google.colab import files
print("Upload a person image:")
uploaded = files.upload()
filename = list(uploaded)[0]
img = Image.open(filename).convert("RGB")
plt.imshow(img)
plt.title("Original Image")
plt.axis("off")
plt.show()

# Use DeepLabV3 for segmentation (pretrained on COCO)
import torchvision
deeplab = torchvision.models.segmentation.deeplabv3_resnet50(pretrained=True).eval()

preprocess = transforms.Compose([
    transforms.Resize((480, 480)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
input_tensor = preprocess(img).unsqueeze(0)

with torch.no_grad():
    output = deeplab(input_tensor)['out'][0]
mask = output.argmax(0).cpu().numpy()

# COCO labels: 15=person, 17=cat, 18=dog, etc.
person_mask = (mask == 15).astype(np.uint8) * 255
person_mask_img = Image.fromarray(person_mask).resize(img.size)
plt.imshow(person_mask_img, cmap='gray')
plt.title("Person Mask")
plt.axis("off")
plt.show()

# Simulate "upper region" mask: take upper half of detected person mask
upper_mask_np = np.array(person_mask_img)
h = upper_mask_np.shape[0]
upper_mask_np[h//2:, :] = 0  # Only upper half
upper_mask_img = Image.fromarray(upper_mask_np)
plt.imshow(upper_mask_img, cmap='gray')
plt.title("Upper Region Mask")
plt.axis("off")
plt.show()

# Replace mask color (e.g., with red)
img_np = np.array(img)
overlay = img_np.copy()
overlay[upper_mask_np == 255] = [220, 53, 69]  # Red
alpha = 0.7
result = (img_np * (1 - alpha) + overlay * alpha).astype(np.uint8)

plt.figure(figsize=(12,4))
plt.subplot(1,3,1); plt.imshow(img); plt.axis("off"); plt.title("Original")
plt.subplot(1,3,2); plt.imshow(upper_mask_img, cmap='gray'); plt.axis("off"); plt.title("Upper Mask")
plt.subplot(1,3,3); plt.imshow(result); plt.axis("off"); plt.title("Color Replaced")
plt.show()