# 2. Imports
from PIL import Image
import numpy as np
import torch
from transformers import AutoModelForImageEditing, AutoProcessor
import matplotlib.pyplot as plt
from google.colab import files


print(transformers.__version__)  # Should be 4.39.0 or newer

# 3. Upload image
print("Upload your image (person photo):")
uploaded_img = files.upload()
img_path = list(uploaded_img.keys())[0]
input_image = Image.open(img_path).convert("RGB")

# 4. Region Selection
print("\nSelect region to try on:")
print("1. Upper Region (shirt, jacket, top)")
print("2. Lower Region (pants, skirt)")
region_choice = input("Enter 1 for Upper, 2 for Lower: ").strip()

# 5. Generate mask (simple: person mask + crop to region)
# For production, use cloth segmentation or SAM; here, use DeepLabV3 for "person" + vertical split
import torchvision
from torchvision import transforms

deeplab = torchvision.models.segmentation.deeplabv3_resnet50(pretrained=True).eval()
preprocess = transforms.Compose([
    transforms.Resize((480, 480)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
input_tensor = preprocess(input_image).unsqueeze(0)
with torch.no_grad():
    output = deeplab(input_tensor)['out'][0]
mask = output.argmax(0).cpu().numpy()
person_mask = (mask == 15).astype(np.uint8) * 255
person_mask_img = Image.fromarray(person_mask).resize(input_image.size)

# Crop to region: upper/lower
mask_np = np.array(person_mask_img)
h = mask_np.shape[0]
if region_choice == "1":
    mask_np[h//2:, :] = 0  # upper half
else:
    mask_np[:h//2, :] = 0  # lower half
final_mask = Image.fromarray(mask_np)

plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.imshow(input_image)
plt.title("Original")
plt.axis("off")
plt.subplot(1,2,2)
plt.imshow(final_mask, cmap='gray')
plt.title("Selected Region Mask")
plt.axis("off")
plt.show()

# 6. Prompt input
prompt = input("\nDescribe the desired clothing item (e.g., 'A Hawaiian shirt'): ")


model_id = "Qwen/Qwen-Image-Edit"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageEditing.from_pretrained(model_id)

inputs = processor(images=input_image, prompt=prompt, mask_image=final_mask, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, guidance_scale=7.5)
result_image = processor.post_process(outputs)[0]

plt.figure(figsize=(15,5))
plt.subplot(1,3,1)
plt.imshow(input_image)
plt.title("Original Image")
plt.axis("off")
plt.subplot(1,3,2)
plt.imshow(final_mask, cmap='gray')
plt.title("Mask")
plt.axis("off")
plt.subplot(1,3,3)
plt.imshow(result_image)
plt.title("Virtual Try-On Result")
plt.axis("off")
plt.show()