import os
from PIL import Image
import numpy as np
import torch
from modelscope import QwenImageEditPipeline
import torchvision
from torchvision import transforms
import streamlit as st

uploaded_file = st.file_uploader("Choose an image...", type=["png", "jpg", "jpeg"])
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image")

# 2. Load QwenImageEditPipeline
pipeline = QwenImageEditPipeline.from_pretrained("Qwen/Qwen-Image-Edit")
print("Pipeline loaded")
pipeline.to(torch.bfloat16)
pipeline.to("cuda")
pipeline.set_progress_bar_config(disable=None)

# 3. Region selection
print("Select region to try-on: [1] Upper (shirt/jacket/top), [2] Lower (pants/skirt)")
region_choice = input("Enter 1 for Upper, 2 for Lower: ").strip()

# 4. Generate mask for upper/lower region using DeepLabV3 person segmentation
deeplab = torchvision.models.segmentation.deeplabv3_resnet50(pretrained=True).eval()
preprocess = transforms.Compose([
    transforms.Resize((480, 480)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
input_tensor = preprocess(image).unsqueeze(0)
with torch.no_grad():
    output = deeplab(input_tensor)['out'][0]
mask = output.argmax(0).cpu().numpy()
person_mask = (mask == 15).astype(np.uint8) * 255
person_mask_img = Image.fromarray(person_mask).resize(image.size)

# Crop mask to upper/lower region
mask_np = np.array(person_mask_img)
h = mask_np.shape[0]
if region_choice == "1":
    mask_np[h//2:, :] = 0  # upper half
else:
    mask_np[:h//2, :] = 0  # lower half
final_mask = Image.fromarray(mask_np)
final_mask.save("region_mask.png")
print("Region mask saved as region_mask.png")

# 5. Get prompt from user
prompt = input("Describe the desired clothing item (e.g., 'A Hawaiian shirt'): ")

# 6. Run QwenImageEditPipeline for virtual try-on
inputs = {
    "image": image,
    "prompt": prompt,
    "mask_image": final_mask,
    "generator": torch.manual_seed(0),
    "true_cfg_scale": 4.0,
    "negative_prompt": " ",
    "num_inference_steps": 50,
}

with torch.inference_mode():
    output = pipeline(**inputs)
    output_image = output.images[0]
    output_image.save("output_image_edit.png")
    print("Image saved at", os.path.abspath("output_image_edit.png"))

# 7. Optionally, show images
try:
    import matplotlib.pyplot as plt
    plt.figure(figsize=(15,5))
    plt.subplot(1,3,1)
    plt.imshow(image)
    plt.title("Original")
    plt.axis("off")
    plt.subplot(1,3,2)
    plt.imshow(final_mask, cmap='gray')
    plt.title("Region Mask")
    plt.axis("off")
    plt.subplot(1,3,3)
    plt.imshow(output_image)
    plt.title("Virtual Try-On Result")
    plt.axis("off")
    plt.show()
except Exception:
    pass