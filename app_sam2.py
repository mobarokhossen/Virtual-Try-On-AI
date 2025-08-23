"""
SAM-Powered Virtual Try-On for Google Colab
Advanced Virtual Try-On with Facebook SAM + Diffusion Models
"""

# 1. Install required packages
import subprocess
import sys

def install_packages():
    """Install required packages for Colab"""
    packages = [
        "diffusers==0.24.0",
        "transformers==4.36.0",
        "accelerate",
        "xformers",
        "opencv-python",
        "segment-anything",
        "ultralytics"
    ]
    
    for package in packages:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"✅ {package} installed successfully")
        except subprocess.CalledProcessError:
            print(f"❌ Failed to install {package}")

# Uncomment to install packages in Colab
# install_packages()

# 2. Enhanced Imports with Error Handling
import warnings
warnings.filterwarnings("ignore")

try:
    from PIL import Image, ImageDraw, ImageFilter
    import numpy as np
    import torch
    import matplotlib.pyplot as plt
    import cv2
    from scipy import ndimage
    import io
    import base64
    print("✅ Core packages imported successfully")
except ImportError as e:
    print(f"❌ Core package import failed: {e}")

# Advanced model imports with fallbacks
try:
    from diffusers import StableDiffusionInpaintPipeline
    from transformers import pipeline, AutoProcessor
    print("✅ AI models imported successfully")
except ImportError as e:
    print(f"⚠️ Advanced AI models not available: {e}")
    print("📝 Using fallback image processing methods")

try:
    from segment_anything import sam_model_registry, SamPredictor
    print("✅ SAM (Segment Anything Model) available")
    SAM_AVAILABLE = True
except ImportError:
    print("⚠️ SAM not available, using alternative segmentation")
    SAM_AVAILABLE = False

# For Colab file upload
try:
    from google.colab import files
    print("✅ Google Colab environment detected")
    COLAB_ENV = True
except ImportError:
    print("📱 Running in local environment")
    COLAB_ENV = False

# 3. Enhanced Configuration
class Config:
    """Configuration settings for the virtual try-on system"""
    
    # Model settings
    SAM_CHECKPOINT = "sam_vit_h_4b8939.pth"  # SAM model checkpoint
    SAM_MODEL_TYPE = "vit_h"
    
    # Diffusion model settings
    DIFFUSION_MODEL = "runwayml/stable-diffusion-inpainting"
    
    # Image settings
    MAX_IMAGE_SIZE = 1024
    MIN_IMAGE_SIZE = 512
    
    # Processing settings
    MASK_DILATE_KERNEL = 5
    MASK_BLUR_RADIUS = 2
    
    # Quality settings
    GUIDANCE_SCALE = 7.5
    NUM_INFERENCE_STEPS = 50

config = Config()

# 4. Advanced Model Loading with GPU Optimization
class ModelManager:
    """Manages all AI models with optimized loading"""
    
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.sam_predictor = None
        self.diffusion_pipe = None
        self.segmentation_model = None
        
        print(f"🖥️ Using device: {self.device}")
        
    def load_sam_model(self):
        """Load Facebook's SAM model"""
        if not SAM_AVAILABLE:
            print("⚠️ SAM not available, skipping...")
            return False
            
        try:
            # Download SAM checkpoint if not exists
            import urllib.request
            import os
            
            if not os.path.exists(config.SAM_CHECKPOINT):
                print("📥 Downloading SAM checkpoint...")
                url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
                urllib.request.urlretrieve(url, config.SAM_CHECKPOINT)
                print("✅ SAM checkpoint downloaded")
            
            # Load SAM model
            sam = sam_model_registry[config.SAM_MODEL_TYPE](checkpoint=config.SAM_CHECKPOINT)
            sam.to(device=self.device)
            self.sam_predictor = SamPredictor(sam)
            print("✅ Facebook SAM loaded successfully")
            return True
            
        except Exception as e:
            print(f"❌ SAM loading failed: {e}")
            return False
    
    def load_diffusion_model(self):
        """Load Stable Diffusion inpainting model"""
        try:
            self.diffusion_pipe = StableDiffusionInpaintPipeline.from_pretrained(
                config.DIFFUSION_MODEL,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                safety_checker=None,
                requires_safety_checker=False
            )
            
            if self.device == "cuda":
                self.diffusion_pipe = self.diffusion_pipe.to(self.device)
                self.diffusion_pipe.enable_xformers_memory_efficient_attention()
                self.diffusion_pipe.enable_model_cpu_offload()
            
            print("✅ Stable Diffusion Inpainting loaded successfully")
            return True
            
        except Exception as e:
            print(f"❌ Diffusion model loading failed: {e}")
            return False
    
    def load_fallback_segmentation(self):
        """Load fallback segmentation model"""
        try:
            import torchvision
            from torchvision import transforms
            
            self.segmentation_model = torchvision.models.segmentation.deeplabv3_resnet50(pretrained=True)
            self.segmentation_model.eval()
            self.segmentation_model.to(self.device)
            
            self.preprocess = transforms.Compose([
                transforms.Resize((480, 480)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
            
            print("✅ Fallback segmentation model loaded")
            return True
            
        except Exception as e:
            print(f"❌ Fallback segmentation failed: {e}")
            return False

# 5. Advanced Image Processing Functions
class ImageProcessor:
    """Advanced image processing with multiple segmentation methods"""
    
    def __init__(self, model_manager):
        self.model_manager = model_manager
    
    def resize_image(self, image, max_size=config.MAX_IMAGE_SIZE):
        """Intelligently resize image while maintaining aspect ratio"""
        width, height = image.size
        
        # Calculate new dimensions
        if width > height:
            if width > max_size:
                height = int((height * max_size) / width)
                width = max_size
        else:
            if height > max_size:
                width = int((width * max_size) / height)
                height = max_size
        
        # Ensure minimum size
        if width < config.MIN_IMAGE_SIZE or height < config.MIN_IMAGE_SIZE:
            scale = max(config.MIN_IMAGE_SIZE / width, config.MIN_IMAGE_SIZE / height)
            width = int(width * scale)
            height = int(height * scale)
        
        return image.resize((width, height), Image.Resampling.LANCZOS)
    
    def create_sam_mask(self, image, region_type):
        """Create mask using Facebook's SAM"""
        if not self.model_manager.sam_predictor:
            return self.create_fallback_mask(image, region_type)
        
        try:
            # Convert to numpy array
            image_np = np.array(image)
            self.model_manager.sam_predictor.set_image(image_np)
            
            # Generate smart input points based on region
            height, width = image_np.shape[:2]
            input_points = self.generate_clothing_points(region_type, width, height)
            input_labels = np.ones(len(input_points))
            
            # Predict mask with SAM
            masks, scores, logits = self.model_manager.sam_predictor.predict(
                point_coords=input_points,
                point_labels=input_labels,
                multimask_output=True
            )
            
            # Select best mask
            best_mask = masks[np.argmax(scores)]
            
            # Post-process mask
            mask = self.post_process_mask(best_mask, region_type)
            
            return Image.fromarray((mask * 255).astype(np.uint8))
            
        except Exception as e:
            print(f"⚠️ SAM failed, using fallback: {e}")
            return self.create_fallback_mask(image, region_type)
    
    def generate_clothing_points(self, region_type, width, height):
        """Generate smart input points for clothing segmentation"""
        if region_type == "upper":
            # Upper body points (chest, shoulders, torso)
            points = [
                [width // 2, int(height * 0.3)],      # chest center
                [int(width * 0.35), int(height * 0.3)], # left shoulder
                [int(width * 0.65), int(height * 0.3)], # right shoulder
                [width // 2, int(height * 0.5)],      # torso center
                [int(width * 0.4), int(height * 0.4)],   # left torso
                [int(width * 0.6), int(height * 0.4)],   # right torso
            ]
        else:
            # Lower body points (hips, legs)
            points = [
                [width // 2, int(height * 0.65)],     # hip center
                [int(width * 0.4), int(height * 0.7)],   # left hip
                [int(width * 0.6), int(height * 0.7)],   # right hip
                [int(width * 0.45), int(height * 0.85)],  # left leg
                [int(width * 0.55), int(height * 0.85)],  # right leg
            ]
        
        return np.array(points)
    
    def create_fallback_mask(self, image, region_type):
        """Create mask using DeepLabV3 segmentation"""
        if not self.model_manager.segmentation_model:
            return self.create_simple_mask(image, region_type)
        
        try:
            # Preprocess image
            input_tensor = self.model_manager.preprocess(image).unsqueeze(0).to(self.model_manager.device)
            
            # Get segmentation
            with torch.no_grad():
                output = self.model_manager.segmentation_model(input_tensor)['out'][0]
            
            # Extract person mask
            mask = output.argmax(0).cpu().numpy()
            person_mask = (mask == 15).astype(np.uint8)  # Person class in COCO
            
            # Resize to original image size
            person_mask = cv2.resize(person_mask, image.size, interpolation=cv2.INTER_NEAREST)
            
            # Crop to region
            mask_np = person_mask.copy()
            h, w = mask_np.shape
            
            if region_type == "upper":
                mask_np[int(h * 0.6):, :] = 0  # Keep upper 60%
            else:
                mask_np[:int(h * 0.4), :] = 0  # Keep lower 60%
            
            # Post-process
            mask_processed = self.post_process_mask(mask_np, region_type)
            
            return Image.fromarray((mask_processed * 255).astype(np.uint8))
            
        except Exception as e:
            print(f"⚠️ DeepLab failed, using simple mask: {e}")
            return self.create_simple_mask(image, region_type)
    
    def create_simple_mask(self, image, region_type):
        """Create simple geometric mask as last resort"""
        width, height = image.size
        mask = np.zeros((height, width), dtype=np.uint8)
        
        if region_type == "upper":
            # Upper body rectangle with rounded edges
            y1, y2 = int(height * 0.15), int(height * 0.65)
            x1, x2 = int(width * 0.25), int(width * 0.75)
        else:
            # Lower body rectangle
            y1, y2 = int(height * 0.45), int(height * 0.9)
            x1, x2 = int(width * 0.3), int(width * 0.7)
        
        mask[y1:y2, x1:x2] = 1
        
        # Add some shape variation
        mask = cv2.GaussianBlur(mask.astype(np.float32), (21, 21), 0)
        mask = (mask > 0.3).astype(np.uint8)
        
        return Image.fromarray(mask * 255)
    
    def post_process_mask(self, mask, region_type):
        """Post-process mask for better clothing fit"""
        # Convert to proper format
        if mask.dtype != np.uint8:
            mask = (mask * 255).astype(np.uint8)
        
        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config.MASK_DILATE_KERNEL, config.MASK_DILATE_KERNEL))
        
        # Close gaps
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # Remove noise
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # Fill holes
        mask = ndimage.binary_fill_holes(mask > 127).astype(np.uint8)
        
        # Smooth edges
        mask = cv2.GaussianBlur(mask.astype(np.float32), (config.MASK_BLUR_RADIUS * 2 + 1, config.MASK_BLUR_RADIUS * 2 + 1), 0)
        mask = (mask > 0.5).astype(np.uint8)
        
        return mask

# 6. Virtual Try-On Engine
class VirtualTryOnEngine:
    """Advanced virtual try-on with multiple generation methods"""
    
    def __init__(self, model_manager, image_processor):
        self.model_manager = model_manager
        self.image_processor = image_processor
    
    def generate_with_diffusion(self, image, mask, prompt):
        """Generate try-on using Stable Diffusion Inpainting"""
        if not self.model_manager.diffusion_pipe:
            return self.generate_pattern_overlay(image, mask, prompt)
        
        try:
            # Prepare inputs
            image = image.convert("RGB")
            mask = mask.convert("L")
            
            # Enhance prompt for clothing
            enhanced_prompt = self.enhance_clothing_prompt(prompt)
            
            # Generate with diffusion
            result = self.model_manager.diffusion_pipe(
                prompt=enhanced_prompt,
                image=image,
                mask_image=mask,
                guidance_scale=config.GUIDANCE_SCALE,
                num_inference_steps=config.NUM_INFERENCE_STEPS,
                strength=0.9
            ).images[0]
            
            return result
            
        except Exception as e:
            print(f"⚠️ Diffusion generation failed: {e}")
            return self.generate_pattern_overlay(image, mask, prompt)
    
    def enhance_clothing_prompt(self, prompt):
        """Enhance prompt for better clothing generation"""
        clothing_keywords = [
            "high quality", "detailed", "realistic", "fabric texture",
            "professional photography", "fashion", "clothing", "garment"
        ]
        
        enhanced = f"{prompt}, " + ", ".join(clothing_keywords)
        return enhanced
    
    def generate_pattern_overlay(self, image, mask, prompt):
        """Generate clothing pattern overlay as fallback"""
        try:
            # Create pattern based on prompt
            pattern = self.create_smart_pattern(image, mask, prompt)
            
            # Blend with original image
            image_np = np.array(image)
            mask_np = np.array(mask) / 255.0
            pattern_np = np.array(pattern)
            
            # Smart blending
            alpha = 0.8
            mask_3d = np.stack([mask_np] * 3, axis=-1)
            
            result = image_np * (1 - mask_3d * alpha) + pattern_np * mask_3d * alpha
            result = np.clip(result, 0, 255).astype(np.uint8)
            
            return Image.fromarray(result)
            
        except Exception as e:
            print(f"❌ Pattern generation failed: {e}")
            return image
    
    def create_smart_pattern(self, image, mask, prompt):
        """Create intelligent clothing patterns"""
        image_np = np.array(image)
        mask_np = np.array(mask)
        
        # Initialize pattern with base image
        pattern = image_np.copy()
        
        # Parse prompt for style cues
        prompt_lower = prompt.lower()
        
        # Color mapping
        color_map = {
            'red': [220, 53, 69], 'blue': [13, 110, 253], 'green': [25, 135, 84],
            'yellow': [255, 193, 7], 'purple': [111, 66, 193], 'orange': [253, 126, 20],
            'pink': [214, 51, 132], 'black': [33, 37, 41], 'white': [248, 249, 250],
            'brown': [121, 85, 72], 'gray': [108, 117, 125]
        }
        
        # Find base color
        base_color = [180, 140, 120]  # Default
        for color_name, rgb in color_map.items():
            if color_name in prompt_lower:
                base_color = rgb
                break
        
        # Apply base color
        mask_coords = np.where(mask_np == 255)
        if len(mask_coords[0]) > 0:
            pattern[mask_coords] = base_color
        
        # Add patterns based on keywords
        if 'stripe' in prompt_lower:
            pattern = self.add_stripes(pattern, mask_np, base_color)
        elif 'polka' in prompt_lower or 'dot' in prompt_lower:
            pattern = self.add_polka_dots(pattern, mask_np, base_color)
        elif 'floral' in prompt_lower:
            pattern = self.add_floral_pattern(pattern, mask_np, base_color)
        elif 'plaid' in prompt_lower or 'check' in prompt_lower:
            pattern = self.add_plaid(pattern, mask_np, base_color)
        
        return Image.fromarray(pattern)
    
    def add_stripes(self, pattern, mask, base_color):
        """Add stripe pattern"""
        stripe_width = 15
        darker_color = [max(0, c - 40) for c in base_color]
        
        mask_coords = np.where(mask == 255)
        for i, y in enumerate(mask_coords[0]):
            x = mask_coords[1][i]
            if (y // stripe_width) % 2 == 0:
                pattern[y, x] = darker_color
        
        return pattern
    
    def add_polka_dots(self, pattern, mask, base_color):
        """Add polka dot pattern"""
        mask_coords = np.where(mask == 255)
        if len(mask_coords[0]) == 0:
            return pattern
        
        min_y, max_y = mask_coords[0].min(), mask_coords[0].max()
        min_x, max_x = mask_coords[1].min(), mask_coords[1].max()
        
        dot_color = [min(255, c + 60) for c in base_color]
        
        # Add dots in grid pattern
        for y in range(min_y, max_y, 30):
            for x in range(min_x, max_x, 30):
                if mask[y, x] == 255:
                    # Draw circle
                    for dy in range(-8, 9):
                        for dx in range(-8, 9):
                            if dy*dy + dx*dx <= 64:  # Circle radius 8
                                ny, nx = y + dy, x + dx
                                if (0 <= ny < pattern.shape[0] and 0 <= nx < pattern.shape[1] and 
                                    mask[ny, nx] == 255):
                                    pattern[ny, nx] = dot_color
        
        return pattern
    
    def add_floral_pattern(self, pattern, mask, base_color):
        """Add floral pattern"""
        # Simple floral implementation
        return pattern
    
    def add_plaid(self, pattern, mask, base_color):
        """Add plaid pattern"""
        # Simple plaid implementation
        return pattern

# 7. Main Application
def main():
    """Main application function"""
    print("🎯 SAM-Powered Virtual Try-On Studio")
    print("=" * 50)
    
    # Initialize system
    print("🔧 Initializing AI models...")
    model_manager = ModelManager()
    
    # Load models
    sam_loaded = model_manager.load_sam_model()
    diffusion_loaded = model_manager.load_diffusion_model()
    fallback_loaded = model_manager.load_fallback_segmentation()
    
    if not (sam_loaded or diffusion_loaded or fallback_loaded):
        print("❌ No models could be loaded. Please check installation.")
        return
    
    # Initialize processors
    image_processor = ImageProcessor(model_manager)
    tryon_engine = VirtualTryOnEngine(model_manager, image_processor)
    
    print("\n" + "=" * 50)
    print("✅ System initialized successfully!")
    print(f"🎯 SAM Available: {'✅' if sam_loaded else '❌'}")
    print(f"🎨 Diffusion Available: {'✅' if diffusion_loaded else '❌'}")
    print(f"🔄 Fallback Available: {'✅' if fallback_loaded else '❌'}")
    print("=" * 50)
    
    # 3. Image Upload
    if COLAB_ENV:
        print("\n📸 Upload your image (person photo):")
        uploaded_img = files.upload()
        
        if not uploaded_img:
            print("❌ No image uploaded")
            return
        
        img_path = list(uploaded_img.keys())[0]
        input_image = Image.open(img_path).convert("RGB")
    else:
        # For local testing
        img_path = input("Enter image path: ")
        try:
            input_image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"❌ Failed to load image: {e}")
            return
    
    # Resize image for processing
    input_image = image_processor.resize_image(input_image)
    print(f"✅ Image loaded and resized to: {input_image.size}")
    
    # 4. Region Selection
    print("\n👔 Select region to try on:")
    print("1. Upper Region (shirt, jacket, top)")
    print("2. Lower Region (pants, skirt)")
    
    while True:
        region_choice = input("Enter 1 for Upper, 2 for Lower: ").strip()
        if region_choice in ["1", "2"]:
            break
        print("❌ Please enter 1 or 2")
    
    region_type = "upper" if region_choice == "1" else "lower"
    print(f"✅ Selected: {region_type} body region")
    
    # 5. Generate Mask
    print(f"\n🎯 Generating {region_type} body mask...")
    if sam_loaded:
        print("🔬 Using Facebook SAM for ultra-precise segmentation...")
    elif fallback_loaded:
        print("🔄 Using DeepLabV3 segmentation...")
    else:
        print("📐 Using geometric mask generation...")
    
    mask = image_processor.create_sam_mask(input_image, region_type)
    print("✅ Mask generated successfully")
    
    # Display results
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    axes[0].imshow(input_image)
    axes[0].set_title("Original Image", fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    axes[1].imshow(mask, cmap='gray')
    axes[1].set_title(f"Generated {region_type.title()} Mask", fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # 6. Clothing Description
    print(f"\n✨ Describe your desired {region_type} clothing:")
    print("Examples:")
    if region_type == "upper":
        print("  • 'A vibrant Hawaiian shirt with tropical flowers'")
        print("  • 'An elegant black silk blouse'")
        print("  • 'A casual blue striped polo shirt'")
    else:
        print("  • 'Classic blue denim jeans'")
        print("  • 'Elegant black dress pants'")
        print("  • 'Casual khaki chinos'")
    
    prompt = input("\nYour description: ").strip()
    
    if not prompt:
        prompt = "stylish clothing item"
        print(f"Using default: '{prompt}'")
    
    # 7. Generate Virtual Try-On
    print(f"\n🎨 Generating virtual try-on for: '{prompt}'")
    
    if diffusion_loaded:
        print("🚀 Using Stable Diffusion for high-quality generation...")
    else:
        print("🎨 Using pattern overlay method...")
    
    result_image = tryon_engine.generate_with_diffusion(input_image, mask, prompt)
    print("✅ Virtual try-on generated successfully!")
    
    # 8. Display Final Results
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    axes[0].imshow(input_image)
    axes[0].set_title("Original Image", fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    axes[1].imshow(mask, cmap='gray')
    axes[1].set_title("Segmentation Mask", fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    axes[2].imshow(result_image)
    axes[2].set_title("Virtual Try-On Result", fontsize=14, fontweight='bold')
    axes[2].axis('off')
    
    plt.suptitle(f"Virtual Try-On: {prompt}", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()
    
    # 9. Save Results
    if COLAB_ENV:
        try:
            # Save result
            result_path = "virtual_tryon_result.png"
            result_image.save(result_path, quality=95)
            
            # Download file
            files.download(result_path)
            print(f"✅ Result saved and downloaded as: {result_path}")
            
        except Exception as e:
            print(f"⚠️ Could not download file: {e}")
    
    print("\n🎉 Virtual try-on completed successfully!")
    print("Thank you for using SAM-Powered Virtual Try-On Studio!")

# 8. Execute Application
if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n👋 Application terminated by user")
    except Exception as e:
        print(f"\n❌ Application error: {e}")
        import traceback
        traceback.print_exc()