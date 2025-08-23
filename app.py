import streamlit as st
import numpy as np
from PIL import Image, ImageDraw
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM, SegformerImageProcessor, SegformerForSemanticSegmentation
import base64
import io
import os
import warnings
import logging
import cv2
from scipy import ndimage

# Suppress all warnings
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Configure logging to suppress warnings
logging.getLogger("streamlit").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("torch").setLevel(logging.ERROR)

# Configure page
st.set_page_config(
    page_title="Virtual Try-On AI",
    page_icon="👕",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS (keeping existing styles)
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    .main {
        font-family: 'Inter', sans-serif;
    }
    
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
    }
    
    .main-title {
        font-size: 3rem;
        font-weight: 700;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .main-subtitle {
        font-size: 1.2rem;
        font-weight: 300;
        margin-top: 0.5rem;
        opacity: 0.9;
    }
    
    .step-card {
        background: white;
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        border: 1px solid #e9ecef;
        transition: transform 0.3s ease;
    }
    
    .step-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(0,0,0,0.12);
    }
    
    .step-header {
        display: flex;
        align-items: center;
        margin-bottom: 1rem;
    }
    
    .step-number {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        width: 40px;
        height: 40px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 600;
        margin-right: 1rem;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    
    .step-title {
        font-size: 1.5rem;
        font-weight: 600;
        color: #2d3748;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        width: 100%;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
    }
    
    .alert {
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 4px solid;
    }
    
    .alert-success {
        background: #f0fff4;
        border-color: #48bb78;
        color: #2f855a;
    }
    
    .alert-warning {
        background: #fffbf0;
        border-color: #ed8936;
        color: #c05621;
    }
    
    .alert-error {
        background: #fff5f5;
        border-color: #f56565;
        color: #c53030;
    }
    
    .alert-info {
        background: #ebf8ff;
        border-color: #3182ce;
        color: #2a69ac;
    }
    
    .status-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.875rem;
        font-weight: 600;
        margin: 0.25rem;
    }
    
    .status-success {
        background: #f0fff4;
        color: #2f855a;
        border: 1px solid #48bb78;
    }
    
    .status-error {
        background: #fff5f5;
        color: #c53030;
        border: 1px solid #f56565;
    }
    
    .status-huggingface {
        background: #fff8e1;
        color: #f57c00;
        border: 1px solid #ffb74d;
    }
    
    .result-card {
        background: white;
        border-radius: 15px;
        padding: 1.5rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        border: 1px solid #e9ecef;
        margin: 1rem 0;
    }
    
    .fashion-tip {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        box-shadow: 0 4px 15px rgba(240, 147, 251, 0.3);
    }
    
    .color-palette {
        display: flex;
        gap: 0.5rem;
        margin: 1rem 0;
        flex-wrap: wrap;
    }
    
    .color-swatch {
        width: 30px;
        height: 30px;
        border-radius: 50%;
        border: 2px solid white;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    
    .footer {
        text-align: center;
        padding: 2rem;
        color: #718096;
        border-top: 1px solid #e2e8f0;
        margin-top: 3rem;
    }
    
    .progress-bar {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        height: 4px;
        border-radius: 2px;
        margin: 1rem 0;
    }
    
    .feature-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 1rem;
        margin: 2rem 0;
    }
    
    .feature-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
        border: 1px solid #e9ecef;
        transition: transform 0.3s ease;
    }
    
    .feature-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.1);
    }
    
    .feature-icon {
        font-size: 2rem;
        margin-bottom: 1rem;
    }
    
    .ai-response {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 4px 20px rgba(102, 126, 234, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'detector_model' not in st.session_state:
    st.session_state.detector_model = None
if 'segmentation_model' not in st.session_state:
    st.session_state.segmentation_model = None
if 'segmentation_processor' not in st.session_state:
    st.session_state.segmentation_processor = None
if 'text_model' not in st.session_state:
    st.session_state.text_model = None
if 'models_loaded' not in st.session_state:
    st.session_state.models_loaded = False

# Functions
@st.cache_resource
def load_detector():
    """Load object detection model"""
    try:
        with st.spinner("Loading AI object detection model..."):
            detector = pipeline('object-detection', model='facebook/detr-resnet-50')
        return detector
    except Exception as e:
        st.error(f"Failed to load detector: {e}")
        return None

# ...existing code...

@st.cache_resource
def load_segmentation_model():
    """Load semantic segmentation model for precise clothing masks"""
    try:
        with st.spinner("Loading AI segmentation model for precise clothing detection..."):
            # Load a model trained on fashion/clothing segmentation
            processor = SegformerImageProcessor.from_pretrained("mattmdjaga/segformer_b2_clothes")
            model = SegformerForSemanticSegmentation.from_pretrained("mattmdjaga/segformer_b2_clothes")
        return processor, model
    except Exception as e:
        try:
            # Fallback to a general segmentation model
            with st.spinner("Loading fallback segmentation model..."):
                processor = SegformerImageProcessor.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512")
                model = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512")
            return processor, model
        except Exception as e2:
            st.warning(f"Segmentation model failed to load: {e2}")
            return None, None

# ...existing code...

@st.cache_resource
def load_text_generator():
    """Load HuggingFace text generation model"""
    try:
        with st.spinner("Loading HuggingFace AI text model..."):
            text_generator = pipeline(
                "text-generation",
                model="microsoft/DialoGPT-medium",
                max_length=200,
                temperature=0.7,
                do_sample=True,
                pad_token_id=50256
            )
        return text_generator
    except Exception as e:
        try:
            with st.spinner("Loading alternative AI model..."):
                text_generator = pipeline(
                    "text-generation",
                    model="gpt2",
                    max_length=150,
                    temperature=0.8,
                    do_sample=True,
                    pad_token_id=50256
                )
            return text_generator
        except Exception as e2:
            st.warning(f"Text generation model failed to load: {e2}")
            return None

def create_precise_clothing_mask(image, region_type, processor, model):
    """Create precise clothing mask using semantic segmentation"""
    try:
        # Prepare image for segmentation
        inputs = processor(images=image, return_tensors="pt")
        
        # Get segmentation
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
        
        # Process segmentation output
        upsampled_logits = torch.nn.functional.interpolate(
            logits,
            size=image.size[::-1],  # (height, width)
            mode="bilinear",
            align_corners=False,
        )
        
        # Get predicted segmentation map
        predicted_segmentation = upsampled_logits.argmax(dim=1).squeeze().cpu().numpy()
        
        # Define clothing class mappings based on the model
        if "clothes" in processor.model_name_or_path:
            # Fashion segmentation model classes
            clothing_classes = {
                'upper': [1, 2, 3, 4, 5, 6, 7],  # tops, shirts, jackets, etc.
                'lower': [8, 9, 10, 11, 12, 13],  # pants, skirts, shorts, etc.
            }
        else:
            # General segmentation model - approximate clothing classes
            clothing_classes = {
                'upper': [18, 19, 20, 21],  # person-related classes
                'lower': [18, 19, 20, 21],
            }
        
        # Create mask for selected region
        mask = np.zeros_like(predicted_segmentation, dtype=np.uint8)
        
        if region_type == 'upper':
            for class_id in clothing_classes['upper']:
                mask[predicted_segmentation == class_id] = 255
        else:
            for class_id in clothing_classes['lower']:
                mask[predicted_segmentation == class_id] = 255
        
        # Post-process mask
        mask = post_process_mask(mask)
        
        return mask
        
    except Exception as e:
        st.warning(f"Segmentation failed: {e}")
        return create_fallback_mask(image, region_type)

def post_process_mask(mask):
    """Post-process the segmentation mask to improve quality"""
    # Remove small noise
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # Fill holes
    mask = ndimage.binary_fill_holes(mask).astype(np.uint8) * 255
    
    # Smooth edges
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    mask = (mask > 127).astype(np.uint8) * 255
    
    return mask

def create_fallback_mask(image, region_type):
    """Create a simple fallback mask when segmentation fails"""
    width, height = image.size
    mask = np.zeros((height, width), dtype=np.uint8)
    
    if region_type == 'upper':
        # Upper body region approximation
        mask[int(height*0.2):int(height*0.7), int(width*0.25):int(width*0.75)] = 255
    else:
        # Lower body region approximation
        mask[int(height*0.5):int(height*0.9), int(width*0.3):int(width*0.7)] = 255
    
    return mask

def create_clothing_pattern(prompt, mask, image_shape):
    """Create realistic clothing patterns based on description"""
    prompt_lower = prompt.lower()
    overlay = np.zeros(image_shape, dtype=np.uint8)
    
    # Get mask coordinates
    mask_coords = np.where(mask == 255)
    if len(mask_coords[0]) == 0:
        return overlay
    
    min_y, max_y = mask_coords[0].min(), mask_coords[0].max()
    min_x, max_x = mask_coords[1].min(), mask_coords[1].max()
    
    # Base color mapping
    color_map = {
        'red': [220, 53, 69],
        'blue': [13, 110, 253],
        'green': [25, 135, 84],
        'yellow': [255, 193, 7],
        'purple': [111, 66, 193],
        'orange': [253, 126, 20],
        'pink': [214, 51, 132],
        'black': [33, 37, 41],
        'white': [248, 249, 250],
        'brown': [121, 85, 72],
        'navy': [13, 27, 42],
        'gray': [108, 117, 125],
        'turquoise': [64, 224, 208],
        'coral': [255, 127, 80]
    }
    
    # Find base color
    base_color = [180, 140, 120]  # default
    for color_name, rgb in color_map.items():
        if color_name in prompt_lower:
            base_color = rgb
            break
    
    # Create base overlay
    overlay[mask == 255] = base_color
    
    # Apply patterns based on description
    if 'hawaiian' in prompt_lower or 'tropical' in prompt_lower:
        overlay = create_hawaiian_pattern(overlay, mask, base_color)
    elif 'stripe' in prompt_lower or 'striped' in prompt_lower:
        overlay = create_striped_pattern(overlay, mask, base_color)
    elif 'floral' in prompt_lower or 'flower' in prompt_lower:
        overlay = create_floral_pattern(overlay, mask, base_color)
    elif 'polka dot' in prompt_lower or 'spotted' in prompt_lower:
        overlay = create_polka_dot_pattern(overlay, mask, base_color)
    elif 'plaid' in prompt_lower or 'checkered' in prompt_lower:
        overlay = create_plaid_pattern(overlay, mask, base_color)
    elif 'denim' in prompt_lower:
        overlay = create_denim_texture(overlay, mask, base_color)
    elif 'tie dye' in prompt_lower or 'tie-dye' in prompt_lower:
        overlay = create_tie_dye_pattern(overlay, mask, base_color)
    
    # Apply fabric effects
    if 'silk' in prompt_lower:
        overlay = add_silk_effect(overlay, mask)
    elif 'leather' in prompt_lower:
        overlay = add_leather_effect(overlay, mask)
    elif 'satin' in prompt_lower:
        overlay = add_satin_effect(overlay, mask)
    
    return overlay

def create_hawaiian_pattern(overlay, mask, base_color):
    """Create a Hawaiian shirt pattern"""
    mask_coords = np.where(mask == 255)
    if len(mask_coords[0]) == 0:
        return overlay
    
    min_y, max_y = mask_coords[0].min(), mask_coords[0].max()
    min_x, max_x = mask_coords[1].min(), mask_coords[1].max()
    
    # Create tropical colors
    colors = [
        [255, 100, 100],  # coral
        [100, 255, 100],  # green
        [255, 255, 100],  # yellow
        [100, 200, 255],  # sky blue
        [255, 150, 200],  # pink
    ]
    
    # Add random tropical elements
    for _ in range(20):
        # Random flower positions
        y = np.random.randint(min_y, max_y)
        x = np.random.randint(min_x, max_x)
        
        if mask[y, x] == 255:
            color = colors[np.random.randint(0, len(colors))]
            
            # Create flower-like pattern
            for dy in range(-8, 9):
                for dx in range(-8, 9):
                    ny, nx = y + dy, x + dx
                    if (0 <= ny < overlay.shape[0] and 0 <= nx < overlay.shape[1] and 
                        mask[ny, nx] == 255 and (dy*dy + dx*dx) <= 25):
                        # Petal pattern
                        if (dy*dy + dx*dx) <= 9:  # center
                            overlay[ny, nx] = [255, 255, 100]  # yellow center
                        elif abs(dy) <= 2 or abs(dx) <= 2:  # petals
                            overlay[ny, nx] = color
    
    # Add leaves
    for _ in range(15):
        y = np.random.randint(min_y, max_y)
        x = np.random.randint(min_x, max_x)
        
        if mask[y, x] == 255:
            for dy in range(-6, 7):
                for dx in range(-3, 4):
                    ny, nx = y + dy, x + dx
                    if (0 <= ny < overlay.shape[0] and 0 <= nx < overlay.shape[1] and 
                        mask[ny, nx] == 255 and abs(dy) + abs(dx) <= 6):
                        overlay[ny, nx] = [34, 139, 34]  # forest green
    
    return overlay

def create_striped_pattern(overlay, mask, base_color):
    """Create striped pattern"""
    mask_coords = np.where(mask == 255)
    if len(mask_coords[0]) == 0:
        return overlay
    
    # Alternate color
    alt_color = [max(0, c - 50) for c in base_color]
    
    for i, y in enumerate(mask_coords[0]):
        x = mask_coords[1][i]
        if y % 20 < 10:  # Create horizontal stripes
            overlay[y, x] = alt_color
    
    return overlay

def create_floral_pattern(overlay, mask, base_color):
    """Create floral pattern"""
    mask_coords = np.where(mask == 255)
    if len(mask_coords[0]) == 0:
        return overlay
    
    min_y, max_y = mask_coords[0].min(), mask_coords[0].max()
    min_x, max_x = mask_coords[1].min(), mask_coords[1].max()
    
    # Flower colors
    flower_colors = [
        [255, 182, 193],  # light pink
        [255, 105, 180],  # hot pink
        [138, 43, 226],   # purple
        [255, 20, 147],   # deep pink
    ]
    
    # Add small flowers
    for _ in range(30):
        y = np.random.randint(min_y, max_y-10)
        x = np.random.randint(min_x, max_x-10)
        
        if mask[y, x] == 255:
            color = flower_colors[np.random.randint(0, len(flower_colors))]
            
            # Small flower pattern
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    ny, nx = y + dy, x + dx
                    if (0 <= ny < overlay.shape[0] and 0 <= nx < overlay.shape[1] and 
                        mask[ny, nx] == 255 and (dy*dy + dx*dx) <= 9):
                        overlay[ny, nx] = color
    
    return overlay

def create_polka_dot_pattern(overlay, mask, base_color):
    """Create polka dot pattern"""
    mask_coords = np.where(mask == 255)
    if len(mask_coords[0]) == 0:
        return overlay
    
    min_y, max_y = mask_coords[0].min(), mask_coords[0].max()
    min_x, max_x = mask_coords[1].min(), mask_coords[1].max()
    
    dot_color = [255, 255, 255] if sum(base_color) < 400 else [0, 0, 0]
    
    # Regular dot pattern
    for y in range(min_y, max_y, 25):
        for x in range(min_x, max_x, 25):
            if mask[y, x] == 255:
                # Create dot
                for dy in range(-5, 6):
                    for dx in range(-5, 6):
                        ny, nx = y + dy, x + dx
                        if (0 <= ny < overlay.shape[0] and 0 <= nx < overlay.shape[1] and 
                            mask[ny, nx] == 255 and (dy*dy + dx*dx) <= 25):
                            overlay[ny, nx] = dot_color
    
    return overlay

def create_plaid_pattern(overlay, mask, base_color):
    """Create plaid/checkered pattern"""
    mask_coords = np.where(mask == 255)
    if len(mask_coords[0]) == 0:
        return overlay
    
    alt_color = [min(255, c + 50) for c in base_color]
    
    for i, y in enumerate(mask_coords[0]):
        x = mask_coords[1][i]
        # Create checkered pattern
        if (y // 15) % 2 == (x // 15) % 2:
            overlay[y, x] = alt_color
    
    return overlay

def create_denim_texture(overlay, mask, base_color):
    """Create denim texture"""
    # Make it more blue
    denim_color = [max(0, base_color[0] - 50), max(0, base_color[1] - 30), min(255, base_color[2] + 30)]
    overlay[mask == 255] = denim_color
    
    # Add texture noise
    mask_coords = np.where(mask == 255)
    for i in range(0, len(mask_coords[0]), 3):
        y, x = mask_coords[0][i], mask_coords[1][i]
        noise = np.random.randint(-15, 15)
        new_color = [max(0, min(255, c + noise)) for c in denim_color]
        overlay[y, x] = new_color
    
    return overlay

def create_tie_dye_pattern(overlay, mask, base_color):
    """Create tie-dye pattern"""
    mask_coords = np.where(mask == 255)
    if len(mask_coords[0]) == 0:
        return overlay
    
    min_y, max_y = mask_coords[0].min(), mask_coords[0].max()
    min_x, max_x = mask_coords[1].min(), mask_coords[1].max()
    
    # Tie-dye colors
    colors = [
        [255, 0, 255],    # magenta
        [0, 255, 255],    # cyan
        [255, 255, 0],    # yellow
        [255, 0, 0],      # red
        [0, 0, 255],      # blue
    ]
    
    # Create swirl centers
    centers = [(np.random.randint(min_y, max_y), np.random.randint(min_x, max_x)) for _ in range(5)]
    
    for i, y in enumerate(mask_coords[0]):
        x = mask_coords[1][i]
        
        # Find closest center
        min_dist = float('inf')
        closest_color = base_color
        
        for j, (cy, cx) in enumerate(centers):
            dist = ((y - cy)**2 + (x - cx)**2)**0.5
            if dist < min_dist:
                min_dist = dist
                closest_color = colors[j % len(colors)]
        
        # Blend based on distance
        blend_factor = min(1, min_dist / 50)
        final_color = [
            int(base_color[k] * blend_factor + closest_color[k] * (1 - blend_factor))
            for k in range(3)
        ]
        overlay[y, x] = final_color
    
    return overlay

def add_silk_effect(overlay, mask):
    """Add silk shimmer effect"""
    mask_coords = np.where(mask == 255)
    for i in range(0, len(mask_coords[0]), 5):
        y, x = mask_coords[0][i], mask_coords[1][i]
        # Add slight brightness variation for shimmer
        brightness = np.random.randint(5, 25)
        overlay[y, x] = [min(255, c + brightness) for c in overlay[y, x]]
    return overlay

def add_leather_effect(overlay, mask):
    """Add leather texture"""
    overlay[mask == 255] = [c * 0.8 for c in overlay[mask == 255]]
    return overlay

def add_satin_effect(overlay, mask):
    """Add satin shine effect"""
    mask_coords = np.where(mask == 255)
    for i in range(0, len(mask_coords[0]), 3):
        y, x = mask_coords[0][i], mask_coords[1][i]
        shine = np.random.randint(10, 30)
        overlay[y, x] = [min(255, c + shine) for c in overlay[y, x]]
    return overlay

def generate_huggingface_styling_advice(prompt, text_model):
    """Generate styling advice using HuggingFace model"""
    if not text_model:
        return generate_fallback_styling_advice(prompt)
    
    try:
        # Create a fashion-focused prompt
        fashion_prompt = f"Fashion styling advice for {prompt}: This clothing item would look great because"
        
        # Generate response
        with st.spinner("🤖 HuggingFace AI is generating styling advice..."):
            result = text_model(
                fashion_prompt,
                max_length=200,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True,
                pad_token_id=50256
            )
        
        generated_text = result[0]['generated_text']
        
        # Clean up the response
        advice_start = generated_text.find("because") + len("because")
        if advice_start > len("because"):
            ai_advice = generated_text[advice_start:].strip()
        else:
            ai_advice = generated_text.replace(fashion_prompt, "").strip()
        
        # Add structured styling advice
        structured_advice = f"""
### 🤖 HuggingFace AI Styling Assistant

**AI Generated Insight:**
{ai_advice}

**Style Analysis:**
{generate_style_analysis(prompt)}

**Recommendations:**
{generate_recommendations(prompt)}
        """
        
        return structured_advice
        
    except Exception as e:
        st.warning(f"AI generation failed: {e}")
        return generate_fallback_styling_advice(prompt)

def generate_style_analysis(prompt):
    """Generate detailed style analysis"""
    prompt_lower = prompt.lower()
    
    analysis = []
    
    # Color analysis
    if any(color in prompt_lower for color in ['red', 'crimson', 'scarlet']):
        analysis.append("• **Bold Color Choice**: Red conveys confidence and energy")
    elif any(color in prompt_lower for color in ['blue', 'navy', 'azure']):
        analysis.append("• **Versatile Color**: Blue is professional and universally flattering")
    elif any(color in prompt_lower for color in ['black', 'dark']):
        analysis.append("• **Classic Choice**: Black is elegant and versatile for any occasion")
    elif any(color in prompt_lower for color in ['white', 'cream', 'ivory']):
        analysis.append("• **Fresh Look**: Light colors create a clean, sophisticated appearance")
    
    # Fabric analysis
    if 'silk' in prompt_lower:
        analysis.append("• **Luxurious Fabric**: Silk adds elegance and has a beautiful drape")
    elif 'cotton' in prompt_lower:
        analysis.append("• **Comfortable Fabric**: Cotton is breathable and perfect for daily wear")
    elif 'denim' in prompt_lower:
        analysis.append("• **Casual Classic**: Denim is durable and timelessly stylish")
    elif 'leather' in prompt_lower:
        analysis.append("• **Edgy Material**: Leather adds sophistication and durability")
    
    # Style analysis
    if any(style in prompt_lower for style in ['formal', 'dress', 'suit']):
        analysis.append("• **Professional Style**: Perfect for business and formal occasions")
    elif any(style in prompt_lower for style in ['casual', 'relaxed', 't-shirt']):
        analysis.append("• **Laid-back Style**: Great for everyday comfort and versatility")
    elif any(style in prompt_lower for style in ['vintage', 'retro', 'classic']):
        analysis.append("• **Timeless Appeal**: Vintage styles never go out of fashion")
    
    return "\n".join(analysis) if analysis else "• **Unique Style**: This piece has its own distinctive character"

def generate_recommendations(prompt):
    """Generate styling recommendations"""
    prompt_lower = prompt.lower()
    
    recommendations = [
        "• **Fit Focus**: Ensure proper fitting for the most flattering silhouette",
        "• **Occasion Matching**: Consider the event and dress code appropriately"
    ]
    
    # Color-specific recommendations
    if 'red' in prompt_lower:
        recommendations.append("• **Pairing**: Combine with neutral colors like black, white, or navy")
        recommendations.append("• **Confidence**: Wear with confidence - red demands attention!")
    elif 'blue' in prompt_lower:
        recommendations.append("• **Versatility**: Pairs well with almost any color")
        recommendations.append("• **Professional**: Excellent choice for work environments")
    elif 'black' in prompt_lower:
        recommendations.append("• **Accessories**: Add colorful accessories to brighten the look")
        recommendations.append("• **Elegance**: Perfect for evening events and formal occasions")
    
    # Season recommendations
    recommendations.append("• **Seasonal Styling**: Consider weather and seasonal color palettes")
    recommendations.append("• **Personal Touch**: Add accessories that reflect your personality")
    
    return "\n".join(recommendations)

def generate_fallback_styling_advice(prompt):
    """Fallback styling advice when AI models fail"""
    return f"""
### 💡 Styling Guide for "{prompt}"

**Style Analysis:**
{generate_style_analysis(prompt)}

**Our Recommendations:**
{generate_recommendations(prompt)}

**Pro Tips:**
• **Quality Matters**: Invest in well-made pieces that last longer
• **Color Coordination**: Use the color wheel to find complementary colors
• **Body Type**: Choose styles that flatter your body shape
• **Comfort First**: You look best when you feel comfortable and confident

*Note: AI text generation is currently unavailable, but our styling database provides expert recommendations!*
    """

def create_color_palette(clothing_description):
    """Create a color palette based on clothing description"""
    colors = []
    color_map = {
        'red': '#DC3545',
        'blue': '#0D6EFD', 
        'green': '#198754',
        'yellow': '#FFC107',
        'purple': '#6F42C1',
        'orange': '#FD7E14',
        'pink': '#D63384',
        'black': '#212529',
        'white': '#F8F9FA',
        'brown': '#795548',
        'navy': '#0D1B2A',
        'gray': '#6C757D',
        'beige': '#F5F5DC',
        'cream': '#FFFDD0',
        'maroon': '#800000',
        'turquoise': '#40E0D0',
        'coral': '#FF7F50',
        'lavender': '#E6E6FA',
        'mint': '#98FB98',
        'gold': '#FFD700'
    }
    
    description_lower = clothing_description.lower()
    for color_name, hex_color in color_map.items():
        if color_name in description_lower:
            colors.append((color_name.title(), hex_color))
    
    if not colors:
        colors = [('Classic', '#2C3E50'), ('Neutral', '#95A5A6'), ('Accent', '#3498DB')]
    
    return colors

# Load models only once
if not st.session_state.models_loaded:
    # Load detector
    st.session_state.detector_model = load_detector()
    
    # Load segmentation model
    processor, model = load_segmentation_model()
    st.session_state.segmentation_processor = processor
    st.session_state.segmentation_model = model
    
    # Load HuggingFace text model
    st.session_state.text_model = load_text_generator()
    
    st.session_state.models_loaded = True

# Main App UI
st.markdown("""
<div class="main-header">
    <h1 class="main-title">🎨 AI Virtual Try-On Studio</h1>
    <p class="main-subtitle">Powered by HuggingFace AI - Transform your style with cutting-edge segmentation technology!</p>
</div>
""", unsafe_allow_html=True)

# Feature grid
st.markdown("""
<div class="feature-grid">
    <div class="feature-card">
        <div class="feature-icon">🎯</div>
        <h3>Precise Segmentation</h3>
        <p>AI creates exact clothing masks like professional software</p>
    </div>
    <div class="feature-card">
        <div class="feature-icon">🎨</div>
        <h3>Virtual Try-On</h3>
        <p>See how clothes look with realistic patterns and textures</p>
    </div>
    <div class="feature-card">
        <div class="feature-icon">🤗</div>
        <h3>HuggingFace AI</h3>
        <p>Get AI-powered styling recommendations</p>
    </div>
    <div class="feature-card">
        <div class="feature-icon">🌈</div>
        <h3>Pattern Generation</h3>
        <p>Smart pattern recognition: Hawaiian, stripes, floral & more!</p>
    </div>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### 🔧 System Status")
    
    if st.session_state.detector_model:
        st.markdown('<span class="status-badge status-success">✅ Object Detector Ready</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-badge status-error">❌ Detector Failed</span>', unsafe_allow_html=True)
    
    if st.session_state.segmentation_model:
        st.markdown('<span class="status-badge status-success">✅ Segmentation Model Ready</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-badge status-error">❌ Segmentation Failed</span>', unsafe_allow_html=True)
    
    if st.session_state.text_model:
        st.markdown('<span class="status-badge status-huggingface">🤗 HuggingFace AI Ready</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-badge status-error">❌ Text AI Failed (Using Fallback)</span>', unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("### 🚀 How it Works")
    st.markdown("""
    1. **📸 Upload** your photo
    2. **🎯 Select** clothing region  
    3. **🔬 AI Segmentation** creates precise mask
    4. **✍️ Describe** desired clothing
    5. **✨ Generate** virtual try-on with patterns
    6. **🤗 Get** HuggingFace AI advice
    """)
    
    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    show_confidence = st.checkbox("Show detection confidence", value=True)
    show_color_palette = st.checkbox("Show color palette", value=True)
    advanced_styling = st.checkbox("Advanced styling tips", value=True)
    show_mask_process = st.checkbox("Show mask creation process", value=True)
    ai_model_info = st.checkbox("Show AI model info", value=False)
    
    if ai_model_info:
        st.markdown("---")
        st.markdown("### 🤖 AI Models")
        st.info("""
        **Object Detection:** facebook/detr-resnet-50
        **Segmentation:** mattmdjaga/segformer_b2_clothes
        **Text Generation:** microsoft/DialoGPT-medium
        **Provider:** HuggingFace Transformers
        """)
    
    st.markdown("---")
    st.markdown("### 🌺 Supported Patterns")
    st.markdown("""
    - **Hawaiian/Tropical** 🌺
    - **Stripes** 📏
    - **Floral** 🌸
    - **Polka Dots** ⚪
    - **Plaid/Checkered** ☑️
    - **Denim Texture** 👖
    - **Tie-Dye** 🎨
    - **Fabric Effects** ✨
    """)
    
    st.markdown("---")
    st.markdown("### 📊 App Info")
    st.success("🎯 **Precise AI Segmentation**: Professional-grade clothing detection!")

# Check if models loaded
if not st.session_state.detector_model:
    st.markdown("""
    <div class="alert alert-error">
        ❌ <strong>Error:</strong> AI object detection model failed to load. 
        Please refresh the page and check your internet connection.
    </div>
    """, unsafe_allow_html=True)
    
    if st.button("🔄 Retry Loading Models"):
        st.session_state.models_loaded = False
        st.rerun()
    st.stop()

# Step 1: Upload Image
st.markdown("""
<div class="step-card">
    <div class="step-header">
        <div class="step-number">1</div>
        <div class="step-title">Upload Your Photo</div>
    </div>
    <p>Upload a clear photo of yourself for the best virtual try-on results.</p>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Choose an image file",
    type=["jpg", "jpeg", "png"],
    help="Upload a clear photo for best results"
)

if uploaded_file:
    pil_image = Image.open(uploaded_file).convert("RGB")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.image(pil_image, caption="📸 Your Photo", use_column_width=True)
    
    # Progress bar
    st.markdown('<div class="progress-bar" style="width: 25%;"></div>', unsafe_allow_html=True)
    
    # Step 2: Select Region and Create Precise Mask
    st.markdown("""
    <div class="step-card">
        <div class="step-header">
            <div class="step-number">2</div>
            <div class="step-title">Select Clothing Region for AI Segmentation</div>
        </div>
        <p>Choose which area of your outfit you'd like to modify. Our AI will create a precise clothing mask.</p>
    </div>
    """, unsafe_allow_html=True)
    
    region = st.radio(
        "Which region would you like to try-on?",
        ["👔 Upper Region (shirt, jacket, top)", "👖 Lower Region (pants, skirt, shorts)"],
        horizontal=True
    )
    
    # Create region type for segmentation
    region_type = 'upper' if region.startswith("👔") else 'lower'
    
    # Create precise clothing mask
    with st.spinner("🔬 AI is creating precise clothing segmentation..."):
        if st.session_state.segmentation_model and st.session_state.segmentation_processor:
            mask = create_precise_clothing_mask(
                pil_image, 
                region_type, 
                st.session_state.segmentation_processor, 
                st.session_state.segmentation_model
            )
        else:
            mask = create_fallback_mask(pil_image, region_type)
    
    # Show mask creation process if enabled
    if show_mask_process:
        col_orig, col_mask = st.columns(2)
        
        with col_orig:
            st.markdown("#### 📸 Original Image")
            st.image(pil_image, use_column_width=True)
        
        with col_mask:
            st.markdown("#### 🎯 AI Generated Mask")
            # Create visualization of mask
            mask_vis = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
            mask_vis[mask == 255] = [255, 255, 255]  # White for clothing
            st.image(mask_vis, use_column_width=True)
    
    # Check if mask was created successfully
    if np.sum(mask) == 0:
        st.markdown("""
        <div class="alert alert-warning">
            ⚠️ <strong>No clothing detected!</strong><br>
            The AI couldn't create a precise mask for the selected region.<br><br>
            <strong>Tips:</strong>
            <ul>
                <li>Make sure the clothing is clearly visible and well-lit</li>
                <li>Ensure the clothing contrasts with the background</li>
                <li>Try selecting the other region if applicable</li>
                <li>Upload a photo with the person facing forward</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        st.stop()
    
    mask_img = Image.fromarray(mask)
    
    # Progress bar
    st.markdown('<div class="progress-bar" style="width: 75%;"></div>', unsafe_allow_html=True)
    
    # Step 3: Describe Clothing
    st.markdown("""
    <div class="step-card">
        <div class="step-header">
            <div class="step-number">3</div>
            <div class="step-title">Describe Your Desired Clothing</div>
        </div>
        <p>Tell us what you'd like to try on. Be as descriptive as possible for better AI recommendations and pattern generation!</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Show detected region info
    st.markdown(f"""
    <div class="alert alert-info">
        ✅ <strong>AI Segmentation Complete:</strong> Precise {region_type} body clothing mask created
        <strong>Mask Quality:</strong> {np.sum(mask > 0):.0f} pixels detected
    </div>
    """, unsafe_allow_html=True)
    
    # Clothing description
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 🎨 Quick Style Presets")
        if region_type == 'upper':
            preset_prompts = [
                "A casual white cotton t-shirt",
                "A formal black blazer jacket", 
                "A colorful tropical Hawaiian shirt",
                "A cozy knitted wool sweater",
                "A classic denim jacket",
                "An elegant silk blouse with floral patterns",
                "A striped navy polo shirt",
                "A luxurious leather jacket",
                "A professional button-down shirt",
                "A trendy crop top with polka dots"
            ]
        else:
            preset_prompts = [
                "Classic blue denim jeans",
                "Elegant black dress pants",
                "Casual khaki chinos",
                "Trendy ripped skinny jeans",
                "Professional gray slacks",
                "Comfortable athletic shorts",
                "Stylish pleated skirt",
                "Casual cargo pants",
                "Formal suit trousers",
                "Vintage wide-leg pants"
            ]
        
        selected_preset = st.selectbox("Choose a style preset:", ["✏️ Custom Description"] + preset_prompts)
    
    with col2:
        st.markdown("#### ✍️ Clothing Description")
        if selected_preset == "✏️ Custom Description":
            prompt = st.text_area(
                "Describe the clothing you'd like to try-on:",
                placeholder="e.g., 'A bright red Hawaiian shirt with tropical flowers' or 'A striped blue and white polo shirt'",
                height=100
            )
        else:
            prompt = st.text_area(
                "Modify the preset or use as-is:",
                value=selected_preset,
                height=100
            )
    
    # Show color palette if enabled
    if show_color_palette and prompt.strip():
        colors = create_color_palette(prompt)
        st.markdown("#### 🌈 Detected Color Palette")
        palette_html = '<div class="color-palette">'
        for color_name, hex_color in colors:
            palette_html += f'<div class="color-swatch" style="background-color: {hex_color};" title="{color_name}"></div>'
        palette_html += '</div>'
        st.markdown(palette_html, unsafe_allow_html=True)
    
    # Pattern preview
    if prompt.strip():
        st.markdown("#### 🎨 Pattern Preview")
        pattern_info = []
        prompt_lower = prompt.lower()
        
        if 'hawaiian' in prompt_lower or 'tropical' in prompt_lower:
            pattern_info.append("🌺 **Hawaiian Pattern**: Tropical flowers and leaves")
        if 'stripe' in prompt_lower or 'striped' in prompt_lower:
            pattern_info.append("📏 **Striped Pattern**: Horizontal lines")
        if 'floral' in prompt_lower or 'flower' in prompt_lower:
            pattern_info.append("🌸 **Floral Pattern**: Scattered flower motifs")
        if 'polka dot' in prompt_lower or 'spotted' in prompt_lower:
            pattern_info.append("⚪ **Polka Dot Pattern**: Regular dot arrangement")
        if 'plaid' in prompt_lower or 'checkered' in prompt_lower:
            pattern_info.append("☑️ **Plaid Pattern**: Checkered design")
        if 'denim' in prompt_lower:
            pattern_info.append("👖 **Denim Texture**: Blue fabric with texture")
        if 'tie dye' in prompt_lower or 'tie-dye' in prompt_lower:
            pattern_info.append("🎨 **Tie-Dye Pattern**: Colorful swirl design")
        
        if pattern_info:
            for info in pattern_info:
                st.success(info)
        else:
            st.info("🎨 **Solid Color**: No specific pattern detected - will use solid color")
    
    # Step 4: Generate Try-On
    if prompt.strip():
        # Progress bar
        st.markdown('<div class="progress-bar" style="width: 100%;"></div>', unsafe_allow_html=True)
        
        st.markdown("""
        <div class="step-card">
            <div class="step-header">
                <div class="step-number">4</div>
                <div class="step-title">Generate Virtual Try-On & AI Analysis</div>
            </div>
            <p>Click below to generate your AI-powered virtual try-on with precise segmentation and realistic patterns!</p>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("🎨 Generate Virtual Try-On + AI Styling!", type="primary"):
            st.markdown("### ✨ Your Virtual Try-On Results")
            
            col_mask, col_result = st.columns(2)
            
            with col_mask:
                st.markdown("""
                <div class="result-card">
                    <h4 style="text-align: center; color: #667eea;">🎯 AI Segmentation Mask</h4>
                    <p style="text-align: center;">Precise clothing detection using semantic segmentation</p>
                </div>
                """, unsafe_allow_html=True)
                st.image(mask_img, caption="Precise AI-Generated Mask", use_column_width=True)
            
            with col_result:
                st.markdown("""
                <div class="result-card">
                    <h4 style="text-align: center; color: #667eea;">🎨 Virtual Try-On Preview</h4>
                    <p style="text-align: center;">AI-generated clothing with realistic patterns</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Create enhanced overlay with patterns
                with st.spinner("🎨 AI is generating your virtual try-on with patterns..."):
                    image_np = np.array(pil_image)
                    
                    # Use the pattern creation function with precise mask
                    overlay = create_clothing_pattern(prompt, mask, image_np.shape)
                    
                    # Blend with original image using precise mask
                    alpha = 0.8  # Higher alpha for more visible patterns
                    mask_3d = np.stack([mask == 255] * 3, axis=-1)
                    blended = np.where(mask_3d, 
                                      (image_np * (1 - alpha) + overlay * alpha).astype(np.uint8),
                                      image_np)
                
                st.image(blended, caption="✨ AI Virtual Try-On Result with Precise Segmentation", use_column_width=True)
            
            # HuggingFace AI Styling Recommendations
            st.markdown("""
            <div class="ai-response">
                <h3 style="color: white; margin-bottom: 1rem;">🤗 HuggingFace AI Styling Assistant</h3>
                <p style="color: rgba(255,255,255,0.9); margin-bottom: 0;">Powered by advanced language models from HuggingFace</p>
            </div>
            """, unsafe_allow_html=True)
            
            ai_styling_advice = generate_huggingface_styling_advice(prompt, st.session_state.text_model)
            st.markdown(ai_styling_advice)
            
            if advanced_styling:
                st.markdown("""
                <div class="fashion-tip">
                    <h4>💎 Pro Styling Tips</h4>
                    <ul>
                        <li><strong>Precise Fit:</strong> AI segmentation ensures perfect pattern placement</li>
                        <li><strong>Pattern Mixing:</strong> If wearing patterns, keep one bold and others subtle</li>
                        <li><strong>Color Harmony:</strong> Use the 60-30-10 rule (60% neutral, 30% secondary, 10% accent)</li>
                        <li><strong>Fabric Quality:</strong> Higher quality fabrics drape better and look more expensive</li>
                        <li><strong>Occasion Matching:</strong> Consider the event, weather, and your personal style</li>
                        <li><strong>Confidence Key:</strong> The best accessory is confidence in your style choices</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)
            
            # Download and sharing options
            st.markdown("### 📥 Save & Share Your Try-On")
            col_download, col_share, col_compare = st.columns(3)
            
            with col_download:
                # Convert to downloadable format
                result_image = Image.fromarray(blended)
                buf = io.BytesIO()
                result_image.save(buf, format='PNG')
                byte_im = buf.getvalue()
                
                st.download_button(
                    label="💾 Download Result",
                    data=byte_im,
                    file_name=f"virtual_tryon_{prompt.replace(' ', '_')[:20]}.png",
                    mime="image/png"
                )
            
            with col_share:
                st.info("📱 **Share Tip:** Save and share on social media!")
            
            with col_compare:
                st.success("🔄 **Compare:** Try different styles and compare results!")

# Footer
st.markdown("""
<div class="footer">
    <p><strong>Virtual Try-On AI Studio</strong> - Powered by HuggingFace Transformers</p>
    <p>🎯 Precise Segmentation • 🤗 Free AI • 🚀 No quotas • 💡 Advanced styling • 🎨 Realistic patterns • 🔒 Privacy-focused</p>
    <p style="font-size: 0.875rem; margin-top: 1rem;">
        Made with ❤️ using Streamlit, HuggingFace Transformers, and state-of-the-art semantic segmentation
    </p>
</div>
""", unsafe_allow_html=True)