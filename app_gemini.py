import streamlit as st
import numpy as np
from PIL import Image, ImageDraw
import torch
from transformers import pipeline
import google.generativeai as genai
import base64
import io
import os
import warnings
import logging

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

# Custom CSS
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
    
    .result-card {
        background: white;
        border-radius: 15px;
        padding: 1.5rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        border: 1px solid #e9ecef;
        margin: 1rem 0;
    }
    
    .footer {
        text-align: center;
        padding: 2rem;
        color: #718096;
        border-top: 1px solid #e2e8f0;
        margin-top: 3rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'detector_model' not in st.session_state:
    st.session_state.detector_model = None
if 'gemini_model' not in st.session_state:
    st.session_state.gemini_model = None
if 'models_loaded' not in st.session_state:
    st.session_state.models_loaded = False

# Functions
def load_detector():
    """Load object detection model"""
    try:
        with st.spinner("Loading object detection model..."):
            detector = pipeline('object-detection', model='facebook/detr-resnet-50')
        return detector
    except Exception as e:
        st.error(f"Failed to load detector: {e}")
        return None

def setup_gemini():
    """Setup Gemini model"""
    try:
        api_key = None
        
        # Try to get API key from secrets or environment
        try:
            api_key = st.secrets["GEMINI_API_KEY"]
        except:
            api_key = os.getenv("GEMINI_API_KEY")
        
        if not api_key:
            return None
        
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-1.5-pro')
        return model
    except Exception as e:
        return None

def generate_clothing_description(prompt):
    """Generate clothing description using Gemini"""
    if not st.session_state.gemini_model:
        return "Configure Gemini API to get AI styling recommendations!"
    
    try:
        detailed_prompt = f"""
        You are a fashion consultant. Provide styling advice for: {prompt}
        
        Give:
        1. How this would look on the person
        2. Color combinations
        3. Styling suggestions
        4. Occasions to wear it
        
        Keep it under 150 words.
        """
        
        response = st.session_state.gemini_model.generate_content(detailed_prompt)
        return response.text
    except Exception as e:
        return f"Error: {str(e)}"

# Load models only once
if not st.session_state.models_loaded:
    # Load detector
    st.session_state.detector_model = load_detector()
    
    # Load Gemini
    st.session_state.gemini_model = setup_gemini()
    
    st.session_state.models_loaded = True

# Main App UI
st.markdown("""
<div class="main-header">
    <h1 class="main-title">🎨 AI Virtual Try-On Studio</h1>
    <p class="main-subtitle">Transform your style with artificial intelligence</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### 🔧 System Status")
    
    if st.session_state.detector_model:
        st.markdown('<span class="status-badge status-success">✅ Object Detector Ready</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-badge status-error">❌ Detector Failed</span>', unsafe_allow_html=True)
    
    if st.session_state.gemini_model:
        st.markdown('<span class="status-badge status-success">✅ Gemini AI Ready</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-badge status-error">❌ Gemini API Missing</span>', unsafe_allow_html=True)
        
        # API Key input
        api_key_input = st.text_input("Enter Gemini API Key:", type="password")
        if api_key_input and st.button("Configure"):
            try:
                genai.configure(api_key=api_key_input)
                st.session_state.gemini_model = genai.GenerativeModel('gemini-1.5-pro')
                st.success("✅ Configured!")
                st.rerun()
            except Exception as e:
                st.error(f"❌ Failed: {e}")
    
    st.markdown("---")
    st.markdown("### 🚀 How it Works")
    st.markdown("""
    1. **📸 Upload** your photo
    2. **🎯 Select** clothing region  
    3. **✍️ Describe** desired clothing
    4. **✨ Generate** virtual try-on
    """)
    
    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    show_confidence = st.checkbox("Show detection confidence", value=True)

# Check if detector loaded
if not st.session_state.detector_model:
    st.markdown("""
    <div class="alert alert-error">
        ❌ <strong>Error:</strong> Object detection model failed to load. 
        Please refresh the page and check your internet connection.
    </div>
    """, unsafe_allow_html=True)
    
    if st.button("🔄 Retry Loading"):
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
    
    # Step 2: Detect Regions
    st.markdown("""
    <div class="step-card">
        <div class="step-header">
            <div class="step-number">2</div>
            <div class="step-title">Select Clothing Region</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    region = st.radio(
        "Which region to try-on?",
        ["👔 Upper (shirt, jacket)", "👖 Lower (pants, skirt)"],
        horizontal=True
    )
    
    # Detect objects
    with st.spinner("🔍 Detecting clothing regions..."):
        try:
            results = st.session_state.detector_model(pil_image)
        except Exception as e:
            st.error(f"Detection failed: {e}")
            st.stop()
    
    # Filter results
    upper_labels = ['shirt', 'jacket', 'top', 't-shirt', 'dress', 'coat', 'blouse', 'sweater']
    lower_labels = ['pants', 'skirt', 'shorts', 'jeans', 'trousers']
    
    upper_options = [r for r in results if r['label'].lower() in upper_labels]
    lower_options = [r for r in results if r['label'].lower() in lower_labels]
    person_options = [r for r in results if r['label'].lower() == 'person']
    
    if region.startswith("👔"):
        display_options = upper_options if upper_options else person_options
    else:
        display_options = lower_options if lower_options else person_options
    
    if not display_options:
        st.markdown("""
        <div class="alert alert-warning">
            ⚠️ No suitable regions detected. Try a different photo or region.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("### 🎯 Detected Regions")
        
        # Show detected regions
        cols = st.columns(min(3, len(display_options)))
        for idx, item in enumerate(display_options):
            box = item['box']
            preview = pil_image.copy()
            draw = ImageDraw.Draw(preview)
            draw.rectangle([box['xmin'], box['ymin'], box['xmax'], box['ymax']], 
                         outline='#667eea', width=3)
            
            confidence_text = f" ({item['score']:.2f})" if show_confidence else ""
            cols[idx % len(cols)].image(
                preview, 
                caption=f"🏷️ {item['label']}{confidence_text}", 
                use_column_width=True
            )
        
        # Step 3: Describe Clothing
        st.markdown("""
        <div class="step-card">
            <div class="step-header">
                <div class="step-number">3</div>
                <div class="step-title">Describe Desired Clothing</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        choice_idx = st.selectbox(
            "Select region:",
            range(len(display_options)),
            format_func=lambda i: f"🏷️ {display_options[i]['label']} (confidence: {display_options[i]['score']:.2f})"
        )
        
        selected = display_options[choice_idx]
        box = selected['box']
        
        # Create mask
        mask = np.zeros(pil_image.size[::-1], dtype=np.uint8)
        mask[int(box['ymin']):int(box['ymax']), int(box['xmin']):int(box['xmax'])] = 255
        mask_img = Image.fromarray(mask)
        
        # Clothing description
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 🎨 Quick Presets")
            preset_prompts = [
                "A casual white t-shirt",
                "A formal black suit jacket", 
                "A colorful Hawaiian shirt",
                "A cozy winter sweater",
                "A denim jacket",
                "A red evening dress",
                "A striped polo shirt",
                "A leather jacket"
            ]
            selected_preset = st.selectbox("Choose preset:", ["Custom"] + preset_prompts)
        
        with col2:
            st.markdown("#### ✍️ Description")
            if selected_preset == "Custom":
                prompt = st.text_input(
                    "Describe the clothing:",
                    placeholder="e.g., 'A bright red silk blouse with floral patterns'"
                )
            else:
                prompt = st.text_input(
                    "Describe the clothing:",
                    value=selected_preset
                )
        
        # Step 4: Generate Try-On
        if prompt.strip():
            st.markdown("""
            <div class="step-card">
                <div class="step-header">
                    <div class="step-number">4</div>
                    <div class="step-title">Generate Virtual Try-On</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            if st.button("🎨 Generate Virtual Try-On!", type="primary"):
                st.markdown("### ✨ Results")
                
                col_mask, col_result = st.columns(2)
                
                with col_mask:
                    st.markdown("""
                    <div class="result-card">
                        <h4 style="text-align: center; color: #667eea;">🎯 Selected Region</h4>
                    </div>
                    """, unsafe_allow_html=True)
                    st.image(mask_img, caption="Region Mask", use_column_width=True)
                
                with col_result:
                    st.markdown("""
                    <div class="result-card">
                        <h4 style="text-align: center; color: #667eea;">🎨 Virtual Try-On</h4>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Create simple overlay
                    image_np = np.array(pil_image)
                    overlay = image_np.copy()
                    
                    # Color mapping
                    color_map = {
                        'red': [255, 100, 100],
                        'blue': [100, 100, 255],
                        'green': [100, 255, 100],
                        'yellow': [255, 255, 100],
                        'purple': [200, 100, 255],
                        'orange': [255, 165, 0],
                        'pink': [255, 192, 203],
                        'black': [50, 50, 50],
                        'white': [240, 240, 240],
                        'brown': [165, 42, 42]
                    }
                    
                    # Find color in prompt
                    clothing_color = [200, 150, 100]  # default
                    for color, rgb in color_map.items():
                        if color in prompt.lower():
                            clothing_color = rgb
                            break
                    
                    overlay[mask == 255] = clothing_color
                    alpha = 0.6
                    blended = (image_np * (1 - alpha) + overlay * alpha).astype(np.uint8)
                    
                    st.image(blended, caption="AI Try-On Result", use_column_width=True)
                
                # AI Recommendations
                if st.session_state.gemini_model:
                    with st.spinner("🤖 Generating AI recommendations..."):
                        ai_description = generate_clothing_description(prompt)
                        
                        st.markdown("""
                        <div class="result-card">
                            <h3 style="color: #667eea;">🤖 AI Styling Recommendations</h3>
                        </div>
                        """, unsafe_allow_html=True)
                        st.write(ai_description)
                else:
                    st.markdown("""
                    <div class="alert alert-info">
                        💡 Configure Gemini API for AI styling recommendations!
                    </div>
                    """, unsafe_allow_html=True)

# Footer
st.markdown("""
<div class="footer">
    <p><strong>Virtual Try-On AI Studio</strong> - Powered by Streamlit & AI</p>
    <p>Transform your shopping experience with AI technology</p>
</div>
""", unsafe_allow_html=True)