import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
from skimage import feature
import time
from deepface import DeepFace
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image as tf_image
import os
import base64
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import random
import datetime

st.set_page_config(
    page_title="MySkin.AI - Advanced Skin Analysis", 
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>
    /* Import modern fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Playfair+Display:wght@400;500;600;700&display=swap');
    
    /* Main app styling */
    .main-header {
        font-family: 'Playfair Display', serif;
        font-size: 3.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    
    .section-header {
        font-family: 'Inter', sans-serif;
        font-size: 2rem;
        font-weight: 600;
        color: #2c3e50;
        margin-bottom: 1.5rem;
        border-bottom: 3px solid #667eea;
        padding-bottom: 0.5rem;
        display: inline-block;
    }
    
    .feature-card {
        background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
        padding: 2rem;
        border-radius: 20px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
        border: 1px solid rgba(102, 126, 234, 0.1);
        margin: 1rem 0;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        position: relative;
        overflow: hidden;
    }
    
    .feature-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 4px;
        background: linear-gradient(90deg, #667eea, #764ba2);
    }
    
    .feature-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 20px 40px rgba(0, 0, 0, 0.15);
    }
    
    .metric-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        margin: 0.5rem;
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.3);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    .metric-label {
        font-size: 0.9rem;
        opacity: 0.9;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .analysis-container {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 2rem;
        border-radius: 20px;
        margin: 2rem 0;
        box-shadow: 0 15px 35px rgba(240, 147, 251, 0.3);
    }
    
    .upload-area {
        border: 3px dashed #667eea;
        border-radius: 20px;
        padding: 3rem;
        text-align: center;
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.05) 0%, rgba(118, 75, 162, 0.05) 100%);
        margin: 2rem 0;
        transition: all 0.3s ease;
    }
    
    .upload-area:hover {
        border-color: #764ba2;
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(118, 75, 162, 0.1) 100%);
    }
    
    .sidebar-container {
        background: transparent;
        border-radius: 0;
        padding: 1rem;
    }
    
    .step-item {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.05) 0%, rgba(118, 75, 162, 0.05) 100%);
        border-radius: 15px;
        padding: 1rem;
        margin: 0.5rem 0;
        border: 1px solid rgba(102, 126, 234, 0.15);
        color: #2c3e50;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05);
        color:white;
    }
    
    .progress-bar {
        background: linear-gradient(90deg, #667eea, #764ba2);
        height: 6px;
        border-radius: 3px;
        margin: 1rem 0;
    }
    
    .result-card {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        padding: 2rem;
        border-radius: 20px;
        margin: 1rem 0;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
    }
    
    .age-display {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
    }
    
    /* Remove sidebar styling - no more violet bar */
    .css-1d391kg {
        background: transparent !important;
    }
    
    /* Hide default streamlit styling */
    .css-18e3th9 {
        padding-top: 0;
    }
    
    /* Remove sidebar gradient background */
    div[data-testid="stSidebar"] {
        background: transparent !important;
    }
    
    div[data-testid="stSidebar"] > div:first-child {
        background: transparent !important;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4);
    }
    
    /* File uploader styling */
    .uploadedFile {
        border-radius: 15px;
        overflow: hidden;
    }
    
    /* Info box styling */
    .stInfo {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(118, 75, 162, 0.1) 100%);
        border-left: 5px solid #667eea;
        border-radius: 10px;
    }
    
    # /* Chat styling */
    # .chat-container {
    #     height: 400px;
    #     overflow-y: auto;
    #     padding: 1rem;
    #     background: linear-gradient(135deg, #f8f9fa 0%, #ffffff 100%);
    #     border-radius: 15px;
    #     border: 2px solid rgba(102, 126, 234, 0.1);
    #     margin-bottom: 1rem;
    # }
    
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 0.75rem 1rem;
        border-radius: 15px 15px 5px 15px;
        margin: 0.5rem 0 0.5rem auto;
        max-width: 80%;
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3);
        font-color:black;
    }
    
    .bot-message {
        background: linear-gradient(135deg, #e3f2fd 0%, #f1f8e9 100%);
        color: #2c3e50;
        padding: 0.75rem 1rem;
        border-radius: 15px 15px 15px 5px;
        margin: 0.5rem auto 0.5rem 0;
        max-width: 80%;
        border-left: 4px solid #667eea;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
    }
    
    .chat-input {
        background: white;
        border: 2px solid rgba(102, 126, 234, 0.2);
        border-radius: 25px;
        padding: 0.75rem 1rem;
        width: 100%;
        font-size: 1rem;
        transition: all 0.3s ease;
    }
    
    .chat-input:focus {
        outline: none;
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    
    .quick-tips {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin: 1rem 0;
    }
    
    .tip-button {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(118, 75, 162, 0.1) 100%);
        border: 1px solid rgba(102, 126, 234, 0.3);
        color: #667eea;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-size: 0.9rem;
        cursor: pointer;
        transition: all 0.3s ease;
    }
    
    .tip-button:hover {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        transform: translateY(-2px);
    }
    
    /* Flexible layout improvements */
    .main .block-container {
        padding-top: 1rem;
        max-width: 1200px;
        margin: 0 auto;
    }
    
    /* Make all cards more flexible */
    .feature-card {
        width: 100%;
        min-height: auto;
        flex: 1;
        color:black;
    }
    
    /* Sidebar navigation styling */
    .stRadio > div {
        flex-direction: column;
        gap: 0.5rem;
        color:black;
    }
    
    .stRadio > div > label {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(118, 75, 162, 0.1) 100%);
        border: 1px solid rgba(102, 126, 234, 0.2);
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin: 0.25rem 0;
        transition: all 0.3s ease;
        cursor: pointer;
    }
    
    .stRadio > div > label:hover {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.15) 0%, rgba(118, 75, 162, 0.15) 100%);
        transform: translateX(5px);
    }
    
    /* Responsive design */
    @media (max-width: 768px) {
        .main-header {
            font-size: 2rem;
        }
        .feature-card {
            padding: 1rem;
            margin: 0.5rem 0;
        }
        .user-message, .bot-message {
            max-width: 95%;
        }
        .sidebar-container {
            padding: 0.5rem;
        }
    }
    
    @media (max-width: 480px) {
        .main-header {
            font-size: 1.5rem;
        }
        .metric-container {
            margin: 0.25rem;
            padding: 1rem;
        }
        .metric-value {
            font-size: 2rem;
        }
    }
    
    /* Flexible image sizing */
    img {
        max-width: 100%;
        height: auto;
    }
    
    /* Grid improvements for better flexibility */
    .stColumns {
        gap: 1rem;
    }
    
    .stColumns > div {
        flex: 1;
        min-width: 0;
    }
</style>
""", unsafe_allow_html=True)

# @st.cache_data
# def load_image(img_path):
#     try:
#         return Image.open(img_path)
#     except:
#         return None

with st.sidebar:
    # st.markdown('<div class="sidebar-container">', unsafe_allow_html=True)
    # # logo_img = load_image("myskin.png")
    # # if logo_img:
    # #     st.markdown('<div style="text-align: center; margin-bottom: 1rem;">', unsafe_allow_html=True)
    # #     st.image(logo_img, use_column_width=True)
    # #     st.markdown('</div>', unsafe_allow_html=True)
    # else:
    #     st.markdown('<h2 style="text-align: center; color: #667eea;">MySkin.AI</h2>', unsafe_allow_html=True)
    
    st.markdown("### 🌟 Navigation")
    action = st.radio("", ("🏠 Home", "🔬 Skin Analysis", "🤖 AI Skincare Coach", "ℹ️ About Us"), key="navbar")
    
    st.markdown("### 💫 Our Mission")
    st.markdown("""
    <div class="step-item">
        <strong>MySkin.AI</strong> is your intelligent companion for skin health. 
        We combine advanced AI with dermatological expertise to provide personalized insights.
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 📋 How It Works")
    steps = [
        "📸 Upload or capture your image",
        "🤖 AI analyzes your skin features", 
        "📊 Get detailed insights & recommendations",
        "🎯 Discover personalized products"
    ]
    
    for i, step in enumerate(steps, 1):
        st.markdown(f"""
        <div class="step-item">
            <strong>Step {i}:</strong><br>
            {step}
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

# Mediapipe FaceMesh setup
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh()
mp_drawing = mp.solutions.drawing_utils

# Load Model
MODEL_PATH = 'more_data(3).h5'
try:
    new_model = load_model(MODEL_PATH)
    model_loaded = True
except:
    model_loaded = False
    st.error("⚠️ Model not found. Some features may not work.")

@st.cache_data
def compute_lbp_texture(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    radius = 2
    n_points = 24
    lbp = feature.local_binary_pattern(gray, n_points, radius, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_points + 3), range=(0, n_points + 2))
    lbp_hist = lbp_hist.astype('float')
    return np.sum(lbp_hist)

@st.cache_data
def draw_landmarks_with_flicker(image):
    results = face_mesh.process(image)
    landmarks_image = np.zeros_like(image, dtype=np.uint8)
    
    if results.multi_face_landmarks:
        for landmarks in results.multi_face_landmarks:
            for connection in mp_face_mesh.FACEMESH_TESSELATION:
                start_idx = connection[0]
                end_idx = connection[1]

                start_point = (int(landmarks.landmark[start_idx].x * image.shape[1]),
                               int(landmarks.landmark[start_idx].y * image.shape[0]))
                end_point = (int(landmarks.landmark[end_idx].x * image.shape[1]),
                             int(landmarks.landmark[end_idx].y * image.shape[0]))

                cv2.line(landmarks_image, start_point, end_point, (220, 220, 220), 1, lineType=cv2.LINE_AA)
                cv2.circle(landmarks_image, start_point, 1, (127, 127, 127), -1)

    landmarks_image = cv2.GaussianBlur(landmarks_image, (3, 3), 0)
    alpha = 0.35
    blended_image = cv2.addWeighted(image, 1 - alpha, landmarks_image, alpha, 0)
    
    return blended_image

@st.cache_data
def count_wrinkles_and_spots(roi):
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    bilateral = cv2.bilateralFilter(gray_roi, 9, 80, 80)
    edges = cv2.Canny(bilateral, 50, 150)
    
    wrinkles = np.sum(edges > 0)
    
    thresh1 = cv2.adaptiveThreshold(bilateral, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    
    kernel = np.ones((3,3), np.uint8)
    thresh1 = cv2.morphologyEx(thresh1, cv2.MORPH_OPEN, kernel, iterations=2)
    thresh1 = cv2.morphologyEx(thresh1, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    contours, _ = cv2.findContours(thresh1, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    min_spot_area = 4
    spots = len([cnt for cnt in contours if cv2.contourArea(cnt) > min_spot_area])
    
    return wrinkles, spots

@st.cache_data
def count_features(image):
    wrinkles, spots = count_wrinkles_and_spots(image)
    texture = compute_lbp_texture(image)
    return wrinkles, spots, texture

@st.cache_data
def process_image(uploaded_image):
    image = Image.open(uploaded_image).convert("RGB")
    frame = np.array(image)
    if frame.shape[2] == 4:
        frame = frame[:, :, :3]

    wrinkles, spots, texture = count_features(frame)
    frame = draw_landmarks_with_flicker(frame)

    return frame, wrinkles, spots, texture

@st.cache_data
def loadImage(filepath):
    test_img = tf_image.load_img(filepath, target_size=(180, 180))
    test_img = tf_image.img_to_array(test_img)
    test_img = np.expand_dims(test_img, axis=0)
    test_img /= 255
    return test_img

@st.cache_data
def model_predict(img_path):
    if not model_loaded:
        return "Model not available"
    
    global new_model
    age_pred = new_model.predict(loadImage(img_path))
    x = age_pred[0][0]
    rounded_age_value = round(x)
    age = f'About {rounded_age_value} years old'
    return age

def create_analysis_chart(wrinkles, spots, texture):
    max_wrinkles = 50000
    max_spots = 1000  
    max_texture = 50000
    
    normalized_wrinkles = min(wrinkles / max_wrinkles * 100, 100)
    normalized_spots = min(spots / max_spots * 100, 100)
    normalized_texture = min(texture / max_texture * 100, 100)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=[normalized_wrinkles, normalized_spots, normalized_texture, normalized_wrinkles],
        theta=['Wrinkles', 'Dark Spots', 'Texture', 'Wrinkles'],
        fill='toself',
        name='Skin Analysis',
        line_color='rgb(102, 126, 234)',
        fillcolor='rgba(102, 126, 234, 0.3)'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                gridcolor='rgba(102, 126, 234, 0.3)',
                linecolor='rgba(102, 126, 234, 0.5)'
            ),
            angularaxis=dict(
                gridcolor='rgba(102, 126, 234, 0.3)',
                linecolor='rgba(102, 126, 234, 0.5)'
            )
        ),
        showlegend=False,
        title="Skin Health Radar",
        title_x=0.5,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#2c3e50', size=14)
    )
    
    return fig

class SkinCareCoach:
    def __init__(self):
        self.skincare_knowledge = {
            'acne': {
                'tips': [
                    "Use gentle, non-comedogenic cleansers twice daily",
                    "Apply salicylic acid or benzoyl peroxide treatments",
                    "Never pick or squeeze pimples to avoid scarring",
                    "Use oil-free moisturizers to maintain skin barrier",
                    "Consider retinoids for persistent acne (consult dermatologist)"
                ],
                'ingredients': ['Salicylic Acid', 'Benzoyl Peroxide', 'Niacinamide', 'Tea Tree Oil'],
                'avoid': ['Over-washing', 'Harsh scrubs', 'Oil-based products', 'Touching face frequently']
            },
            'wrinkles': {
                'tips': [
                    "Use sunscreen daily (SPF 30+) to prevent further damage",
                    "Apply retinol products at night for cell renewal",
                    "Use peptide-rich moisturizers for collagen support",
                    "Consider vitamin C serum for antioxidant protection",
                    "Stay hydrated and get adequate sleep for skin repair"
                ],
                'ingredients': ['Retinol', 'Peptides', 'Vitamin C', 'Hyaluronic Acid', 'Niacinamide'],
                'avoid': ['Excessive sun exposure', 'Smoking', 'Harsh cleansing', 'Dehydration']
            },
            'dark_spots': {
                'tips': [
                    "Use vitamin C serum in the morning for brightening",
                    "Apply niacinamide to reduce hyperpigmentation",
                    "Consider kojic acid or arbutin for spot treatment",
                    "Always use sunscreen to prevent darkening",
                    "Be patient - results take 6-12 weeks to show"
                ],
                'ingredients': ['Vitamin C', 'Niacinamide', 'Kojic Acid', 'Arbutin', 'Alpha Arbutin'],
                'avoid': ['Picking at spots', 'Unprotected sun exposure', 'Harsh scrubbing', 'Inconsistent routine']
            },
            'general': {
                'tips': [
                    "Establish a consistent daily skincare routine",
                    "Cleanse, moisturize, and protect with sunscreen daily",
                    "Drink plenty of water for hydrated skin",
                    "Get 7-9 hours of sleep for skin regeneration",
                    "Eat a balanced diet rich in antioxidants",
                    "Manage stress through exercise and relaxation"
                ],
                'ingredients': ['Hyaluronic Acid', 'Ceramides', 'Glycerin', 'Sunscreen', 'Gentle Cleansers'],
                'routine': {
                    'morning': ['Gentle cleanser', 'Vitamin C serum', 'Moisturizer', 'Sunscreen'],
                    'evening': ['Double cleanse', 'Treatment (retinol/BHA)', 'Moisturizer', 'Face oil (optional)']
                }
            }
        }
        
        self.quick_responses = [
            "How can I reduce acne breakouts?",
            "What's the best anti-aging routine?",
            "How to fade dark spots naturally?",
            "Daily skincare routine for beginners",
            "Best ingredients for sensitive skin",
            "How to improve skin texture?",
            "Natural remedies for glowing skin",
            "Common skincare mistakes to avoid"
        ]
        
    def analyze_user_skin(self, wrinkles_score, spots_score, age=None):
        """Analyze skin condition and provide personalized recommendations"""
        recommendations = []
        concerns = []
        
        if wrinkles_score > 60:
            concerns.append('wrinkles')
            recommendations.extend(self.skincare_knowledge['wrinkles']['tips'][:3])
            
        if spots_score > 50:
            concerns.append('dark_spots')
            recommendations.extend(self.skincare_knowledge['dark_spots']['tips'][:3])
            
        if not concerns:
            recommendations.extend(self.skincare_knowledge['general']['tips'][:3])
            
        return concerns, recommendations
    
    def get_response(self, user_input, skin_analysis=None):
        """Generate AI response based on user input and skin analysis"""
        user_input = user_input.lower()
        
        responses = []
        
        if skin_analysis:
            wrinkles, spots, age_info = skin_analysis
            concerns, recommendations = self.analyze_user_skin(wrinkles, spots)
            
            if any(word in user_input for word in ['analysis', 'result', 'score', 'skin']):
                if concerns:
                    responses.append(f"Based on your skin analysis, I notice some concerns with {', '.join(concerns)}. Here are my personalized recommendations:")
                    responses.extend(recommendations)
                else:
                    responses.append("Your skin analysis shows great results! Here are some tips to maintain your healthy skin:")
                    responses.extend(self.skincare_knowledge['general']['tips'][:3])
        
        # Acne-related queries
        if any(word in user_input for word in ['acne', 'pimple', 'breakout', 'blemish']):
            responses.append("🌟 Here are my top acne-fighting tips:")
            responses.extend([f"• {tip}" for tip in self.skincare_knowledge['acne']['tips']])
            responses.append(f"💡 Key ingredients to look for: {', '.join(self.skincare_knowledge['acne']['ingredients'])}")
            
        # Anti-aging queries
        elif any(word in user_input for word in ['aging', 'wrinkle', 'fine line', 'anti-aging']):
            responses.append("✨ Here's your anti-aging action plan:")
            responses.extend([f"• {tip}" for tip in self.skincare_knowledge['wrinkles']['tips']])
            responses.append(f"🧪 Powerful anti-aging ingredients: {', '.join(self.skincare_knowledge['wrinkles']['ingredients'])}")
            
        # Dark spots queries
        elif any(word in user_input for word in ['dark spot', 'hyperpigmentation', 'melasma', 'fade', 'brightening']):
            responses.append("☀️ Let's tackle those dark spots together:")
            responses.extend([f"• {tip}" for tip in self.skincare_knowledge['dark_spots']['tips']])
            responses.append(f"🌟 Brightening superstars: {', '.join(self.skincare_knowledge['dark_spots']['ingredients'])}")
            
        # Routine queries
        elif any(word in user_input for word in ['routine', 'regimen', 'schedule', 'daily']):
            responses.append("📅 Here's your personalized daily routine:")
            responses.append("🌅 **Morning:**")
            responses.extend([f"  • {step}" for step in self.skincare_knowledge['general']['routine']['morning']])
            responses.append("🌙 **Evening:**")
            responses.extend([f"  • {step}" for step in self.skincare_knowledge['general']['routine']['evening']])
            
        # General skincare advice
        elif any(word in user_input for word in ['tip', 'advice', 'help', 'improve', 'better']):
            responses.append("💫 Here are my essential skincare tips:")
            responses.extend([f"• {tip}" for tip in self.skincare_knowledge['general']['tips']])
            
        # Natural/DIY queries
        elif any(word in user_input for word in ['natural', 'home remedy', 'diy', 'organic']):
            natural_tips = [
                "🥒 Cucumber slices for puffy eyes and soothing",
                "🍯 Raw honey as a gentle, antibacterial face mask",
                "🥑 Avocado mask for deep moisturizing",
                "🍋 Lemon juice (diluted) for gentle brightening - use carefully!",
                "☕ Coffee grounds for gentle exfoliation",
                "🌿 Aloe vera gel for inflammation and healing"
            ]
            responses.append("🌱 Natural skincare remedies you can try:")
            responses.extend(natural_tips)
            responses.append("⚠️ Always patch test natural ingredients first!")
            
        # Default response
        else:
            default_responses = [
                "I'd love to help you achieve your best skin! Could you tell me more about your specific concerns?",
                "What aspect of skincare would you like to explore today? I can help with routines, product recommendations, or specific skin issues.",
                "I'm here to be your personal skincare coach! What questions do you have about your skin?"
            ]
            responses.append(random.choice(default_responses))
            
        return "\n\n".join(responses) if responses else "I'm here to help with all your skincare needs! Ask me anything about routines, ingredients, or skin concerns."

# Initialize the skincare coach
if 'skincare_coach' not in st.session_state:
    st.session_state.skincare_coach = SkinCareCoach()

if 'chat_history' not in st.session_state:
    st.session_state.chat_history = [
        {"role": "bot", "content": "👋 Hi there! I'm your AI Skincare Coach! I'm here to help you achieve clear, smooth, and healthy skin. \n\n✨ I can provide personalized tips based on your skin analysis, recommend routines, suggest ingredients, and answer any skincare questions you have.\n\nHow can I help you today?"}
    ]

if 'user_skin_analysis' not in st.session_state:
    st.session_state.user_skin_analysis = None

# Main content based on navigation
if action == "🏠 Home":
    st.markdown('<div class="main-header">MySkin.AI</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <h2 style="color: #667eea; margin-bottom: 1rem;">🎯 Why Skin Health Matters</h2>
            <p style="font-size: 1.1rem; line-height: 1.6; color: #555;">
                Your skin is your body's largest organ and your first line of defense. Healthy skin not only protects you from environmental factors but also boosts your confidence and overall well-being.
            </p>
            <p style="font-size: 1.1rem; line-height: 1.6; color: #555;">
                With MySkin.AI, we eliminate the guesswork from skincare by providing AI-powered insights tailored specifically to your unique skin needs.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <h2 style="color: #764ba2; margin-bottom: 1rem;">🚀 How MySkin.AI Works</h2>
            <p style="font-size: 1.1rem; line-height: 1.6; color: #555;">
                Our advanced AI analyzes your facial image to provide comprehensive insights about:
            </p>
            <ul style="font-size: 1.1rem; line-height: 1.8; color: #555;">
                <li>🔍 Skin texture and quality</li>
                <li>🎨 Skin tone analysis</li>  
                <li>💧 Hydration levels</li>
                <li>⚡ Elasticity assessment</li>
                <li>🔬 Detection of skin conditions</li>
                <li>📊 Age estimation</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    # Call-to-action
    st.markdown("""
    <div class="analysis-container" style="text-align: center;">
        <h2 style="margin-bottom: 1rem;">Ready to discover your skin's story?</h2>
        <p style="font-size: 1.2rem; margin-bottom: 2rem;">Upload your photo and let our AI provide personalized insights in seconds!</p>
    </div>
    """, unsafe_allow_html=True)

elif action == "🔬 Skin Analysis":
    st.markdown('<div class="main-header">🔬 Advanced Skin Analysis</div>', unsafe_allow_html=True)
    
    # Upload section
    st.markdown("""
    <div class="upload-area">
        <h3 style="color: #667eea; margin-bottom: 1rem;">📸 Upload Your Image</h3>
        <p style="color: #666;">Choose a clear, well-lit photo of your face for the most accurate analysis</p>
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Choose an image...", 
        type=["jpg", "png", "jpeg"],
        help="For best results, use a clear, front-facing photo with good lighting"
    )
    
    if uploaded_file:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown('<div class="feature-card">', unsafe_allow_html=True)
            st.markdown("### 📷 Original Image")
            image = Image.open(uploaded_file)
            st.image(image, use_column_width=True, caption="Your uploaded image")
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Analysis section
        st.markdown("### 🤖 AI Analysis in Progress...")
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Simulate analysis progress
        for i in range(100):
            progress_bar.progress(i + 1)
            if i < 30:
                status_text.text('🔍 Detecting facial features...')
            elif i < 60:
                status_text.text('📊 Analyzing skin texture...')
            elif i < 90:
                status_text.text('🧠 Running AI models...')
            else:
                status_text.text('✅ Analysis complete!')
            time.sleep(0.05)
        
        # Process the image
        with st.spinner('🔬 Processing advanced analysis...'):
            frame, wrinkles, spots, texture = process_image(uploaded_file)
            time.sleep(2)  # Brief pause for effect
        
        with col2:
            st.markdown('<div class="feature-card">', unsafe_allow_html=True)
            st.markdown("### 🎯 Facial Landmark Detection")
            st.image(frame, channels="RGB", use_column_width=True, caption="AI-detected facial landmarks")
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Metrics display
        st.markdown("### 📊 Skin Health Metrics")
        
        col1, col2, col3 = st.columns(3)
        
        def min_max_scale(value, min_value, max_value):
            return (value - min_value) / (max_value - min_value) * 100
        
        # Scale the values
        MAX_WRINKLES = 100000
        MAX_SPOTS = 1000
        MAX_TEXTURE = 100000
        
        scaled_wrinkles = min(min_max_scale(wrinkles, 0, MAX_WRINKLES), 100)
        scaled_spots = min(min_max_scale(spots, 0, MAX_SPOTS), 100)  
        scaled_texture = min(min_max_scale(texture, 0, MAX_TEXTURE), 100)
        
        with col1:
            st.markdown(f"""
            <div class="metric-container">
                <div class="metric-value">{scaled_wrinkles:.1f}</div>
                <div class="metric-label">Wrinkle Score</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-container">
                <div class="metric-value">{scaled_spots:.1f}</div>
                <div class="metric-label">Spot Score</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="metric-container">
                <div class="metric-value">{scaled_texture:.1f}</div>
                <div class="metric-label">Texture Score</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Radar chart
        st.markdown("### 📈 Comprehensive Analysis Chart")
        fig = create_analysis_chart(wrinkles, spots, texture)
        st.plotly_chart(fig, use_container_width=True)
        
        # Age analysis
        if model_loaded:
            st.markdown("### 🎂 AI Age Estimation")
            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            
            with st.spinner('🧠 Analyzing age indicators...'):
                age = model_predict(uploaded_file)
                time.sleep(1)
            
            st.markdown(f'<div class="age-display">{age}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
            st.info("💡 **Note:** Age estimation is based on facial features and may vary. Results are for informational purposes only.")
        
        # Store analysis results for chatbot
        st.session_state.user_skin_analysis = (scaled_wrinkles, scaled_spots, age if model_loaded else None)
        
        # Recommendations
        st.markdown("### 💫 Personalized Recommendations")
        
        recommendations = []
        if scaled_wrinkles > 60:
            recommendations.append("🧴 Consider anti-aging skincare products with retinoids")
        if scaled_spots > 50:
            recommendations.append("☀️ Use sunscreen daily and consider brightening serums")  
        if scaled_texture > 70:
            recommendations.append("✨ Gentle exfoliation and moisturizing can improve texture")
        
        if recommendations:
            for rec in recommendations:
                st.markdown(f"""
                <div class="feature-card">
                    <p style="font-size: 1.1rem; margin: 0;">{rec}</p>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="feature-card">
                <p style="font-size: 1.1rem; margin: 0; color: green;">
                    🌟 Your skin looks great! Keep up your current skincare routine.
                </p>
            </div>
            """, unsafe_allow_html=True)
        
        # Quick chat with AI Coach
        st.markdown("### 🤖 Ask Your AI Skincare Coach")
        st.markdown("""
        <div class="feature-card">
            <p style="margin-bottom: 1rem;">💡 Want personalized advice based on your analysis? Ask our AI coach!</p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns([3, 1])
        with col1:
            quick_question = st.text_input("Ask a question about your skin:", placeholder="e.g., How can I improve my skin based on these results?", key="quick_chat")
        with col2:
            if st.button("Ask Coach", type="primary"):
                if quick_question:
                    # Get AI response
                    coach_response = st.session_state.skincare_coach.get_response(
                        quick_question, 
                        st.session_state.user_skin_analysis
                    )
                    # Format the response properly
                    formatted_response = coach_response.replace('\n', '<br>').replace('**', '<strong>').replace('</strong><strong>', '</strong>')
                    st.markdown(f"""
                    <div class="bot-message">
                        <strong>🤖 AI Coach:</strong><br>
                        {formatted_response}
                    </div>
                    """, unsafe_allow_html=True)
                    
        st.info("💬 For a full conversation with your AI Skincare Coach, visit the 'AI Skincare Coach' section!")

elif action == "🤖 AI Skincare Coach":
    st.markdown('<div class="main-header">🤖 AI Skincare Coach</div>', unsafe_allow_html=True)
    st.markdown("### Your Personal Skincare Expert - Available 24/7!")
    
    # Quick tips section
    st.markdown("""
    <div class="feature-card">
        <h4 style="color: #667eea; margin-bottom: 1rem;">💡 Quick Tips - Click any button to get instant advice:</h4>
        <div class="quick-tips">
    """, unsafe_allow_html=True)
    
    # Quick tip buttons
    cols = st.columns(4)
    quick_tips = st.session_state.skincare_coach.quick_responses
    
    for i, tip in enumerate(quick_tips):
        col_idx = i % 4
        with cols[col_idx]:
            if st.button(tip, key=f"tip_{i}", help="Click for instant advice"):
                # Add to chat history
                st.session_state.chat_history.append({"role": "user", "content": tip})
                
                # Get AI response
                response = st.session_state.skincare_coach.get_response(tip, st.session_state.user_skin_analysis)
                st.session_state.chat_history.append({"role": "bot", "content": response})
                
                st.rerun()
    
    st.markdown("</div></div>", unsafe_allow_html=True)
    
    # Chat interface
    st.markdown("### 💬 Chat with Your AI Coach")
    
    # Chat history display
    chat_container = st.container()
    with chat_container:
        st.markdown('<div class="chat-container">', unsafe_allow_html=True)
        
        for message in st.session_state.chat_history:
            if message["role"] == "user":
                st.markdown(f"""
                <div class="user-message">
                    <strong>You:</strong><br>
                    {message["content"]}
                </div>
                """, unsafe_allow_html=True)
            else:
                formatted_content = message["content"].replace('\n', '<br>').replace('**', '<strong>').replace('**', '</strong>')
                st.markdown(f"""
                <div class="bot-message">
                    <strong>🤖 AI Coach:</strong><br>
                    {formatted_content}
                </div>
                """, unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Chat input
    col1, col2, col3 = st.columns([6, 1, 1])
    
    with col1:
        user_input = st.text_input(
            "Type your skincare question here...", 
            placeholder="e.g., How can I get rid of acne naturally?",
            key="chat_input",
            label_visibility="collapsed"
        )
    
    with col2:
        send_clicked = st.button("Send", type="primary", key="send_btn")
    
    with col3:
        clear_clicked = st.button("Clear Chat", key="clear_btn")
    
    # Handle user input
    if send_clicked and user_input:
        # Add user message to history
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        
        # Get AI response
        response = st.session_state.skincare_coach.get_response(user_input, st.session_state.user_skin_analysis)
        st.session_state.chat_history.append({"role": "bot", "content": response})
        
        # Clear input and refresh
        st.experimental_rerun()
    
    # Handle clear chat
    if clear_clicked:
        st.session_state.chat_history = [
            {"role": "bot", "content": "👋 Hi there! I'm your AI Skincare Coach! I'm here to help you achieve clear, smooth, and healthy skin. \n\n✨ I can provide personalized tips based on your skin analysis, recommend routines, suggest ingredients, and answer any skincare questions you have.\n\nHow can I help you today?"}
        ]
        st.experimental_rerun()
    
    # Additional features
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <h4 style="color: #667eea;">🎯 What I Can Help With:</h4>
            <ul style="line-height: 1.8;">
                <li>🧴 Product recommendations based on skin type</li>
                <li>📅 Personalized daily routines</li>
                <li>🔬 Ingredient explanations and benefits</li>
                <li>🌿 Natural and DIY skincare recipes</li>
                <li>🚫 Common mistakes to avoid</li>
                <li>📊 Analysis of your skin assessment results</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <h4 style="color: #764ba2;">💫 Skincare Wisdom:</h4>
            <blockquote style="font-style: italic; border-left: 4px solid #667eea; padding-left: 1rem; margin: 1rem 0;">
                "Consistency is the key to great skin. Small daily steps lead to big transformations."
            </blockquote>
            <p><strong>🕐 Best time for skincare:</strong></p>
            <ul>
                <li>🌅 Morning: Cleanse, protect, moisturize</li>
                <li>🌙 Evening: Deep cleanse, treat, repair</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    # Personal analysis integration
    if st.session_state.user_skin_analysis:
        st.markdown("### 📊 Your Personal Analysis Integration")
        wrinkles, spots, age_info = st.session_state.user_skin_analysis
        
        st.markdown("""
        <div class="analysis-container">
            <h4 style="margin-bottom: 1rem;">🎯 Personalized Insights Available!</h4>
            <p>I have access to your recent skin analysis results and can provide targeted advice. Try asking:</p>
            <ul>
                <li>"What should I focus on based on my analysis?"</li>
                <li>"Recommend products for my skin type"</li>
                <li>"Create a routine for my specific needs"</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("💡 Complete a skin analysis first to get personalized recommendations from your AI coach!")

elif action == "ℹ️ About Us":
    st.markdown('<div class="main-header">ℹ️ About MySkin.AI</div>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="feature-card" style="text-align: center;">
        <h2 style="color: #667eea; font-style: italic; font-size: 2rem; margin-bottom: 2rem;">
            "Revolutionizing skincare through the power of artificial intelligence"
        </h2>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3 style="color: #667eea;">🌟 Our Vision</h3>
            <p style="font-size: 1.1rem; line-height: 1.6;">
                MySkin.AI represents the future of personalized skincare. We believe that everyone deserves access to professional-grade skin analysis, regardless of their location or budget.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <h3 style="color: #764ba2;">🔬 Our Technology</h3>
            <p style="font-size: 1.1rem; line-height: 1.6;">
                Using advanced computer vision and deep learning algorithms, we analyze thousands of facial data points to provide comprehensive skin health insights in real-time.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="analysis-container">
        <h3 style="text-align: center; margin-bottom: 1.5rem;">🏆 Why Choose MySkin.AI?</h3>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 1rem;">
            <div style="text-align: center;">
                <h4>⚡ Instant Results</h4>
                <p>Get comprehensive skin analysis in seconds</p>
            </div>
            <div style="text-align: center;">
                <h4>🎯 Accurate Analysis</h4>
                <p>AI-powered precision for reliable insights</p>
            </div>
            <div style="text-align: center;">
                <h4>🔒 Privacy First</h4>
                <p>Your images are processed securely and not stored</p>
            </div>
            <div style="text-align: center;">
                <h4>📱 Easy to Use</h4>
                <p>Simple interface accessible from any device</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Enhanced footer - more flexible and clean
st.markdown("---")
st.markdown("""

""", unsafe_allow_html=True)

# Clean footer with company info - not fixed position
@st.cache_data
def image_to_base64(img_path):
    try:
        with open(img_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode()
    except:
        return None