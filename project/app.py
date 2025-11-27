import os
from flask import Flask, request, jsonify, render_template, flash, redirect, url_for
import time
import json
import google.generativeai as genai
from google.api_core.exceptions import ResourceExhausted
import cv2
import base64
import io
from PIL import Image
import mysql.connector
from datetime import datetime
from flask_mail import Mail, Message
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import torch
import torch.nn.functional as F

app = Flask(__name__)
app.secret_key = 'your_secret_key'

# Configure API key
genai.configure(api_key="AIzaSyD2WcFlkZMF5_OQQqcroB6T1QX4trru5g4")  # <-- Replace with your key

# MySQL Configuration
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': 'jeevan0430',
    'database': 'handwriting_gender_classification'
}

# Models
PREFERRED_MODEL = "models/gemini-2.5-flash"
FALLBACK_MODEL = "models/gemini-2.0-flash"

# -----------------------------
# CNN MODEL LOADING (Cross-Platform)
# -----------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
cnn_model_path = os.path.join(current_dir, "cnn_gender_model.h5")  # <-- Place cnn_gender_model.h5 in the same folder
if not os.path.exists(cnn_model_path):
    raise FileNotFoundError(f"CNN model not found at {cnn_model_path}. Please put the model here.")
CNN_MODEL = load_model(cnn_model_path)

# -----------------------------
# PYTORCH MODEL LOADING (Multi-Task ResNet)
# -----------------------------
PYTORCH_MODEL = None
PYTORCH_DEVICE = None
pytorch_gender_classes = []
pytorch_hand_classes = []
pytorch_age_classes = []
pytorch_transform = None

try:
    # Import from handW2 directory
    import sys
    handw2_path = os.path.join(current_dir, "handW2")
    if handw2_path not in sys.path:
        sys.path.insert(0, handw2_path)
    
    from train import HandwritingDataset, MultiTaskResNet, DATASET_DIR
    
    # Setup device
    PYTORCH_DEVICE = torch.device("cuda" if torch.cuda.is_available() else
                                  ("mps" if torch.backends.mps.is_available() else "cpu"))
    
    # Load dataset to get encoders
    print("Loading PyTorch dataset for encoders...")
    dataset = HandwritingDataset(DATASET_DIR)
    pytorch_gender_classes = list(dataset.gender_encoder.classes_)
    pytorch_hand_classes = list(dataset.hand_encoder.classes_)
    pytorch_age_classes = list(dataset.age_encoder.classes_)
    pytorch_transform = dataset.transform
    
    # Build and load model
    pytorch_model_path = os.path.join(handw2_path, "handwriting.pth")
    if os.path.exists(pytorch_model_path):
        PYTORCH_MODEL = MultiTaskResNet(
            num_gender=len(pytorch_gender_classes),
            num_hand=len(pytorch_hand_classes),
            num_age=len(pytorch_age_classes)
        )
        PYTORCH_MODEL = PYTORCH_MODEL.to(PYTORCH_DEVICE)
        
        state = torch.load(pytorch_model_path, map_location=PYTORCH_DEVICE)
        
        # Handle different save formats
        if isinstance(state, dict) and 'state_dict' in state:
            state = state['state_dict']
        
        # Remove 'module.' prefix if present
        new_state = {}
        for k, v in state.items():
            new_key = k.replace("module.", "")
            new_state[new_key] = v
        
        try:
            PYTORCH_MODEL.load_state_dict(new_state)
            PYTORCH_MODEL.eval()
            print(f"✅ PyTorch model loaded successfully on {PYTORCH_DEVICE}")
        except Exception as e:
            print(f"⚠️ Could not load PyTorch model state_dict: {e}")
            PYTORCH_MODEL = None
    else:
        print(f"⚠️ PyTorch model not found at {pytorch_model_path}")
        
except Exception as e:
    print(f"⚠️ PyTorch model loading failed: {e}")
    print("   Upload demo will not be available.")

# -----------------------------
# Database Initialization
# -----------------------------
def init_db():
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        cursor = conn.cursor()
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS analysis_results (
            id INT AUTO_INCREMENT PRIMARY KEY,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            cnn_gender VARCHAR(20),
            cnn_confidence FLOAT,
            gemini_gender VARCHAR(20),
            handedness VARCHAR(20),
            age_group VARCHAR(20),
            style_traits JSON,
            match_status VARCHAR(100)
        )
        """)
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS contact_messages (
            id INT AUTO_INCREMENT PRIMARY KEY,
            name VARCHAR(100) NOT NULL,
            email VARCHAR(100) NOT NULL,
            subject VARCHAR(200) NOT NULL,
            message TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """)
        conn.commit()
        print("✅ Database initialized successfully")
        return True
    except mysql.connector.Error as err:
        print(f"❌ Database error: {err}")
        return False
    finally:
        try:
            if 'conn' in locals() and conn.is_connected():
                cursor.close()
                conn.close()
        except:
            pass

init_db()

# -----------------------------
# Database Helpers
# -----------------------------
def save_to_database(data):
    try:
        # Add timeout to prevent hanging if DB is down
        conn = mysql.connector.connect(connection_timeout=2, **DB_CONFIG)
        cursor = conn.cursor()
        query = """
        INSERT INTO analysis_results 
        (cnn_gender, cnn_confidence, gemini_gender, handedness, age_group, style_traits, match_status) 
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        """
        traits_json = json.dumps(data.get('style_traits', {}))
        values = (
            data.get('cnn_gender', 'Unknown'),
            data.get('cnn_confidence', 0.0),
            data.get('gemini_gender', 'Unknown'),
            data.get('handedness', 'Unknown'),
            str(data.get('age_group', 'Unknown')),
            traits_json,
            data.get('match', '')
        )
        cursor.execute(query, values)
        conn.commit()
        return True
    except mysql.connector.Error as err:
        print(f"❌ Database save error (MySQL): {err}")
        return False
    except Exception as e:
        print(f"❌ Database save error (General): {e}")
        return False
    finally:
        try:
            if 'conn' in locals() and conn.is_connected():
                cursor.close()
                conn.close()
        except:
            pass

def save_contact_message(name, email, subject, message):
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        cursor = conn.cursor()
        query = "INSERT INTO contact_messages (name,email,subject,message) VALUES (%s,%s,%s,%s)"
        cursor.execute(query, (name, email, subject, message))
        conn.commit()
        return True
    except Exception as e:
        print(f"Contact save error: {e}")
        return False
    finally:
        try:
            if 'conn' in locals() and conn.is_connected():
                cursor.close()
                conn.close()
        except:
            pass

# -----------------------------
# Handwriting Analysis Functions
# -----------------------------
def clean_json_response(text):
    text = text.strip()
    if text.startswith("```"):
        parts = text.split("```")
        text = max((p for p in parts if p.strip()), key=len)
    if text.startswith("json"):
        text = text[len("json"):].strip()
    return text.strip()

AGE_TEXT_TO_INDEX = {
    "0-2": 0, "3-7": 1, "8-14": 2, "15-25": 3, "26-40": 4, "41-60": 5, "60+": 6
}
def age_text_to_index(age_text):
    a = str(age_text).lower()
    return AGE_TEXT_TO_INDEX.get(a, 4)

def predict_handwriting_features(image_bytes):
    model_name = PREFERRED_MODEL
    for attempt in range(2):
        try:
            model = genai.GenerativeModel(model_name)
            prompt = (
                "Analyze handwriting image and return JSON: gender, handedness, age_group, style_traits."
            )
            response = model.generate_content([prompt, {"mime_type":"image/jpeg","data":image_bytes}])
            raw_text = response.text
            clean_text = clean_json_response(raw_text)
            result = json.loads(clean_text)
            return {
                "gender": result.get("gender","Unknown").capitalize(),
                "handedness": result.get("handedness","Unknown"),
                "age_group": age_text_to_index(result.get("age_group","")),
                "style_traits": result.get("style_traits",{})
            }
        except Exception as e:
            print(f"Handwriting prediction error: {e}")
            model_name = FALLBACK_MODEL
            time.sleep(2)
    return {"gender":"Unknown","handedness":"Unknown","age_group":4,"style_traits":{}}

# -----------------------------
# CNN Prediction
# -----------------------------
def predict_with_cnn(image_bytes):
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((64,64))
        arr = image.img_to_array(img)
        arr = np.expand_dims(arr,axis=0)
        arr = preprocess_input(arr)
        pred = CNN_MODEL.predict(arr)[0][0]
        if pred > 0.5:
            return "Male", round(pred*100,2)
        return "Female", round((1-pred)*100,2)
    except:
        return "Unknown", 0.0

# -----------------------------
# Webcam Helpers
# -----------------------------
def capture_from_webcam():
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    cap.release()
    if ret:
        _, buffer = cv2.imencode('.jpg', frame)
        return buffer.tobytes()
    return None

def resize_image(image_bytes, max_size=1024):
    img = Image.open(io.BytesIO(image_bytes))
    width, height = img.size
    if max(width,height)>max_size:
        ratio = max_size/max(width,height)
        img = img.resize((int(width*ratio), int(height*ratio)), Image.LANCZOS)
    output = io.BytesIO()
    img.save(output, format='JPEG', quality=85)
    return output.getvalue()

# -----------------------------
# Flask Routes
# -----------------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/features')
def features():
    return render_template('features.html')

@app.route('/webcam')
def webcam():
    return render_template('webcam.html')

@app.route('/upload')
def upload():
    return render_template('upload.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/cnn-demo')
def cnn_demo():
    return render_template('cnn_demo.html')

@app.route('/capture', methods=['POST'])
def capture():
    image_bytes = capture_from_webcam()
    if image_bytes:
        image_b64 = base64.b64encode(image_bytes).decode('utf-8')
        return jsonify({"success":True,"image":image_b64})
    return jsonify({"success":False,"message":"Failed to capture"}),400

@app.route('/predict', methods=['POST'])
def predict_route():
    image_bytes = None
    if 'webcam_image' in request.form:
        header, encoded = request.form['webcam_image'].split(",",1)
        image_bytes = base64.b64decode(encoded)
    elif 'image' in request.files:
        image_bytes = resize_image(request.files['image'].read())
    if not image_bytes:
        return jsonify({"gender":"Unknown","handedness":"Unknown","age_group":4,"style_traits":"Unknown","error":"No image"}),400
    pred = predict_handwriting_features(image_bytes)
    traits = pred.get("style_traits", {})
    if isinstance(traits, dict):
        pred["style_traits"] = ", ".join(traits.values()) or "Unknown"
    elif isinstance(traits, list):
        pred["style_traits"] = ", ".join([str(t) for t in traits]) or "Unknown"
    else:
        pred["style_traits"] = str(traits)
    save_to_database(pred)
    return jsonify(pred)

@app.route('/predict-cnn', methods=['POST'])
def predict_cnn():
    if 'image' not in request.files:
        return jsonify({"error":"No image"}),400
    image_bytes = request.files['image'].read()
    cnn_gender, cnn_conf = predict_with_cnn(image_bytes)
    gemini_result = predict_handwriting_features(image_bytes)
    gemini_gender = gemini_result.get("gender","Unknown")
    match = f"Both models agree: {cnn_gender}" if cnn_gender==gemini_gender else f"CNN:{cnn_gender}, Gemini:{gemini_gender}"
    save_to_database({"cnn_gender":cnn_gender,"cnn_confidence":cnn_conf,"gemini_gender":gemini_gender,"match":match,**gemini_result})
    return jsonify({"cnn_gender":cnn_gender,"cnn_confidence":cnn_conf,"gemini_gender":gemini_gender,"match":match})

@app.route('/predict-pytorch', methods=['POST'])
def predict_pytorch():
    """PyTorch multi-task model prediction endpoint"""
    if PYTORCH_MODEL is None:
        return jsonify({"error": "PyTorch model not available"}), 503
    
    # Accept either 'file' or 'image' field name
    file_field = None
    if 'file' in request.files:
        file_field = request.files['file']
    elif 'image' in request.files:
        file_field = request.files['image']
    else:
        return jsonify({"error": "No file uploaded. Use 'file' or 'image' field"}), 400
    
    if file_field.filename == "":
        return jsonify({"error": "Empty filename"}), 400
    
    try:
        # Read and preprocess image
        img_bytes = file_field.read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        input_tensor = pytorch_transform(img).unsqueeze(0).to(PYTORCH_DEVICE)
        
        # Add delay for better user experience (shows loading animation)
        time.sleep(2)
        
        # Run prediction
        with torch.no_grad():
            outputs = PYTORCH_MODEL(input_tensor)
            if isinstance(outputs, (list, tuple)) and len(outputs) >= 3:
                pred_g_logits, pred_h_logits, pred_a_logits = outputs[0], outputs[1], outputs[2]
            else:
                return jsonify({"error": "Model output shape unexpected"}), 500
            
            # Get predictions
            g_idx = int(torch.argmax(pred_g_logits, dim=1).cpu().item())
            h_idx = int(torch.argmax(pred_h_logits, dim=1).cpu().item())
            a_idx = int(torch.argmax(pred_a_logits, dim=1).cpu().item())
            
            gender = pytorch_gender_classes[g_idx] if g_idx < len(pytorch_gender_classes) else str(g_idx)
            handedness = pytorch_hand_classes[h_idx] if h_idx < len(pytorch_hand_classes) else str(h_idx)
            age_group = pytorch_age_classes[a_idx] if a_idx < len(pytorch_age_classes) else str(a_idx)
            
            # Calculate confidence scores
            g_conf = float(F.softmax(pred_g_logits, dim=1)[0, g_idx].cpu().item()) * 100.0
            h_conf = float(F.softmax(pred_h_logits, dim=1)[0, h_idx].cpu().item()) * 100.0
            a_conf = float(F.softmax(pred_a_logits, dim=1)[0, a_idx].cpu().item()) * 100.0
        
        return jsonify({
            "gender": gender,
            "gender_confidence": round(g_conf, 2),
            "handedness": handedness,
            "handedness_confidence": round(h_conf, 2),
            "age_group": age_group,
            "age_confidence": round(a_conf, 2)
        }), 200
        
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

@app.route('/send-message', methods=['POST'])
def send_message():
    try:
        name = request.form.get('name')
        email = request.form.get('email')
        subject = request.form.get('subject')
        message = request.form.get('message')
        if not all([name,email,subject,message]):
            flash('All fields required','error')
            return redirect(url_for('contact'))
        save_contact_message(name,email,subject,message)
        flash('Message sent!','success')
    except Exception as e:
        flash(f'Error: {e}','error')
    return redirect(url_for('contact'))

if __name__=="__main__":
    app.run(debug=True,port=5021)