# app.py
import io
import os
from PIL import Image
from flask import Flask, render_template, request, jsonify
import torch

# Import your training dataset & model definitions (from the train.py you shared)
# train.py must define: HandwritingDataset, MultiTaskResNet, DATASET_DIR
from train import HandwritingDataset, MultiTaskResNet, DATASET_DIR

# ----- CONFIG -----
MODEL_PATH = "handwriting.pth"     # your trained multi-task model
DEVICE = torch.device("cuda" if torch.cuda.is_available() else
                      ("mps" if torch.backends.mps.is_available() else "cpu"))
# ------------------

app = Flask(__name__, static_folder="static", template_folder="templates")

# Load dataset (to access encoders & transform)
print("Loading dataset to get encoders and transform...")
dataset = HandwritingDataset(DATASET_DIR)
gender_classes = list(dataset.gender_encoder.classes_)
hand_classes = list(dataset.hand_encoder.classes_)
age_classes = list(dataset.age_encoder.classes_)
transform = dataset.transform


# Build model skeleton using sizes from dataset encoders
model = MultiTaskResNet(
    num_gender=len(gender_classes),
    num_hand=len(hand_classes),
    num_age=len(age_classes)
)

model = model.to(DEVICE)

# Load weights (handles state_dict or full-model save)
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file '{MODEL_PATH}' not found. Put handwriting.pth next to app.py")

state = torch.load(MODEL_PATH, map_location=DEVICE)

if isinstance(state, dict) and any(k.startswith("fc_gender") or k.startswith("fc_hand") or k.startswith("fc_age") or k.startswith("model.") for k in state.keys()):
    # saved a state_dict-like object
    # if user saved {'state_dict': ...} handle that
    if 'state_dict' in state and isinstance(state['state_dict'], dict):
        state = state['state_dict']

    # remove 'module.' prefix if present
    new_state = {}
    for k, v in state.items():
        new_key = k.replace("module.", "")
        new_state[new_key] = v
    try:
        model.load_state_dict(new_state)
        print("Loaded state_dict into model.")
    except Exception as e:
        print("Failed to load_state_dict, trying to load entire object. Error:", e)
        model = state if hasattr(state, 'eval') else model
else:
    # maybe file was a full model object
    try:
        model = state
        model.to(DEVICE)
        print("Loaded full model object.")
    except Exception as e:
        # fallback: if state is OrderedDict (rare case), attempt to load_state_dict
        try:
            model.load_state_dict(state)
            print("Loaded fallback state into model.")
        except Exception as e2:
            raise RuntimeError("Could not load model file. Inspect handwriting.pth") from e2

model.eval()
print("Model loaded and set to eval() on device:", DEVICE)

# Helper: prepare image to model input using same transform as training
def prepare_image_file(file_bytes):
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(DEVICE)  # 1 x C x H x W
    return tensor

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Accept either form field "file" or "image" (some frontends used both)
    file_field = None
    if "file" in request.files:
        file_field = request.files["file"]
    elif "image" in request.files:
        file_field = request.files["image"]
    else:
        return jsonify({"error": "No file uploaded. Use form field name 'file'."}), 400

    if file_field.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    # Read bytes and preprocess
    try:
        img_bytes = file_field.read()
        input_tensor = prepare_image_file(img_bytes)
    except Exception as e:
        return jsonify({"error": f"Image preprocessing failed: {str(e)}"}), 400

    # Run prediction
    with torch.no_grad():
        outputs = model(input_tensor)
        # model returns tuple: (pred_gender_logits, pred_hand_logits, pred_age_logits)
        if isinstance(outputs, (list, tuple)) and len(outputs) >= 3:
            pred_g_logits, pred_h_logits, pred_a_logits = outputs[0], outputs[1], outputs[2]
        else:
            return jsonify({"error": "Model output shape unexpected. Expected 3 outputs (gender, hand, age)."}), 500

        # Convert logits to probabilities and classes
        g_idx = int(torch.argmax(pred_g_logits, dim=1).cpu().item())
        h_idx = int(torch.argmax(pred_h_logits, dim=1).cpu().item())
        a_idx = int(torch.argmax(pred_a_logits, dim=1).cpu().item())

        gender = gender_classes[g_idx] if g_idx < len(gender_classes) else str(g_idx)
        handedness = hand_classes[h_idx] if h_idx < len(hand_classes) else str(h_idx)
        age_group = age_classes[a_idx] if a_idx < len(age_classes) else str(a_idx)

        # Also include confidence percentages
        try:
            import torch.nn.functional as F
            g_conf = float(F.softmax(pred_g_logits, dim=1)[0, g_idx].cpu().item()) * 100.0
            h_conf = float(F.softmax(pred_h_logits, dim=1)[0, h_idx].cpu().item()) * 100.0
            a_conf = float(F.softmax(pred_a_logits, dim=1)[0, a_idx].cpu().item()) * 100.0
        except Exception:
            g_conf = h_conf = a_conf = None

    return jsonify({
        "gender": gender,
        "gender_confidence": None if g_conf is None else round(g_conf, 2),
        "handedness": handedness,
        "handedness_confidence": None if h_conf is None else round(h_conf, 2),
        "age_group": age_group,
        "age_confidence": None if a_conf is None else round(a_conf, 2)
    }), 200

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5050))
    app.run(host="0.0.0.0", port=port, debug=True)