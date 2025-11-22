# HandW2 Integration Guide

This document describes all code changes needed to integrate the handW2 PyTorch app into the main Flask application.

## Overview
The handW2 app (running on port 5050) has been integrated into the main app.py (port 5008) so everything runs on one server.

---

## 1. Changes to `app.py`

### A. Add PyTorch Imports (Lines 18-19)
Add these imports after the existing imports:

```python
import torch
import torch.nn.functional as F
```

### B. Add PyTorch Model Loading Section (After line 46, after CNN model loading)

Add this entire section:

```python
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
```

### C. Add /predict-pytorch Route (Before the send-message route)

Add this route:

```python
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
```

---

## 2. Changes to Template Files

### A. `templates/index.html`
**Find (around line 60-66):**
```html
<div class="nav-menu">
  <a href="/" class="nav-link active">Home</a>
  <!-- <a href="/features" class="nav-link">Features</a> -->
  <a href="/webcam" class="nav-link">Webcam Demo</a>
  <!-- <a href="/upload" class="nav-link">Upload Demo</a> -->
  <a href="/cnn-demo" class="nav-link">CNN Model</a>
</div>
```

**Replace with:**
```html
<div class="nav-menu">
  <a href="/" class="nav-link active">Home</a>
  <a href="/features" class="nav-link">Features</a>
  <a href="/webcam" class="nav-link">Webcam Demo</a>
  <a href="/upload" class="nav-link">Upload Demo</a>
  <a href="/cnn-demo" class="nav-link">CNN Model</a>
</div>
```

### B. `templates/webcam.html`
**Find (around line 41-47):**
```html
<div class="nav-menu">
  <a href="/" class="nav-link">Home</a>
  <!-- <a href="/features" class="nav-link">Features</a> -->
  <a href="/webcam" class="nav-link active">Webcam Demo</a>
  <!-- <a href="/upload" class="nav-link">Upload Demo</a> -->
  <a href="/cnn-demo" class="nav-link">Camera upload Demo</a>
</div>
```

**Replace with:**
```html
<div class="nav-menu">
  <a href="/" class="nav-link">Home</a>
  <a href="/features" class="nav-link">Features</a>
  <a href="/webcam" class="nav-link active">Webcam Demo</a>
  <a href="/upload" class="nav-link">Upload Demo</a>
  <a href="/cnn-demo" class="nav-link">Camera Upload Demo</a>
</div>
```

### C. `templates/upload.html`

**Navigation (around line 35-47):** Should already be correct, but verify:
```html
<div class="nav-menu">
  <a href="/" class="nav-link">Home</a>
  <a href="/features" class="nav-link">Features</a>
  <a href="/webcam" class="nav-link">Webcam Demo</a>
  <a href="/upload" class="nav-link active">Upload Demo</a>
  <a href="/cnn-demo" class="nav-link">Camera Upload Demo</a>
</div>
```

**JavaScript (around line 265-285):** Should use `/predict-pytorch`:
```javascript
const formData = new FormData();
formData.append("file", fileInput.files[0]);

try {
  const response = await fetch("/predict-pytorch", {
    method: "POST",
    body: formData,
  });

  const data = await response.json();

  if (response.ok) {
    document.getElementById("genderResult").textContent =
      data.gender || "Unknown";
    document.getElementById("handednessResult").textContent =
      data.handedness || "Unknown";
    document.getElementById("ageGroupResult").textContent =
      data.age_group || "Unknown";

    // Display formatted confidence scores
    const confs = [
      data.gender_confidence ? `Gender: ${data.gender_confidence}%` : "",
      data.handedness_confidence ? `Hand: ${data.handedness_confidence}%` : "",
      data.age_confidence ? `Age: ${data.age_confidence}%` : ""
    ].filter(Boolean).join(" • ");
    document.getElementById("styleTraits").textContent = confs || "Unknown";
  }
}
```

### D. `templates/features.html`
**Find (around line 63-70):**
```html
<div class="nav-menu">
  <a href="/" class="nav-link">Home</a>
  <a href="/features" class="nav-link active">Features</a>
  <a href="/webcam" class="nav-link">Webcam Demo</a>
  <a href="/upload" class="nav-link">Upload Demo</a>
  <a href="/cnn-demo" class="nav-link">Camera Upload Demo</a>
</div>
```
Should already be correct.

### E. `templates/cnn_demo.html`
**Find (around line 625-632):**
```html
<nav class="nav-links" aria-label="Main navigation">
  <a href="/">Home</a>
  <a href="/features">Features</a>
  <a href="/webcam">Webcam Demo</a>
  <a href="/upload">Upload Demo</a>
  <a class="active" href="/cnn-demo">Camera Upload Demo</a>
</nav>
```
Should already be correct.

---

## 3. Summary of Changes

### Files Modified:
1. **`app.py`**
   - Added PyTorch imports
   - Added PyTorch model loading code (67 lines)
   - Added `/predict-pytorch` route (60 lines)
   - Added 2-second delay for better UX

2. **`templates/index.html`**
   - Uncommented Features and Upload Demo links

3. **`templates/webcam.html`**
   - Uncommented Features and Upload Demo links
   - Fixed capitalization

4. **`templates/upload.html`**
   - Already configured correctly with `/predict-pytorch`

5. **`templates/features.html`**
   - Already configured correctly

6. **`templates/cnn_demo.html`**
   - Already configured correctly

### What This Achieves:
- ✅ Single server on port 5008 (no need for port 5050)
- ✅ PyTorch model integrated with proper error handling
- ✅ All navigation links work seamlessly
- ✅ Upload Demo uses PyTorch multi-task model
- ✅ Confidence scores displayed for all predictions
- ✅ 2-second delay for better user feedback

### Testing:
1. Start server: `python app.py`
2. Visit: http://127.0.0.1:5008
3. Navigate to Upload Demo
4. Upload a handwriting image
5. See results with confidence scores

---

## Quick Apply Checklist

If you need to reapply these changes:

- [ ] Add PyTorch imports to app.py (lines 18-19)
- [ ] Add PyTorch model loading section to app.py (after line 46)
- [ ] Add /predict-pytorch route to app.py (before send-message route)
- [ ] Uncomment navigation links in index.html
- [ ] Uncomment navigation links in webcam.html
- [ ] Verify upload.html uses /predict-pytorch endpoint
- [ ] Test the application

---

**Created:** 2025-11-22  
**Last Updated:** 2025-11-22
