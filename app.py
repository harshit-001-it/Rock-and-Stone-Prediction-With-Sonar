import os
import sys
import subprocess
import threading
import webbrowser
import time

# ==========================================
# 1. DEPENDENCY ORCHESTRATION
# ==========================================
def check_and_install_requirements():
    """Checks for required libraries for BOTH components and installs them if missing."""
    requirements = ['flask', 'joblib', 'numpy', 'scikit-learn', 'pandas', 'matplotlib']
    missing = []
    
    for lib in requirements:
        try:
            if lib == 'scikit-learn':
                __import__('sklearn')
            else:
                __import__(lib)
        except ImportError:
            missing.append(lib)
            
    if missing:
        print(f"Missing dependencies detected: {missing}")
        print("Attempting to install them automatically...")
        try:
            # Upgrade pip first
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
            # Install missing packages
            subprocess.check_call([sys.executable, "-m", "pip", "install"] + missing)
            print("Successfully installed dependencies.\n")
        except Exception as e:
            print(f"Error during installation: {e}")

# Run requirements check immediately
check_and_install_requirements()

# ==========================================
# 2. MODEL ORCHESTRATION
# ==========================================
from flask import Flask, render_template, request, jsonify, send_file
import joblib
import numpy as np
import pandas as pd
import io

# Import the trainer script directly
try:
    import Sonar_main
except ImportError:
    print("Error: Sonar_main.py not found in the project directory.")
    sys.exit(1)

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'best_model.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'scaler.pkl')

model = None
scaler = None

# Variable to store the last batch result for download
LAST_BATCH_RESULT = None

def ensure_model_exists():
    """Checks if model files exist; if not, triggers the training script."""
    global model, scaler
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        print("\n" + "="*50)
        print(" MODEL NOT FOUND! Starting automated training session...")
        print("="*50)
        try:
            # Run the main() function from Sonar_main.py
            Sonar_main.main()
            print("\n" + "="*50)
            print(" Automated training completed successfully.")
            print("="*50 + "\n")
        except Exception as e:
            print(f"CRITICAL ERROR during automated training: {e}")
            return False
    
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return True
    except Exception as e:
        print(f"Error loading model resources: {e}")
        return False

# ==========================================
# 3. BROWSER & SHUTDOWN ORCHESTRATION
# ==========================================
LAST_HEARTBEAT = time.time()

def open_browser():
    """Opens the local server in the default browser after a short delay."""
    time.sleep(1.5)
    url = "http://127.0.0.1:5000"
    print(f"\n>>> Launching Sonar Shield Web Interface at: {url}")
    webbrowser.open(url)

def monitor_heartbeat():
    """Shuts down the server if no heartbeat is received for 10 seconds."""
    global LAST_HEARTBEAT
    print(">>> Auto-shutdown monitor started (Heartbeat mode).")
    while True:
        time.sleep(2)
        if time.time() - LAST_HEARTBEAT > 10:
            print("\n" + "!"*50)
            print(" BROWSER CLOSED! Initiating automated server shutdown...")
            print("!"*50 + "\n")
            # Force exit the process
            os._exit(0)

# ==========================================
# 4. FLASK ROUTES
# ==========================================
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/heartbeat', methods=['POST'])
def heartbeat():
    global LAST_HEARTBEAT
    LAST_HEARTBEAT = time.time()
    return jsonify({'status': 'alive'})

@app.route('/predict', methods=['POST'])
def predict():
    # Update heartbeat on activity as well
    global LAST_HEARTBEAT
    LAST_HEARTBEAT = time.time()
    
    if model is None or scaler is None:
        if not ensure_model_exists():
            return jsonify({'error': 'Prediction failed: Model could not be loaded or trained.'}), 500
    
    try:
        data = request.json.get('features')
        if not data or len(data) != 60:
            return jsonify({'error': 'Invalid input. Expected 60 numerical features.'}), 400
        
        # Preprocess input
        features = np.array(data).reshape(1, -1)
        scaled_features = scaler.transform(features)
        
        # Predict
        prediction = model.predict(scaled_features)[0]
        
        # ROCK = 1, MINE = 0 (LabelEncoder alphabetical order)
        result = "ROCK" if prediction == 1 else "MINE"
        
        # Confidence score
        confidence = 0.0
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(scaled_features)[0]
            confidence = float(max(prob))
            
        return jsonify({
            'prediction': result,
            'confidence': confidence
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict_file', methods=['POST'])
def predict_file():
    global LAST_BATCH_RESULT, LAST_HEARTBEAT
    LAST_HEARTBEAT = time.time()

    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if not ensure_model_exists():
        return jsonify({'error': 'Model missing and training failed.'}), 500

    try:
        # Read the CSV
        df = pd.read_csv(file, header=None)
        
        # Ensure it has 60 feature columns (ignoring any existing label column if present)
        # We assume first 60 columns are features
        features = df.iloc[:, :60].values
        
        # Scale
        scaled_features = scaler.transform(features)
        
        # Predict
        predictions = model.predict(scaled_features)
        
        # Convert to Rock/Mine
        results = ["ROCK" if p == 1 else "MINE" for p in predictions]
        
        # Add to dataframe
        df['Prediction'] = results
        
        # Store for download
        LAST_BATCH_RESULT = df.to_csv(index=False)
        
        # Summary
        mine_count = results.count("MINE")
        rock_count = results.count("ROCK")
        
        return jsonify({
            'total': len(results),
            'mines': mine_count,
            'rocks': rock_count,
            'status': 'success'
        })

    except Exception as e:
        return jsonify({'error': f"Error processing file: {str(e)}"}), 500

@app.route('/download_results')
def download_results():
    global LAST_BATCH_RESULT
    if LAST_BATCH_RESULT is None:
        return "No results available", 404
    
    return send_file(
        io.BytesIO(LAST_BATCH_RESULT.encode()),
        mimetype='text/csv',
        as_attachment=True,
        download_name='sonar_predictions.csv'
    )

# ==========================================
# 5. MAIN ENTRY POINT
# ==========================================
if __name__ == '__main__':
    # Step 1: Ensure we have a trained model
    if ensure_model_exists():
        # Step 2: Prepare browser launch thread
        threading.Thread(target=open_browser, daemon=True).start()
        
        # Step 3: Prepare auto-shutdown monitor thread
        threading.Thread(target=monitor_heartbeat, daemon=True).start()
        
        # Step 4: Start the server
        print("\nStarting Sonar Detection Hub server...")
        # Note: debug=False prevents the browser from launching twice
        app.run(debug=False, port=5000, threaded=True)
    else:
        print("\nERROR: Could not initialize the machine learning model. App startup aborted.")
