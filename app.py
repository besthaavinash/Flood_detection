from flask import Flask, request, render_template, jsonify
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load the trained model
MODEL_PATH = "src/model/xgboost_model.joblib"
model = None

if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    print(f"Warning: Model not found at {MODEL_PATH}. Please run train.py.")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({"error": "Model not loaded. Train the model first."}), 500
        
    try:
        # Extract features from form data
        annual_rainfall = float(request.form['annual_rainfall'])
        cloud_visibility = float(request.form['cloud_visibility'])
        seasonal_rainfall_patterns = float(request.form['seasonal_rainfall_patterns'])
        
        # Create a DataFrame for the model
        input_data = pd.DataFrame([[annual_rainfall, cloud_visibility, seasonal_rainfall_patterns]],
                                  columns=['annual_rainfall', 'cloud_visibility', 'seasonal_rainfall_patterns'])
        
        # Predict flood probability
        probability = model.predict_proba(input_data)[0][1]
        prediction = model.predict(input_data)[0]
        
        risk_level = "High Risk" if prediction == 1 else "Low Risk"
        prob_percent = round(probability * 100, 2)
        
        return jsonify({
            "risk_level": risk_level,
            "probability": f"{prob_percent}%",
            "prediction_code": int(prediction)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True, port=5000)
