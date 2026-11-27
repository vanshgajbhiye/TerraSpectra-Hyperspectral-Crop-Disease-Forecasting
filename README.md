# 🌿 TerraSpectra – AI-Powered Crop Disease Detection & Forecasting

TerraSpectra is an AI-powered agricultural intelligence platform designed to detect potential crop diseases, analyze plant health, and estimate disease risks using Machine Learning, Deep Learning, and Hyperspectral Data Analysis.

The platform helps users analyze plant leaf images and hyperspectral data to identify possible diseases and understand crop health conditions.

🚀 Key Features

- Plant Disease Detection: Detects potential diseases from uploaded plant leaf images.
- AI-Based Image Classification: Uses a MobileNetV2 deep learning model for plant disease classification.
- Hyperspectral Data Analysis: Analyzes ".npy" hyperspectral data cubes using machine learning.
- Disease Risk Forecasting: Estimates crop disease risk using temperature, humidity, rainfall, and disease history.
- Confidence Score: Displays model prediction scores for detected disease classes.
- Crop Health Analysis: Provides insights into possible crop health conditions.
- Interactive Dashboard: User-friendly web interface for uploading data and viewing analysis results.
- Preventive Recommendations: Provides suggestions based on predicted disease and estimated risk.

🛠️ Technologies Used

Technology| Purpose
Python| Core programming
Flask| Web application backend
TensorFlow / Keras| Deep learning
MobileNetV2| Plant image classification
Scikit-learn| Machine learning
NumPy| Hyperspectral data processing
Pandas| Data handling
Joblib| Model loading
HTML & CSS| Frontend interface

🌱 Supported Crop Categories

- Potato
- Tomato

🔬 Analysis Modes

1. Plant Photo Detection

Upload a JPG, JPEG, PNG, or WEBP leaf image to get an AI-based disease prediction.

2. Hyperspectral Analysis

Upload a NumPy ".npy" hyperspectral data cube for spectral feature extraction, crop analysis, and disease risk estimation.

⚙️ Installation & Setup

1. Clone the repository:

git clone YOUR_GITHUB_REPOSITORY_URL

2. Open the project folder:

cd TerraSpectra

3. Create a virtual environment:

python -m venv .venv

4. Activate the environment (Windows):

.venv\Scripts\activate

5. Install dependencies:

pip install -r requirements.txt

6. Run the Flask application:

python app.py

7. Open in your browser:

http://127.0.0.1:5000/

📁 Project Modules

- "app.py" – Flask application and routing.
- "model.py" – Hyperspectral feature extraction.
- "forecasting.py" – Disease risk estimation and recommendations.
- "train.py" – Hyperspectral model training.
- "train_plant.py" – Plant image model training.
- "models/" – Trained model files and class labels.
- "templates/" – HTML pages.
- "static/" – CSS and uploaded plant images.
- "plant_dataset/" – Plant disease image dataset.

🎯 Project Objective

The main objective of TerraSpectra is to explore how Artificial Intelligence and Machine Learning can support early crop disease detection, crop health monitoring, and agricultural decision-making.

⚠️ Disclaimer

TerraSpectra is an academic prototype. Its predictions and confidence scores are not guaranteed disease diagnoses. The hyperspectral demonstration model uses synthetic demo spectra and requires validation with real labelled hyperspectral data before field use.

👨‍💻 Developed By

Vansh Gajbhiye

Artificial Intelligence | Machine Learning | Deep Learning | Data Science

---

⭐ If you find this project interesting, consider giving it a star!
