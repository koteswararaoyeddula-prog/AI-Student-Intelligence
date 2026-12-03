AI Student Intelligence

An academic machine learning application for student performance prediction, academic risk analysis, and personalized learning recommendations.

Live Demo

Live Website: https://ai-student-intelligence-yx5k.onrender.com

Features

- Student performance prediction
- Academic risk classification
- Personalized learning recommendations
- Machine learning model training
- REST API integration
- Responsive web dashboard
- Student academic analysis

Technologies

- Python 3.12
- Flask
- NumPy
- Pandas
- Scikit-learn
- HTML5
- CSS3
- JavaScript

Installation

1. Clone Repository

git clone https://github.com/koteswararaoyeddula-prog/AI-Student-Intelligence.git
cd AI-Student-Intelligence

2. Create Virtual Environment

py -3.12 -m venv venv

3. Activate Environment (Windows)

venv\Scripts\activate

4. Install Dependencies

python -m pip install -r requirements.txt

5. Train the Machine Learning Model

python train_model.py

6. Start Application

python app.py

7. Open Browser

https://ai-student-intelligence-yx5k.onrender.com

REST API

Predict Student Performance

"POST /api/predict"

Health Check

"GET /health"

Dataset

This demonstration uses synthetic student data for model development and evaluation.

It is not trained on verified real-world student records.

Model Evaluation

- Mean Absolute Error (MAE): 4.35
- R² Score: 0.865

These results apply to the project's demonstration dataset and do not establish real-world predictive accuracy.

Research Limitations

Predictions are experimental estimates, not guaranteed academic outcomes.

Real-world deployment requires:

- Validated datasets
- Bias and fairness testing
- Student data privacy safeguards
- Further model evaluation

Deployment

Hosted using Render.

Live URL: https://ai-student-intelligence-yx5k.onrender.com

License

MIT License
