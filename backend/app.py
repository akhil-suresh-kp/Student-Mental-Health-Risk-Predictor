import os
import joblib
import pandas as pd
from xgboost import XGBClassifier

from flask import Flask, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "../frontend/pages"),
    static_folder=os.path.join(BASE_DIR, "../frontend"),
    static_url_path = "/static"
)

# Load trained XGBoost model
model = XGBClassifier()

model.load_model(os.path.join(BASE_DIR, "xgb_model.json"))

# Load fitted scaler
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))

# Exact feature order used during model training
FEATURES = [
    'gender_Female',
    'gender_Male',
    'gender_Other',
    'academic_year_1',
    'academic_year_2',
    'academic_year_3',
    'academic_year_4',
    'study_hours_per_day',
    'exam_pressure',
    'academic_performance',
    'stress_level',
    'anxiety_score',
    'depression_score',
    'sleep_hours',
    'physical_activity',
    'social_support',
    'screen_time',
    'financial_stress',
    'family_expectation'
]

# Encoded target labels
RISK_MAPPING = {
    0: "High Risk",
    1: "Low Risk",
    2: "Medium Risk"
}


@app.route('/')
def home():
    return render_template('index.html')



@app.route('/predict', methods=['GET', 'POST'])
def predict():

    if request.method == 'GET':
        return render_template('predict.html')

    try:
        gender = request.form['gender']
        academic_year = request.form['academic_year']

        # One-hot encoded categorical features
        categorical_data = {
            'gender_Female': int(gender == 'Female'),
            'gender_Male': int(gender == 'Male'),
            'gender_Other': int(gender == 'Other'),

            'academic_year_1': int(academic_year == '1'),
            'academic_year_2': int(academic_year == '2'),
            'academic_year_3': int(academic_year == '3'),
            'academic_year_4': int(academic_year == '4')
        }

        categorical_df = pd.DataFrame([categorical_data])

        # Numerical features
        numerical_data = {
            'study_hours_per_day': float(request.form['study_hours_per_day']),
            'exam_pressure': float(request.form['exam_pressure']),
            'academic_performance': float(request.form['academic_performance']),
            'stress_level': float(request.form['stress_level']),
            'anxiety_score': float(request.form['anxiety_score']),
            'depression_score': float(request.form['depression_score']),
            'sleep_hours': float(request.form['sleep_hours']),
            'physical_activity': float(request.form['physical_activity']),
            'social_support': float(request.form['social_support']),
            'screen_time': float(request.form['screen_time']),
            'financial_stress': float(request.form['financial_stress']),
            'family_expectation': float(request.form['family_expectation'])
        }

        numerical_df = pd.DataFrame([numerical_data])

        # Apply the fitted StandardScaler
        scaled_values = scaler.transform(numerical_df)

        scaled_df = pd.DataFrame(
            scaled_values,
            columns=numerical_df.columns
        )

        # Combine categorical and scaled numerical features
        input_df = pd.concat(
            [categorical_df, scaled_df],
            axis=1
        )

        # Arrange features in training order
        input_df = input_df[FEATURES]

        # Predict
        prediction = int(model.predict(input_df)[0])

        RISK_MAPPING = {
            0: "High",
            1: "Low",
            2: "Medium"
        }

        risk_label = RISK_MAPPING[prediction]

        return render_template(
            'result.html',
            prediction=risk_label
        )

    except (ValueError, KeyError) as e:
        return f"Invalid input: {e}", 400



if __name__ == '__main__':
    app.run(debug=True)
