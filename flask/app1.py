from flask import Flask, render_template, request
import pandas as pd
import pickle
import numpy as np
import sqlite3
import yagmail
import os

app = Flask(__name__)

# 1. BULLETPROOF PATH SETUP
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, 'loan_model.pkl')

print(f" Looking for 'loan_model.pkl' at: {model_path}")

# Load your trained machine learning model safely with crash prevention
try:
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    print(" Success! 'loan_model.pkl' loaded perfectly.")
except FileNotFoundError:
    print(f" Error: Could not find 'loan_model.pkl' at {model_path}")
    print(" Action: If it's in a subfolder like 'dataset', move 'loan_model.pkl' right next to app1.py!")
    model = None

# Auto-initialize database tracking tables (Runs on startup)
def init_db():
    conn = sqlite3.connect('loans.db')
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS new_loan_applications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            applicant_name TEXT,
            user_email TEXT,
            income REAL,
            credit_score INTEGER,
            loan_amount REAL,
            years_employed INTEGER,
            points REAL,
            prediction_result TEXT,
            reason_text TEXT
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# Reason generator calibrated strictly with attribute fallback safety
def get_decision_reason(prediction, income, credit_score, loan_amount, years_employed, points):
    # Safe backup fallback array for feature importances
    importances = [0.2, 0.2, 0.2, 0.2, 0.2]
    try:
        if model is not None and hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
    except Exception:
        pass
    
    if prediction == 0:  # REJECTED REASONS
        reasons = []
        if credit_score < 550:
            reasons.append((importances[1], "a low credit score profile"))
        if income < loan_amount:
            reasons.append((importances[0], "the requested loan amount being too high relative to your annual income"))
        if years_employed < 5:
            reasons.append((importances[3], "insufficient years of continuous employment history"))
        if points < 50:
            reasons.append((importances[4], "Your application did not met the minimum  eligiblity points"))
        
        if not reasons:
            return "The calculated risk thresholds of our predictive classification model."
        
        reasons.sort(reverse=True, key=lambda x: x[0])
        return f"primarily due to {reasons[0][1]}."
        
    else:  # APPROVED REASONS
        reasons = []
        if credit_score >= 650:
            reasons.append((importances[1], "a strong and healthy credit rating"))
        if income >= (loan_amount * 2):
            reasons.append((importances[0], "an excellent income-to-loan safety ratio"))
        if years_employed >= 10:
            reasons.append((importances[3], "an extensive, stable employment history"))
        if points >= 55:
            reasons.append((importances[4], "Your application met the minimum eligiblity points"))
            
        if not reasons:
            return "balanced positive indicators across all evaluation categories."
            
        reasons.sort(reverse=True, key=lambda x: x[0])
        return f"supported primarily by {reasons[0][1]}."

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/input')
def input_page():
    return render_template('input.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if model is None:
            return render_template('output.html', prediction_text="Error: Model file missing on server.", alert_class="warning")

        # 1. Grab matching data inputs from the frontend form fields
        user_email = request.form['UserEmail']
        applicant_name = request.form['name']
        income = float(request.form['income'])
        credit_score = int(request.form['credit_score'])
        loan_amount = float(request.form['loan_amount'])
        years_employed = int(request.form['years_employed'])
        points = float(request.form['points'])

        # 2. Package inputs inside a pandas DataFrame with precise matching CSV feature names
        input_data = pd.DataFrame([{
            'income': income,
            'credit_score': credit_score,
            'loan_amount': loan_amount,
            'years_employed': years_employed,
            'points': points
        }])

        # 3. Predict using the updated DataFrame format
        prediction = model.predict(input_data)[0]
        
        # Generate the explanation reasoning profile on the fly
        reason_text = get_decision_reason(prediction, income, credit_score, loan_amount, years_employed, points)
        
        if prediction == 1:
            result_text = f"Congratulations {applicant_name}! Your Loan is Approved."
            alert_class = "success"
        else:
            result_text = f"Sorry {applicant_name}, your Loan application has been Denied."
            alert_class = "danger"

        # 4. DATABASE LOGGING
        conn = sqlite3.connect('loans.db')
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO new_loan_applications (
                applicant_name, user_email, income, credit_score, loan_amount, 
                years_employed, points, prediction_result, reason_text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (applicant_name, user_email, income, credit_score, loan_amount, 
              years_employed, points, result_text, reason_text))
        conn.commit()
        conn.close()

        # 5. DYNAMIC EMAIL DISPATCH
        try:
            # Using keyword arguments explicitly to avoid positional argument issues
            yag = yagmail.SMTP(user="ruthika2596@gmail.com", password="nbhadfdbhhqhdnsf")
            
            email_subject = f"Smart Lender Application Status Update for {applicant_name}"
            email_body = f"""
            Hi {applicant_name},
            
            Thank you for applying with Smart Lender. Our AI engine has finished processing your details.
            
            Here is your personalized loan profile assessment summary:
            
            Status: {result_text} 
            
            Reasoning Profile: This decision was reached {reason_text}
            
            Requested Capital: ₹{loan_amount:,}
            
            Thank you for utilizing our automated processing channels.
            
            Best regards,
            The Smart Lender!
            """
            
            yag.send(to=user_email, subject=email_subject, contents=email_body)
            print(f" Automated confirmation email successfully sent to: {user_email}")
            
        except Exception as mail_err:
            print(f" Email server dispatch skipped or credentials missing: {mail_err}")

        # Pass variables into the UI template environment
        return render_template('output.html', prediction_text=result_text, reason_text=reason_text, alert_class=alert_class)

    except Exception as e:
        return render_template('output.html', prediction_text="Data processing layout failure: " + str(e), alert_class="warning")

if __name__ == '__main__':
    app.run(debug=True)