from flask import Flask, request, render_template
import joblib
import numpy as np

app = Flask(__name__)

# Load the model and scaler
model = joblib.load('loan_model.joblib')
scaler = joblib.load('scaler.joblib')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get values from the form
    features = [
        float(request.form['ApplicantIncome']),
        float(request.form['CoapplicantIncome']),
        float(request.form['LoanAmount']),
        float(request.form['Loan_Amount_Term']),
        float(request.form['Credit_History']),
        int(request.form['Married']),
        int(request.form['Self_Employed']),
        int(request.form['Education']),
        int(request.form['Dependents'])
    ]
    
    # Transform features
    features = np.array(features).reshape(1, -1)
    features = scaler.transform(features)
    
    # Make prediction
    prediction = model.predict(features)[0]
    
    result = "Approved" if prediction == 1 else "Not Approved"
    
    return render_template('index.html', prediction=result)

if __name__ == '__main__':
    app.run(debug=True)