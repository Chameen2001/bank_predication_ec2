from flask import Flask, request, render_template
import joblib
import pandas as pd

application = Flask(__name__)

# Load trained model
model = joblib.load('bank_lr_model.pkl')

# Features required from user
user_features = ['age', 'job', 'marital', 'education', 'default', 'housing', 'loan']

# Other features filled with defaults (mean/typical values)
default_features = {
    'campaign': 1,
    'pdays': 999,
    'previous': 0,
    'emp.var.rate': 1.1,
    'cons.price.idx': 93.575,
    'cons.conf.idx': -42.0,
    'euribor3m': 4.86,
    'nr.employed': 5191
}

@application.route('/')
def home():
    return render_template('index.html')

@application.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect user input
        data = {feature: [request.form.get(feature)] for feature in user_features}
        
        # Convert numeric fields to float
        data['age'] = [float(data['age'][0])]
        
        # Fill defaults for remaining features
        for key, value in default_features.items():
            data[key] = [value]
        
        # Convert to DataFrame
        input_df = pd.DataFrame(data)
        
        # Predict
        prediction = model.predict(input_df)[0]
        result = 'Yes' if prediction == 1 else 'No'
        
        return render_template('index.html', prediction_text=f'Client subscribed a term deposit? {result}')
    
    except Exception as e:
        return f"Error: {e}"

if __name__ == "__main__":
    application.run(host='0.0.0.0', port=5000, debug=True)
