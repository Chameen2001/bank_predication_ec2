from flask import Flask, request, render_template
import joblib
import pandas as pd

# Initialize Flask app
application = Flask(__name__)

# Load trained model
model = joblib.load('bank_lr_model.pkl')

# Define the features expected by the model
numeric_features = ['age', 'balance', 'day', 'campaign', 'pdays', 'previous']
categorical_features = ['job', 'marital', 'education', 'default', 'housing', 'loan',
                        'contact', 'month', 'poutcome']

# Home route
@application.route('/')
def home():
    return render_template('index.html')

# Prediction route
@application.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect numeric inputs
        numeric_data = {feature: [float(request.form.get(feature, 0))] for feature in numeric_features}
        
        # Collect categorical inputs
        categorical_data = {feature: [request.form.get(feature, 'unknown')] for feature in categorical_features}
        
        # Merge into a single DataFrame
        input_df = pd.DataFrame({**numeric_data, **categorical_data})
        
        # Make prediction
        prediction = model.predict(input_df)[0]
        result = 'Yes' if prediction == 1 else 'No'
        
        return render_template('index.html', prediction_text=f'Client subscribed a term deposit? {result}')
    
    except Exception as e:
        return f"Error: {e}"

if __name__ == "__main__":
    application.run(host='0.0.0.0', port=5000, debug=True)

# from flask import Flask, request, render_template
# import joblib
# import pandas as pd

# # Initialize Flask app
# application = Flask(__name__)

# # Load trained model
# model = joblib.load('bank_lr_model.pkl')

# # All numeric and categorical features the model expects
# all_numeric_features = ['age', 'balance', 'day', 'campaign', 'pdays', 'previous']
# all_categorical_features = ['job', 'marital', 'education', 'default', 'housing', 'loan',
#                             'contact', 'month', 'poutcome']

# # Default values for missing features
# default_numeric_values = {'day': 15, 'campaign': 1, 'pdays': -1, 'previous': 0}  # example defaults
# default_categorical_values = {
#     'default': 'no', 'housing': 'no', 'loan': 'no',
#     'month': 'may', 'poutcome': 'unknown'
# }

# @application.route('/')
# def home():
#     return render_template('index.html')

# @application.route('/predict', methods=['POST'])
# def predict():
#     try:
#         # Get the 6 user inputs
#         input_data = {
#             'age': float(request.form.get('age', 0)),
#             'balance': float(request.form.get('balance', 0)),
#             'job': request.form.get('job', 'other'),
#             'marital': request.form.get('marital', 'single'),
#             'education': request.form.get('education', 'unknown'),
#             'contact': request.form.get('contact', 'unknown')
#         }

#         # Add missing numeric features with default values
#         for feature, value in default_numeric_values.items():
#             input_data[feature] = value

#         # Add missing categorical features with default values
#         for feature, value in default_categorical_values.items():
#             input_data[feature] = value

#         # Convert to DataFrame
#         input_df = pd.DataFrame([input_data])

#         # Make prediction
#         prediction = model.predict(input_df)[0]
#         result = 'Yes' if prediction == 1 else 'No'

#         return render_template('index.html', prediction_text=f'Client subscribed a term deposit? {result}')

#     except Exception as e:
#         return f"Error: {e}"

# if __name__ == "__main__":
#     application.run(host='0.0.0.0', port=5000, debug=True)

