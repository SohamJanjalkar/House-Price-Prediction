from flask import Flask, render_template, request
import pandas as pd
import joblib
import numpy as np

app = Flask(__name__)

# Load model (make sure it's saved using joblib)
model = joblib.load("house_price_model.pkl")  # replace with your path

# Optional: load a scaler if your model was trained on scaled data
# scaler = joblib.load("scaler.joblib")  

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        try:
            # Get form inputs
            city = request.form.get('city')
            bhk = int(request.form.get('bhk'))
            size_in_sqft = float(request.form.get('size_in_sqft'))
            bathrooms = int(request.form.get('bathrooms')) if request.form.get('bathrooms') else max(1, bhk)
            balconies = int(request.form.get('balconies')) if request.form.get('balconies') else max(0, bhk // 2)
            floor_no = int(request.form.get('floor_no')) if request.form.get('floor_no') else 0
            total_floors = int(request.form.get('total_floors')) if request.form.get('total_floors') else max(floor_no + 1, 1)

            # Create input dataframe
            input_df = pd.DataFrame([{
                'city': city,
                'bhk': bhk,
                'size_in_sqft': size_in_sqft,
                'bathrooms': bathrooms,
                'balconies': balconies,
                'floor_no': floor_no,
                'total_floors': total_floors
            }])

            # Optional: encode categorical variable if model expects it
            # If your model used one-hot encoding:
            # input_df = pd.get_dummies(input_df)
            # Ensure same columns as training

            # Optional: scale numeric features
            # input_df[['bhk','size_in_sqft','bathrooms','balconies','floor_no','total_floors']] = scaler.transform(input_df[['bhk','size_in_sqft','bathrooms','balconies','floor_no','total_floors']])

            # Predict
            prediction = model.predict(input_df)[0]

            # Round and return
            return render_template('predict.html', prediction=round(prediction, 2))
        except Exception as e:
            return render_template('predict.html', prediction=f"Error: {str(e)}")

    return render_template('predict.html', prediction=None)


if __name__ == "__main__":
    app.run(debug=True)
