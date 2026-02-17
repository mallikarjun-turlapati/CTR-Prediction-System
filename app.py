from flask import Flask, request, render_template
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        age = int(request.form["age"])
        device_type = request.form["device_type"]
        ad_category = request.form["ad_category"]
        time_of_day = request.form["time_of_day"]
        previous_clicks = int(request.form["previous_clicks"])

        input_data = pd.DataFrame([{
            "age": age,
            "device_type": device_type,
            "ad_category": ad_category,
            "time_of_day": time_of_day,
            "previous_clicks": previous_clicks
        }])

        probability = model.predict_proba(input_data)[0][1]
        prediction = "Clicked" if probability > 0.5 else "Not Clicked"

        return render_template(
            "index.html",
            prediction_text=f"Prediction: {prediction}",
            probability_text=f"Click Probability: {round(float(probability), 4)}"
        )

    except Exception as e:
        return f"Error: {e}"

if __name__ == "__main__":
    app.run(debug=True)