
from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("model/spam_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")


@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    message = ""

    if request.method == "POST":

        message = request.form.get("message", "").strip()

        if message:

            # Convert message into numerical format
            transformed_message = vectorizer.transform([message])

            # Predict message
            prediction = model.predict(transformed_message)[0]

            if prediction == 1:
                result = "Spam"
            else:
                result = "Not Spam"

    return render_template(
        "index.html",
        result=result,
        message=message
    )


if __name__ == "__main__":
    app.run(debug=True)
