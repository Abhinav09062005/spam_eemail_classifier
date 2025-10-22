from flask import Flask, request, jsonify, render_template
import pickle, traceback

app = Flask(__name__)

# Load trained model & vectorizer
try:
    model = pickle.load(open("model.pkl", "rb"))
    vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
except Exception as e:
    print("❌ Error loading model/vectorizer:", e)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()   # Expect JSON from frontend
        message = data.get("message", "")

        if not message.strip():
            return jsonify({"error": "Empty message"}), 400

        vect_message = vectorizer.transform([message])
        prediction = model.predict(vect_message)[0]
        result = "Spam" if prediction == 1 else "Not Spam"

        return jsonify({"prediction": result})
    except Exception as e:
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500

if __name__ == "__main__":
    app.run(debug=True)
