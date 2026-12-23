
from flask import Flask, render_template, request, redirect, url_for, session
import joblib
import pandas as pd
import json
import os

app = Flask(__name__, template_folder="../templates")

# Secure session configuration
app.secret_key = os.environ.get("SECRET_KEY")

if not app.secret_key:
    raise RuntimeError(
        "SECRET_KEY environment variable is not configured."
    )

app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax"
)

# Load trained model
model = joblib.load("model.pkl")

# Load evaluation metrics
with open("metrics.json", "r", encoding="utf-8") as f:
    metrics = json.load(f)


# Feature names must match the training dataset
FEATURE_NAMES = [
    "Packet Loss Rate",
    "Latency (ms)",
    "Upload Throughput (Mbps)",
    "Download Throughput (Mbps)",
    "CPU Usage (%)",
    "Memory Usage (%)"
]


@app.route("/")
def home():
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        # Demo credentials
        if username.lower() == "fedgt" and password == "Secure@3":
            session.clear()
            session["user"] = username
            return redirect(url_for("index"))

        return render_template(
            "login.html",
            error="Invalid credentials"
        )

    return render_template("login.html")


@app.route("/index")
def index():
    if "user" not in session:
        return redirect(url_for("login"))

    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "user" not in session:
        return redirect(url_for("login"))

    try:
        # Read six input values
        data = [
            float(request.form[f"field_{i}"])
            for i in range(6)
        ]

        # Validate numerical inputs
        if not all(pd.notna(value) and value >= 0 for value in data):
            raise ValueError("Inputs must be valid non-negative numbers.")

        # Create DataFrame with training feature names
        input_df = pd.DataFrame(
            [data],
            columns=FEATURE_NAMES
        )

        # Generate prediction
        prediction = model.predict(input_df)[0]

        return render_template(
            "index.html",
            prediction=prediction,
            inputs=data
        )

    except (ValueError, KeyError):
        return render_template(
            "index.html",
            error="Invalid input. Please enter valid non-negative numbers."
        )

    except Exception:
        app.logger.exception("Prediction failed")

        return render_template(
            "index.html",
            error="Prediction failed. Please try again."
        )


@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect(url_for("login"))

    return render_template(
        "dashboard.html",
        metrics=metrics
    )


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
