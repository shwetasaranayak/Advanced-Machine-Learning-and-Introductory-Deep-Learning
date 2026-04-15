from flask import Flask, request, redirect, render_template, session
import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)
app.secret_key = "secret123"

# ============================
# USER STORAGE
# ============================
users = {}

# ============================
# LOAD DATA
# ============================
data = pd.read_csv(r"C:\Users\klebb\OneDrive\Desktop\AI JOB IMPACT\ai_job_impact.csv")   # 🔁 change path
data = data.dropna()

print("Columns:", list(data.columns))  # DEBUG

# ============================
# ENCODE DATA
# ============================
label_encoders = {}

for col in data.columns:
    if data[col].dtype == 'object':
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col])
        label_encoders[col] = le

# ============================
# FEATURES & TARGET (FIXED)
# ============================
X = data[[
    "Age",
    "Gender",
    "Education_Level",
    "Industry",
    "Years_Experience",
    "AI_Adoption_Level",
    "Automation_Risk",
    "Upskilling_Required",
    "Salary_Before_AI",
    "Salary_After_AI",
    "Work_Hours_Per_Week",
    "Remote_Work",
    "Productivity_Change_%"
]]

y = data["Job_Status"]

# ============================
# MODEL
# ============================
model = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42)
model.fit(X, y)

# ============================
# ROUTES
# ============================

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        users[request.form["username"]] = request.form["password"]
        return redirect("/login")
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        u = request.form["username"]
        p = request.form["password"]

        if u in users and users[u] == p:
            session["user"] = u
            return redirect("/")
        else:
            return "Invalid login"
    return render_template("login.html")

@app.route("/", methods=["GET", "POST"])
def index():
    if "user" not in session:
        return redirect("/login")

    prediction = None

    if request.method == "POST":
        user_input = []

        for col in X.columns:
            val = request.form[col]

            if col in label_encoders:
                val = label_encoders[col].transform([val])[0]
            else:
                val = float(val)

            user_input.append(val)

        user_input = np.array(user_input).reshape(1, -1)
        pred = model.predict(user_input)

        if "Job_Status" in label_encoders:
            pred = label_encoders["Job_Status"].inverse_transform(pred)

        prediction = pred[0]

    return render_template("index.html", prediction=prediction, user=session["user"])

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect("/login")

# ============================
# RUN
# ============================
if __name__ == "__main__":
    app.run(debug=True)