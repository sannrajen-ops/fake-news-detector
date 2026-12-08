"""
app.py - Web demo for the Fake News Detector (Flask)
====================================================

Starts a small website on your computer where anyone can paste news text and
get a REAL / FAKE verdict, a confidence score, and the reasons.

Run:
    python app/app.py
Then open http://127.0.0.1:5000 in your browser.

It also offers an API for other software (e.g. a newsroom system):
    POST /api/predict   with JSON {"text": "..."}
    -> returns JSON {"label": "FAKE", "fake_probability": 0.9, ...}
"""
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

# Let Python find src/predict.py (it lives in the src folder next to app/)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from predict import predict  # noqa: E402

# Create the web application. Flask looks for HTML files in app/templates/
app = Flask(__name__)

# Two example texts that users can load with one click on the web page
EXAMPLES = [
    "The Reserve Bank of India said on Friday that inflation eased by 0.4 percent compared with last "
    "month, according to an official statement released in Mumbai.",
    "SHOCKING: banks will freeze all accounts from tomorrow! The mainstream media will never tell you "
    "this. Forward to everyone before it gets deleted!!!",
]


# ======================================================================
# FUNCTION: index()
# ----------------------------------------------------------------------
# The main web page.
#
# GET  -> show the empty form.
# POST -> the user clicked "Check this news": run the model and show the result.
# ======================================================================
@app.route("/", methods=["GET", "POST"])
def index():
    text, result, error = "", None, None
    if request.method == "POST":
        text = request.form.get("text", "")   # the text typed into the box
        try:
            result = predict(text)            # ask the AI model
        except ValueError as e:               # e.g. the box was empty
            error = str(e)
    # Fill the HTML template with the values and send it to the browser
    return render_template("index.html", text=text, result=result, error=error, examples=EXAMPLES)


# ======================================================================
# FUNCTION: api_predict()
# ----------------------------------------------------------------------
# JSON API so other programs can use the model.
#
# Returns status 200 with the result, or 400 if no text was sent.
# ======================================================================
@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True) or {}   # {} if the request had no valid JSON
    try:
        return jsonify(predict(data.get("text", "")))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400


# Start the web server only when this file is run directly
if __name__ == "__main__":
    app.run(debug=False, port=5000)
