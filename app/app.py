"""
Web demo for the Fake News Detector.

Run:  python app/app.py   then open http://127.0.0.1:5000
API:  POST /api/predict  with JSON {"text": "..."}
"""
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from predict import predict  # noqa: E402

app = Flask(__name__)

EXAMPLES = [
    "The Reserve Bank of India said on Friday that inflation eased by 0.4 percent compared with last "
    "month, according to an official statement released in Mumbai.",
    "SHOCKING: banks will freeze all accounts from tomorrow! The mainstream media will never tell you "
    "this. Forward to everyone before it gets deleted!!!",
]


@app.route("/", methods=["GET", "POST"])
def index():
    text, result, error = "", None, None
    if request.method == "POST":
        text = request.form.get("text", "")
        try:
            result = predict(text)
        except ValueError as e:
            error = str(e)
    return render_template("index.html", text=text, result=result, error=error, examples=EXAMPLES)


@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True) or {}
    try:
        return jsonify(predict(data.get("text", "")))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=False, port=5000)
