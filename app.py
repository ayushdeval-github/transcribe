from flask import Flask, request, jsonify, render_template
import whisper
from transformers import pipeline
import os
os.environ["PATH"] += r";C:\Users\ayush\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.0.1-full_build\bin"
import tempfile

app = Flask(__name__)

# Load models once at startup
print("Loading Whisper model...")
whisper_model = whisper.load_model("base")

print("Loading sentiment pipeline...")
sentiment_pipeline = pipeline("sentiment-analysis")

ALLOWED_EXTENSIONS = {"mp3", "wav", "m4a", "ogg", "flac", "mp4", "webm"}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/transcribe", methods=["POST"])
def transcribe():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    file = request.files["audio"]

    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": f"File type not supported. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"}), 400

    # Save to a temp file and transcribe
    suffix = "." + file.filename.rsplit(".", 1)[1].lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        file.save(tmp.name)
        tmp_path = tmp.name

    try:
        # Transcribe
        result = whisper_model.transcribe(tmp_path)
        text = result["text"].strip()

        if not text:
            return jsonify({"error": "No speech detected in audio"}), 400

        # Sentiment analysis (truncate to 512 tokens max)
        truncated = text[:1000]
        sentiment_results = sentiment_pipeline(truncated)
        sentiment = sentiment_results[0]

        # Language detection
        language = result.get("language", "unknown")

        # Word count
        word_count = len(text.split())
        char_count = len(text)

        return jsonify({
            "success": True,
            "text": text,
            "language": language,
            "word_count": word_count,
            "char_count": char_count,
            "sentiment": {
                "label": sentiment["label"],
                "score": round(sentiment["score"] * 100, 2)
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    app.run(debug=True, port=5000)