import os
import uuid
import json
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

from rag_engine import RAGEngine

load_dotenv()

app = Flask(__name__, static_folder="static")
CORS(app)

UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {"pdf"}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

rag_engine = RAGEngine()
sessions = {}  # session_id -> {"filename": str, "chat_history": list}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/upload", methods=["POST"])
def upload_pdf():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"error": "Invalid file. Upload a PDF."}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    try:
        chunk_count = rag_engine.load_pdf(filepath)
        session_id = str(uuid.uuid4())
        sessions[session_id] = {
            "filename": filename,
            "chat_history": []
        }
        return jsonify({
            "session_id": session_id,
            "filename": filename,
            "chunks": chunk_count,
            "message": f"PDF loaded successfully with {chunk_count} chunks indexed."
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/ask", methods=["POST"])
def ask_question():
    data = request.get_json()
    session_id = data.get("session_id")
    question = data.get("question", "").strip()

    if not session_id or session_id not in sessions:
        return jsonify({"error": "Invalid session. Please upload a PDF first."}), 400
    if not question:
        return jsonify({"error": "Question cannot be empty."}), 400

    session = sessions[session_id]

    try:
        result = rag_engine.answer(question, session["chat_history"])
        session["chat_history"].append({"q": question, "a": result["answer"]})

        return jsonify({
            "answer": result["answer"],
            "sources": result["sources"],
            "session_id": session_id
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/history/<session_id>", methods=["GET"])
def get_history(session_id):
    if session_id not in sessions:
        return jsonify({"error": "Session not found"}), 404
    return jsonify({"history": sessions[session_id]["chat_history"]})


@app.route("/api/clear/<session_id>", methods=["POST"])
def clear_history(session_id):
    if session_id in sessions:
        sessions[session_id]["chat_history"] = []
    return jsonify({"message": "Chat history cleared."})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
