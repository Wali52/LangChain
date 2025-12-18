from flask import Flask, render_template, request, jsonify
from brain import create_rag_chain
import os

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Shared chain variable
rag_chain = None

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    global rag_chain
    file = request.files['pdf']
    if file:
        path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(path)
        rag_chain = create_rag_chain(path)
        return jsonify({"status": "PDF Processed Successfully!"})

@app.route("/ask", methods=["POST"])
def ask():
    query = request.json.get("question")
    if rag_chain:
        response = rag_chain.invoke(query)
        return jsonify({"answer": response})
    return jsonify({"answer": "Please upload a PDF first!"})

if __name__ == "__main__":
    app.run(debug=True) 
    