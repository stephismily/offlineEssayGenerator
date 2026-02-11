from flask import Flask, render_template, request, jsonify
from transformers import pipeline
from transformers import GPT2Tokenizer, GPT2LMHeadModel

# Load the tokenizer
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

# Load the model
model = GPT2LMHeadModel.from_pretrained("gpt2")

app = Flask(__name__)

# Load the text generation model
generator = pipeline("text-generation", tokenizer=tokenizer, model=model)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/generate", methods=["POST"])
def generate():
    data = request.json
    prompt = data.get("prompt", "")
    
    if not prompt:
        return jsonify({"error": "No prompt provided"}), 400

    # Generate text
    response = generator(prompt, max_length=500, do_sample=True, temperature=0.7)
    
    return jsonify({"essay": response[0]["generated_text"]})

if __name__ == "__main__":
    app.run(debug=True)
