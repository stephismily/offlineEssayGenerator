from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline, GPT2Tokenizer, GPT2LMHeadModel
from fastapi.middleware.cors import CORSMiddleware

# Request model
class EssayRequest(BaseModel):
    title: str

# Create FastAPI app
app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load fine-tuned model and tokenizer
model_path = "./gpt2_finetuned"

tokenizer = GPT2Tokenizer.from_pretrained(model_path)
model = GPT2LMHeadModel.from_pretrained(model_path)

# Create text generation pipeline
generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
)

# Essay generation endpoint
@app.post("/generate")
async def generate_essay(request: EssayRequest):
    try:
        prompt = f"Title: {request.title}\nGive a nice essay\n"

        output = generator(
            prompt,
            max_length=500,
            num_return_sequences=1
        )

        generated_text = output[0]["generated_text"]

        # Remove the prompt from the generated output
        cleaned_text = generated_text.replace(prompt, "").strip()

        return {"essay": cleaned_text}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Root endpoint
@app.get("/")
def root():
    return {"message": "Essay Generator API is running!"}

# Run the application
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
