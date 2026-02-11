from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel
from transformers import pipeline, GPT2Tokenizer, GPT2LMHeadModel
import torch
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine, Column, String
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session

# Database configuration
DATABASE_URL = "mysql+pymysql://root:Smilyoracle%4019@localhost/essay_genenrator"


engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

# Define the credentials table
class Credentials(Base):
    __tablename__ = "credentials"
    first_name = Column(String(50), nullable=False)
    last_name = Column(String(50), nullable=False)
    email = Column(String(50), primary_key=True)
    password = Column(String(50), nullable=False)

# Create the table if it doesn't exist
Base.metadata.create_all(bind=engine)

# Pydantic models for request validation
class SignUpRequest(BaseModel):
    first_name: str
    last_name: str
    email: str
    password: str
    confirm_password: str

class LoginRequest(BaseModel):
    email: str
    password: str

class EssayRequest(BaseModel):
    title: str

# FastAPI app
app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],  
    allow_headers=["*"],  
)

# Dependency to get the database session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Ensure GPU usage


# Load fine-tuned model and tokenizer
model_path = "./gpt2_finetuned"
tokenizer = GPT2Tokenizer.from_pretrained(model_path)
model = GPT2LMHeadModel.from_pretrained(model_path)

# Create text generation pipeline with GPU support
generator = pipeline("text-generation", model=model, tokenizer=tokenizer,)

# Signup endpoint
@app.post("/signup")
def signup(user: SignUpRequest, db: Session = Depends(get_db)):
    # Check if passwords match
    if user.password != user.confirm_password:
        raise HTTPException(status_code=400, detail="Passwords do not match")

    # Check if email already exists
    existing_user = db.query(Credentials).filter(Credentials.email == user.email).first()
    if existing_user:
        raise HTTPException(status_code=400, detail="Email already registered")

    # Create a new credentials entry
    new_user = Credentials(
        first_name=user.first_name,
        last_name=user.last_name,
        email=user.email,
        password=user.password  # In a real app, hash the password before storing
    )

    # Add to the database
    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    return {"message": "User registered successfully", "email": user.email}

# Login endpoint
@app.post("/login")
def login(user: LoginRequest, db: Session = Depends(get_db)):
    # Find the user by email
    db_user = db.query(Credentials).filter(Credentials.email == user.email).first()

    # Check if the user exists and the password matches
    if not db_user or db_user.password != user.password:
        raise HTTPException(status_code=400, detail="Invalid email or password")

    return {"message": "Login successful", "email": user.email}

# Essay generation endpoint
@app.post("/generate")
async def generate_essay(request: EssayRequest):
    try:
        prompt = f"Title: {request.title}\n give a nice essay\n"

        output = generator(
            prompt,
            max_length=500,
            num_return_sequences=1
        )

        generated_text = output[0]["generated_text"]
        cleaned_text = generated_text.replace(prompt, "").strip()  # Remove prompt from output
        return {"essay": cleaned_text}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Root endpoint
@app.get("/")
def root():
    return {"message": "Essay Generator API is running on GPU!"}

# Run the app
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)