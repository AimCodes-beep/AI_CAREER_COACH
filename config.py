import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    SECRET_KEY   = 'hireiq-szabist-2026'
    DEBUG        = True
    GROQ_API_KEY = os.getenv("Groq_API_KEY")
    DATABASE_URL = os.getenv("Database_URL")