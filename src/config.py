"""
Central configuration, loaded from environment variables / .env
"""
import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_store")
    max_agents: int = int(os.getenv("MAX_AGENTS", "6"))
    max_steps: int = int(os.getenv("MAX_STEPS", "12"))

    def validate(self):
        if not self.groq_api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Copy .env.example to .env and add your key "
                "(get one free at https://console.groq.com/keys)."
            )


config = Config()
