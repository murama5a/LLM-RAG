import yaml

from langchain_core.prompts import ChatPromptTemplate
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from pathlib import Path
from typing_extensions import Annotated

BASE_DIR = Path(__file__).resolve().parent.parent

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )
    
    ollama_base_url: Annotated [str, Field(default="http://localhost:11434")]

    model_name: Annotated [str, Field(default="qwen3:8b")]
    temperature: Annotated [float, Field(default=0.1, ge=0.0, le=1.0)]
    top_p: Annotated [float, Field(default=0.8, ge=0.0, le=1.0)]
    top_k: Annotated [int, Field(default=20, ge=0, le=100)]
    keep_alive: Annotated [int, Field(default=0)]

    prompts_dir: Path = BASE_DIR / "prompts"
    active_prompt: Annotated [str, Field(default="chat.yaml")]

    hf_token: Annotated[str, Field()]
    
    def get_active_prompt(self) -> ChatPromptTemplate:
        prompt_path = self.prompts_dir / self.active_prompt
        
        if not prompt_path.exists():
            raise FileNotFoundError(f"Промпт {self.active_prompt} не найден по пути {prompt_path}")

        with open(prompt_path, "r", encoding="utf-8") as f:
            prompts = yaml.safe_load(f)

        return ChatPromptTemplate.from_messages([
            (msg["role"], msg["content"]) for msg in prompts["messages"]
        ])
    
settings = Settings()