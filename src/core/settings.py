from pathlib import Path

import yaml
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import (
    BaseSettings, 
    PydanticBaseSettingsSource, 
    SettingsConfigDict, 
    YamlConfigSettingsSource,
)

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_CONFIG = BASE_DIR / "config" / ".env"
YAML_CONFIG = BASE_DIR / "config" / "config.yaml"


class GenSettings(BaseModel):
    model: str = Field(default="qwen3:8b")
    temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    top_p: float = Field(default=0.8, ge=0.0, le=1.0)
    top_k: int = Field(default=20, ge=0, le=100)
    keep_alive: int = Field(default=0)
    embedding_model: str = Field(default="nomic-embed-text") 

class EvalSettings(BaseModel):
    model: str = Field(default="qwen2.5:14b")
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    num_ctx: int = Field(default=8192)
    keep_alive: int = Field(default=0)
    embedding_model: str = Field(default="BAAI/bge-m3")

class RerankSettings(BaseModel):
    model: str = Field(default="cross-encoder/ms-marco-MiniLM-L-6-v2")

class Settings(BaseSettings):
    hf_token: SecretStr
    ollama_base_url: str = Field(default="http://localhost:11434")
    active_prompt: str = Field(default="chat.yaml")
    
    data_dir: Path = Field(default=BASE_DIR.parent / "data")
    vectorstore_dir: Path = Field(default=BASE_DIR.parent / "faiss_local")

    langfuse_public_key: SecretStr
    langfuse_secret_key: SecretStr
    langfuse_base_url: str = Field(default="https://cloud.langfuse.com")
    langfuse_timeout: int

    gen: GenSettings = Field(default_factory=GenSettings)
    eval: EvalSettings = Field(default_factory=EvalSettings)
    rerank: RerankSettings = Field(default_factory=RerankSettings)

    model_config = SettingsConfigDict(
        env_file=ENV_CONFIG,
        yaml_file=YAML_CONFIG,
        extra="ignore",
    )

    @classmethod
    def settings_customise_sources(
        cls, 
        settings_cls, 
        init_settings, 
        env_settings, 
        dotenv_settings, 
        file_secret_settings,
    ) -> tuple[
        PydanticBaseSettingsSource, 
        PydanticBaseSettingsSource, 
        PydanticBaseSettingsSource, 
        YamlConfigSettingsSource, 
        PydanticBaseSettingsSource,
    ]:
        return (
            init_settings,
            env_settings,       
            dotenv_settings,    
            YamlConfigSettingsSource(
                 settings_cls, 
                 yaml_file=YAML_CONFIG
            ),
            file_secret_settings,
        )

    def get_active_prompt(self) -> ChatPromptTemplate:
        prompt_path = BASE_DIR / "core" / "prompts" / self.active_prompt
            
        if not prompt_path.exists():
            raise FileNotFoundError(
                f"Prompt '{self.active_prompt}' not found "
                f"in directory '{prompt_path}'"
            )
    
        with open(prompt_path, "r", encoding="utf-8") as f:
            prompts = yaml.safe_load(f)
    
        return ChatPromptTemplate.from_messages([
            (msg["role"], msg["content"]) 
            for msg in prompts["messages"]
        ])
        
settings = Settings()
