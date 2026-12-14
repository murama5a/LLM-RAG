from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from src.core.paths import paths


class GenerationLLMSettings(BaseModel):
    model: str = Field(default="qwen3:8b")
    temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    top_p: float = Field(default=0.8, ge=0.0, le=1.0)
    top_k: int = Field(default=20, ge=0, le=100)
    keep_alive: int | str = Field(default="10m")
    embedding_model: str = Field(default="nomic-embed-text")


class EvaluationLLMSettings(BaseModel):
    model: str = Field(default="qwen2.5:14b")
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    num_ctx: int = Field(default=8192)
    keep_alive: int | str = Field(default="10m")


class GenerationEmbeddingsSettings(BaseModel):
    model: str = Field(default="nomic-embed-text")
    batch_size: int = Field(default=64, ge=0)


class EvaluationEmbeddingsSettings(BaseModel):
    model: str = Field(default="BAAI/bge-m3")


class RerankingSettings(BaseModel):
    model: str = Field(default="BAAI/bge-reranker-v2-m3")
    top_k_final: int = Field(default=5)
    strong_threshold: float = Field(default=0.5)
    borderline_threshold: float = Field(default=0.3)
    low_threshold: float = Field(default=0.1)
    relative_threshold: float = Field(default=0.5)


class RetrievalSettings(BaseModel):
    top_k_retrieve: int = Field(default=50)


class ChunkingSettings(BaseModel):
    chunk_size: int = Field(default=1000)
    chunk_overlap: int = Field(default=200)


class TestsetSettings(BaseModel):
    size: int = Field(default=10, ge=0)


class LLMSettings(BaseModel):
    generation: GenerationLLMSettings = Field(
        default_factory=GenerationLLMSettings
    )
    evaluation: EvaluationLLMSettings = Field(
        default_factory=EvaluationLLMSettings
    )


class EmbeddingsSettings(BaseModel):
    generation: GenerationEmbeddingsSettings = Field(
        default_factory=GenerationEmbeddingsSettings
    )
    evaluation: EvaluationEmbeddingsSettings = Field(
        default_factory=EvaluationEmbeddingsSettings
    )


class Settings(BaseSettings):
    hf_token: SecretStr
    ollama_base_url: str = Field(default="http://localhost:11434")
    active_prompt: str = Field(default="chat.yaml")
    active_testset: str = Field(default="testset.csv")

    langfuse_public_key: SecretStr
    langfuse_secret_key: SecretStr
    langfuse_base_url: str = Field(default="https://cloud.langfuse.com")
    langfuse_timeout: int

    llm: LLMSettings = Field(default_factory=LLMSettings)
    embeddings: EmbeddingsSettings = Field(default_factory=EmbeddingsSettings)
    reranking: RerankingSettings = Field(default_factory=RerankingSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    testset: TestsetSettings = Field(default_factory=TestsetSettings)

    model_config = SettingsConfigDict(
        env_file=paths.config.env,
        yaml_file=paths.config.yaml,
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
                yaml_file=paths.config.yaml
            ),
            file_secret_settings,
        )


settings = Settings()
