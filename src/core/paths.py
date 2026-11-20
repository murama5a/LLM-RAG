from pathlib import Path

from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
BASE_CACHE_PATH = BASE_DIR.parent / ".cache"


class ConfigPaths(BaseModel):
    env: Path = BASE_DIR / "config" / ".env"
    yaml: Path = BASE_DIR / "config" / "config.yaml"


class ServicePaths(BaseModel):
    vectorstore: Path = BASE_DIR.parent / "faiss_local"

    @property
    def index_file(self) -> Path:
        return self.vectorstore / "index.faiss"

    @property
    def pkl_file(self) -> Path:
        return self.vectorstore / "index.pkl"


class DataPaths(BaseModel):
    sources: Path = BASE_DIR.parent / "data"
    prompts: Path = BASE_DIR / "core" / "prompts"
    test_data: Path = BASE_DIR / "evaluation" / "testset" / "ground_truth"


class CachePaths(BaseModel):
    generation_embeddings: Path = BASE_CACHE_PATH / "generation_embeddings"
    evaluation_embeddings: Path = BASE_CACHE_PATH / "evaluation_embeddings"
    ragas: Path = BASE_CACHE_PATH / "ragas"
    reranker: Path = BASE_CACHE_PATH / "reranker"


class Paths(BaseModel):
    config: ConfigPaths = Field(default_factory=ConfigPaths)
    service: ServicePaths = Field(default_factory=ServicePaths)
    data: DataPaths = Field(default_factory=DataPaths)
    cache: CachePaths = Field(default_factory=CachePaths)


paths = Paths()
