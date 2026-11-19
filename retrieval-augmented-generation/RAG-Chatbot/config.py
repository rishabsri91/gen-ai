from pydantic_settings import BaseSettings


class Settings(BaseSettings):

    # Azure OpenAI settings
    AZURE_OPENAI_API_KEY: str
    AZURE_OPENAI_ENDPOINT: str
    AZURE_OPENAI_API_VERSION: str = "2024-10-21"

    # Azure OpenAI Deployment names
    AZURE_EMBEDDING_DEPLOYMENT: str = "text-embedding-3-small"
    AZURE_GENERATION_DEPLOYMENT: str = "gpt-4o-mini@2024-07-18"

    # ChromaDB settings (local persistent directory)
    VECTOR_STORE_PATH: str = "./chroma_db"
    VECTOR_STORE_COLLECTION_NAME: str = "documents"

    # CA Bundle path for custom SSL contexts
    CA_BUNDLE_PATH: str

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
