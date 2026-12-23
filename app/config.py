from karan_sso import SsoSettings
from pydantic_settings import BaseSettings, SettingsConfigDict

_base_config = SettingsConfigDict(
    env_file=".env",
    env_file_encoding="utf-8",
    env_ignore_empty=True,
    extra="ignore",
)


class DatabaseSettings(BaseSettings):
    POSTGRES_SERVER: str = "localhost"
    POSTGRES_PORT: int = 5433
    POSTGRES_USER: str = "karan"
    POSTGRES_PASSWORD: str = ""
    POSTGRES_DB: str = "portfolio"
    POSTGRES_SCHEMA: str = "studio"
    POSTGRES_ECHO: bool = False

    model_config = _base_config

    @property
    def postgres_url(self) -> str:
        return (
            f"postgresql+asyncpg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_SERVER}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )


class AuthSettings(BaseSettings):
    ENVIRONMENT: str = "development"
    SSO_BASE_URL: str = "http://127.0.0.1:8002/api"
    SSO_ISSUER: str = ""
    SSO_AUDIENCE: str = "karanparmar-apps"
    SSO_REQUIRE_AUDIENCE: bool = True
    SSO_APP_ID: str = "studio"
    SSO_JWT_SECRET: str = ""
    MODEL_TIMEOUT_SECONDS: float = 180
    FLOW_TOKEN: str = ""
    # Bearer token the release workflow sends to upload app binaries. Empty = uploads disabled.
    STUDIO_RELEASE_TOKEN: str = ""
    SPEECH_LOCAL_URL: str = "http://127.0.0.1:8003"
    LLM_LOCAL_URL: str = "http://127.0.0.1:8003"
    LLM_REMOTE_URL: str = ""

    model_config = _base_config

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT.strip().lower() == "production"

    def sso_settings(self) -> SsoSettings:
        return SsoSettings(
            SSO_BASE_URL=self.SSO_BASE_URL,
            SSO_ISSUER=self.SSO_ISSUER,
            SSO_AUDIENCE=self.SSO_AUDIENCE,
            SSO_REQUIRE_AUDIENCE=self.SSO_REQUIRE_AUDIENCE,
            SSO_JWT_SECRET=self.SSO_JWT_SECRET,
            SSO_APP_ID=self.SSO_APP_ID,
        )


_LOCAL_HOSTS = ("localhost", "127.0.0.1", "0.0.0.0", "[::1]")


class CorsSettings(BaseSettings):
    ENVIRONMENT: str = "development"
    CORS_ALLOWED_ORIGINS: str = (
        "http://100.90.184.17:5174,http://localhost:5174,https://studio.karanparmar.in"
    )

    model_config = _base_config

    @property
    def allowed_origins(self) -> list[str]:
        origins = [
            origin.strip().rstrip("/")
            for origin in (self.CORS_ALLOWED_ORIGINS or "").split(",")
            if origin.strip() and origin.strip() != "*"
        ]
        if self.ENVIRONMENT.strip().lower() == "production":
            origins = [o for o in origins if not any(f"://{host}" in o for host in _LOCAL_HOSTS)]
        return origins


class GarageSettings(BaseSettings):
    """S3-compatible Garage object storage (path-style, SigV4). Holds the app binaries."""

    GARAGE_ENDPOINT_URL: str = ""
    GARAGE_ACCESS_KEY: str = ""
    GARAGE_SECRET_KEY: str = ""
    GARAGE_BUCKET_NAME: str = "studio-media"
    GARAGE_REGION_NAME: str = "garage"

    model_config = _base_config

    @property
    def configured(self) -> bool:
        return bool(self.GARAGE_ENDPOINT_URL and self.GARAGE_ACCESS_KEY and self.GARAGE_SECRET_KEY)


class RagSettings(BaseSettings):
    """Chatbot + RAG. Models run behind the gateway on the LLM VPS (RAG_GATEWAY_URL)."""

    # Gateway that serves chat, /rerank and figure descriptions. Empty = LLM_REMOTE_URL, then LLM_LOCAL_URL.
    RAG_GATEWAY_URL: str = ""
    # Embeddings only. Empty = the gateway above. On the web VPS this is the local
    # Ollama, http://embed-ollama:11434, so the chat model does not share its RAM.
    RAG_EMBED_URL: str = ""
    # The answer model. Empty = the gateway's OLLAMA_MODEL.
    RAG_CHAT_MODEL: str = ""
    # Changing the embedding model or its size needs a new migration + full re-index.
    RAG_EMBED_MODEL: str = "qwen3-embedding:0.6b"
    RAG_EMBED_DIM: int = 1024
    # Context window to request. 0 = use the server's OLLAMA_CONTEXT_LENGTH. Keep it 0: Ollama
    # reloads the model whenever a request asks for a different size than the one loaded, and
    # every other caller (voice formatting, keep-alive) uses the server default.
    RAG_NUM_CTX: int = 0
    RAG_MAX_ANSWER_TOKENS: int = 400
    # How long a caller waits in the gateway's line before we say "busy".
    RAG_WAIT_SECONDS: float = 120
    # Signs short-lived figure links. Empty = derived from FLOW_TOKEN.
    RAG_MEDIA_SECRET: str = ""
    RAG_MEDIA_LINK_SECONDS: int = 900
    # Portfolio API the chatbot indexes ("/portfolio/overview" etc. are appended).
    PORTFOLIO_API_URL: str = "http://127.0.0.1:8004/api/portfolio"
    # Worker: how often the expiry sweeper runs.
    RAG_SWEEP_SECONDS: int = 600
    # First-time default for the assistant's "local" link (Karan's PC gateway, e.g. its tunnel).
    # Empty = the link starts off; set it later in Admin. The "remote" link defaults to the
    # gateway above. Answers, reranking and figure descriptions try local first when it is on
    # and answers /health, else remote.
    RAG_LOCAL_URL: str = ""

    model_config = _base_config

    def gateway_url(self) -> str:
        for candidate in (self.RAG_GATEWAY_URL, auth_settings.LLM_REMOTE_URL, auth_settings.LLM_LOCAL_URL):
            if candidate and candidate.strip():
                return candidate.strip().rstrip("/")
        return ""


class SolarSettings(BaseSettings):
    """Solar Inspection. The fault model runs on the PC gateway (SOLAR_GATEWAY_URL)."""

    # Empty = do not call the gateway; status reports the model as offline.
    SOLAR_GATEWAY_URL: str = ""
    SOLAR_UPLOAD_MAX_MB: int = 80
    SOLAR_UPLOADS_PER_DAY: int = 5
    SOLAR_UPLOAD_TTL_HOURS: int = 24
    SOLAR_DELTA_T_MIN: float = 10
    SOLAR_DELTA_T_HIGH: float = 20

    model_config = _base_config


db_settings = DatabaseSettings()
auth_settings = AuthSettings()
cors_settings = CorsSettings()
garage_settings = GarageSettings()
rag_settings = RagSettings()
solar_settings = SolarSettings()
