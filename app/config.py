from pathlib import Path
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
ROOT = Path(__file__).resolve().parent.parent
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / '.env', extra='ignore')
    host: str = '127.0.0.1'
    port: int = 8000
    model_provider: str = 'unconfigured'
    model_name: str = ''
    # Comma-separated allow-list of selectable models; /models exposes only these names.
    allowed_models: str = 'gemini-3.1-flash-lite,gemini-3.8-flash,gemini-3.5-flash'
    gemini_api_key: SecretStr = SecretStr('')   # SecretStr hides the value in repr/logs
    max_steps: int = Field(default=6, ge=1, le=6)
    max_tool_retries: int = Field(default=2, ge=0, le=2)
    max_output_tokens: int = Field(default=512, ge=1)
    run_timeout_seconds: float = Field(default=40, gt=0, le=40)
    model_call_timeout_seconds: float = Field(default=12, gt=0, le=20)
    # Admission control for the public, money-spending endpoints.
    max_concurrent_runs: int = Field(default=4, ge=1, le=50)
    rate_limit_per_minute: int = Field(default=30, ge=1, le=600)
settings = Settings()
