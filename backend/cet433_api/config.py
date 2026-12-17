"""Configuration for the independent application runtime."""

from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CET433_", hide_input_in_errors=True)

    environment: Literal["local", "test", "deployment"] = "local"
    app_mode: Literal["restricted", "local_demo"] = "restricted"
    db_host: str = Field(min_length=1)
    db_port: int = Field(default=5432, ge=1, le=65535)
    db_name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,62}$")
    db_user: str = Field(pattern=r"^[a-z][a-z0-9_]{0,62}$")
    db_password: SecretStr
    db_sslmode: Literal["disable", "verify-full"] = "verify-full"
    db_sslrootcert: str | None = None
    cors_origins: list[str] = Field(default_factory=list)
    max_body_bytes: int = Field(default=65_536, ge=256, le=1_048_576)
    docs_enabled: bool = True
    ml_url: Literal["http://ml:8001"] | None = None
    ml_timeout_sec: float = Field(default=8.0, ge=0.1, le=20)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @field_validator("db_password")
    @classmethod
    def require_password(cls, value: SecretStr) -> SecretStr:
        password = value.get_secret_value()
        if len(password) < 20 or password.startswith("REPLACE_") or "\n" in password or "\r" in password:
            raise ValueError("Provide a generated database password of at least 20 characters.")
        return value

    @field_validator("cors_origins")
    @classmethod
    def require_origins(cls, origins: list[str]) -> list[str]:
        for origin in origins:
            parts = urlsplit(origin)
            if (parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None
                    or parts.password is not None or "*" in origin or origin != f"{parts.scheme}://{parts.netloc}"
                    or any(char.isspace() for char in origin)):
                raise ValueError("CORS entries must be exact HTTP or HTTPS origins.")
            _ = parts.port  # Reject malformed or out-of-range ports.
        return origins

    @model_validator(mode="after")
    def validate_environment(self) -> "Settings":
        if self.app_mode == "local_demo" and (self.environment == "deployment" or self.cors_origins):
            raise ValueError("Local demonstration mode requires a local or test environment and same-origin access.")
        if self.environment == "deployment" and self.db_sslmode != "verify-full":
            raise ValueError("Deployment database connections require verified TLS.")
        if self.environment == "test" and not self.db_name.endswith("_test"):
            raise ValueError("Tests require a dedicated database with a _test suffix.")
        if self.environment != "test" and self.db_name.endswith("_test"):
            raise ValueError("The testing database requires the test environment.")
        return self

    @property
    def database_url(self) -> URL:
        query = {"sslmode": self.db_sslmode}
        if self.db_sslrootcert:
            query["sslrootcert"] = self.db_sslrootcert
        return URL.create("postgresql+psycopg", username=self.db_user,
                          password=self.db_password.get_secret_value(), host=self.db_host,
                          port=self.db_port, database=self.db_name, query=query)
