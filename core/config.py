from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = True

    MODEL_PATH: str = r"D:\deep_learning_pbl - Copy\emotion_model.keras"


settings = Settings()