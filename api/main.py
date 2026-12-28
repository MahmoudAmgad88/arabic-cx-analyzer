"""Arabic CX Analyzer. Development API for local, single-process use."""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=500)

    @field_validator("text")
    @classmethod
    def reject_blank(cls, value):
        if not value.strip():
            raise ValueError("Message is empty")
        return value  # Keep offsets relative to the original input.


def load_analyzer():
    from src.cx.predict import Analyzer
    return Analyzer()


def create_app(factory=load_analyzer):
    @asynccontextmanager
    async def lifespan(app):
        app.state.analyzer = factory()
        yield

    service = FastAPI(title="Arabic CX Analyzer", lifespan=lifespan)

    @service.get("/health")
    def health():
        return {"status": "ready"}

    @service.post("/analyze")
    def analyze(message: Message):
        return service.state.analyzer.analyze(message.text)

    return service


app = create_app()
