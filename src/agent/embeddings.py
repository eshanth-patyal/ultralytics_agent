from __future__ import annotations

import os

from chromadb.api.types import EmbeddingFunction
from dotenv import load_dotenv
from openai import OpenAI

from agent.settings import PROJECT_ROOT


load_dotenv(PROJECT_ROOT / ".env")


class OpenAIEmbeddingFunction(EmbeddingFunction):
    """Embeds queries with the same OpenAI model the collection was built with."""

    def __init__(self, model: str, dimensions: int | None = None) -> None:
        self.model = model
        self.dimensions = int(dimensions) if dimensions else None
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is missing. Put it in ultralytics_agent/.env."
            )
        self._client = OpenAI(api_key=api_key)

    def __call__(self, input):
        kwargs = {
            "model": self.model,
            "input": list(input),
        }
        if self.dimensions:
            kwargs["dimensions"] = self.dimensions

        response = self._client.embeddings.create(**kwargs)
        ordered = sorted(response.data, key=lambda item: item.index)
        return [item.embedding for item in ordered]

    @staticmethod
    def name() -> str:
        return "openai"

    @staticmethod
    def build_from_config(config):
        return OpenAIEmbeddingFunction(
            model=config["model"],
            dimensions=config.get("dimensions"),
        )

    def get_config(self):
        return {
            "model": self.model,
            "dimensions": self.dimensions,
        }
