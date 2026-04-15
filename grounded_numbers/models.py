from __future__ import annotations

from dataclasses import dataclass, field

from .runtime import require_env_var

try:
    import anthropic
except ImportError:  # pragma: no cover - optional dependency
    anthropic = None

try:
    from google import genai
    from google.genai.types import GenerateContentConfig, GoogleSearch, Tool
except ImportError:  # pragma: no cover - optional dependency
    genai = None
    GenerateContentConfig = GoogleSearch = Tool = None

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional dependency
    OpenAI = None


@dataclass
class ModelResponse:
    text: str
    sources: list[dict[str, str]] = field(default_factory=list)


class GPTNoWebModel:
    def __init__(self, model_name: str = "gpt-4o-2024-08-06") -> None:
        if OpenAI is None:
            raise RuntimeError("openai is not installed.")
        self.model_name = model_name
        self.client = OpenAI(
            api_key=require_env_var("OPENAI_API_KEY", "OpenAI benchmark queries")
        )

    def generate(self, prompt: str) -> ModelResponse:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return ModelResponse(text=response.choices[0].message.content)


class QwenNoWebModel:
    def __init__(self, model_name: str = "qwen-max-2025-01-25") -> None:
        if OpenAI is None:
            raise RuntimeError("openai is not installed.")
        self.model_name = model_name
        self.client = OpenAI(
            api_key=require_env_var("DASHSCOPE_API_KEY", "Qwen benchmark queries"),
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )

    def generate(self, prompt: str) -> ModelResponse:
        completion = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return ModelResponse(text=completion.choices[0].message.content)


class GeminiModel:
    def __init__(self, model_name: str = "gemini-2.0-flash") -> None:
        if genai is None:
            raise RuntimeError("google-genai is not installed.")
        self.model_name = model_name
        self.client = genai.Client(
            api_key=require_env_var("GEMINI_API_KEY", "Gemini benchmark queries")
        )

    def generate(self, prompt: str, web_search: bool = False) -> ModelResponse:
        if web_search:
            google_search_tool = Tool(google_search=GoogleSearch())
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=GenerateContentConfig(
                    tools=[google_search_tool],
                    response_modalities=["TEXT"],
                ),
            )

            content = response.candidates[0].content.parts[0].text
            metadata = getattr(response.candidates[0], "grounding_metadata", None)
            chunks = getattr(metadata, "grounding_chunks", []) if metadata else []
            sources = [
                {"title": chunk.web.title, "url": chunk.web.uri}
                for chunk in chunks
                if getattr(chunk, "web", None)
            ]
            return ModelResponse(text=content, sources=sources)

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=[prompt],
        )
        return ModelResponse(text=response.text)


class ClaudeModel:
    def __init__(self, model_name: str = "claude-3-7-sonnet-20250219", max_tokens: int = 1024) -> None:
        if anthropic is None:
            raise RuntimeError("anthropic is not installed.")
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.client = anthropic.Anthropic(
            api_key=require_env_var("ANTHROPIC_API_KEY", "Claude benchmark queries")
        )

    def generate(self, prompt: str) -> ModelResponse:
        response = self.client.messages.create(
            model=self.model_name,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        text = "".join(block.text for block in response.content if block.type == "text")
        return ModelResponse(text=text)

    def generate_with_web_search(self, prompt: str, max_uses: int = 5) -> ModelResponse:
        response = self.client.messages.create(
            model=self.model_name,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
            tools=[{"type": "web_search_20250305", "name": "web_search", "max_uses": max_uses}],
            temperature=0,
        )

        text_parts: list[str] = []
        sources: list[dict[str, str]] = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "web_search_tool_result":
                for item in block.content:
                    sources.append({"title": item.title, "url": item.url})

        return ModelResponse(text="".join(text_parts), sources=sources)
