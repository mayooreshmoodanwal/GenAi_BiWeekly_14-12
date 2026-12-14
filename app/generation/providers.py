"""Configurable LLM generation providers: Ollama, Google Gemini, and grounded extractive mode."""

import logging
import time
from typing import Iterator

import httpx

from app.config import Settings
from app.indexing.embeddings import ProviderUnavailableError

logger = logging.getLogger(__name__)


class LLMService:
    """Calls Ollama, Google Gemini, or reports exact availability/setup guidance."""

    def __init__(self, settings: Settings):
        self.settings = settings

    def check_providers(self) -> dict:
        ollama_status = self._check_ollama()
        gemini_status = self._check_gemini()
        return {
            "configured_provider": self.settings.llm_provider,
            "ollama": ollama_status,
            "gemini": gemini_status,
            "extractive": {
                "available": True,
                "model": "deterministic-grounded-synthesizer",
                "detail": "Always available offline; extracts verified evidence and numerical facts with citations.",
            },
        }

    def resolve_provider(self) -> tuple[str, str]:
        """Resolve which provider & model will handle generation without silent downgrade on explicit failure."""
        mode = self.settings.llm_provider
        if mode == "extractive":
            return "extractive", "deterministic-grounded-synthesizer"

        if mode == "gemini":
            g = self._check_gemini()
            if not g["available"]:
                raise ProviderUnavailableError("gemini", g["detail"], g["setup_steps"])
            return "gemini", self.settings.gemini_model

        if mode == "ollama":
            o = self._check_ollama()
            if not o["available"]:
                raise ProviderUnavailableError("ollama", o["detail"], o["setup_steps"])
            return "ollama", o["active_model"]

        # mode == "auto"
        g = self._check_gemini()
        if g["available"]:
            return "gemini", self.settings.gemini_model
        o = self._check_ollama()
        if o["available"]:
            return "ollama", o["active_model"]
        return "extractive", "deterministic-grounded-synthesizer"

    def generate_text(self, system_prompt: str, user_prompt: str) -> tuple[str, str, str]:
        """Return (response_text, provider_used, model_used)."""
        provider, model = self.resolve_provider()
        if provider == "extractive":
            return "", provider, model

        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                if provider == "gemini":
                    return self._call_gemini(system_prompt, user_prompt, model), provider, model
                if provider == "ollama":
                    return self._call_ollama(system_prompt, user_prompt, model), provider, model
            except Exception as exc:
                last_exc = exc
                logger.warning("LLM %s attempt %d failed: %s", provider, attempt + 1, exc)
                if attempt == 0:
                    time.sleep(0.6)

        raise ProviderUnavailableError(
            provider,
            f"Provider '{provider}' ({model}) failed after retry: {last_exc}",
            self._setup_steps_for(provider, model),
        )

    def stream_text(self, system_prompt: str, user_prompt: str) -> tuple[Iterator[str], str, str]:
        """Stream chunks if Ollama/Gemini is active, otherwise empty iterator for extractive synthesis."""
        provider, model = self.resolve_provider()
        if provider == "extractive":
            return iter([]), provider, model

        if provider == "ollama":
            def _ollama_gen() -> Iterator[str]:
                payload = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": True,
                    "options": {"temperature": 0.0},
                }
                with httpx.stream(
                    "POST",
                    f"{self.settings.ollama_base_url}/api/chat",
                    json=payload,
                    timeout=self.settings.request_timeout_seconds,
                ) as resp:
                    resp.raise_for_status()
                    import json
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        data = json.loads(line)
                        chunk = (data.get("message") or {}).get("content", "")
                        if chunk:
                            yield chunk
            return _ollama_gen(), provider, model

        # Gemini synchronous -> chunked tokens
        txt, _, _ = self.generate_text(system_prompt, user_prompt)
        return iter([txt]), provider, model

    def _call_gemini(self, system_prompt: str, user_prompt: str, model: str) -> str:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.settings.gemini_api_key.strip())
        resp = client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.0,
            ),
        )
        return (resp.text or "").strip()

    def _call_ollama(self, system_prompt: str, user_prompt: str, model: str) -> str:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": 0.0},
        }
        resp = httpx.post(
            f"{self.settings.ollama_base_url}/api/chat",
            json=payload,
            timeout=self.settings.request_timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        return ((data.get("message") or {}).get("content") or "").strip()

    def _check_gemini(self) -> dict:
        has_key = bool(self.settings.gemini_api_key.strip())
        return {
            "available": has_key,
            "model": self.settings.gemini_model,
            "detail": "Configured" if has_key else "GEMINI_API_KEY is not set",
            "setup_steps": [] if has_key else ["Add GEMINI_API_KEY=<key> in .env or Settings."],
        }

    def _check_ollama(self) -> dict:
        target = self.settings.ollama_model
        try:
            r = httpx.get(f"{self.settings.ollama_base_url}/api/tags", timeout=2.0)
            if r.status_code != 200:
                return {
                    "available": False,
                    "active_model": target,
                    "detail": f"Ollama returned HTTP {r.status_code}",
                    "setup_steps": ["Run `ollama serve`", f"Run `ollama pull {target}`"],
                }
            models = [m.get("name", "") for m in r.json().get("models", [])]
            matched = next((m for m in models if m == target or m.startswith(f"{target}:")), None)
            if not matched and models:
                # If exact configured model isn't pulled, inform clearly
                return {
                    "available": False,
                    "active_model": target,
                    "installed_models": models,
                    "detail": f"Configured model '{target}' not found in Ollama (installed: {models})",
                    "setup_steps": [f"Run `ollama pull {target}` or select one of: {', '.join(models)}"],
                }
            if not models:
                return {
                    "available": False,
                    "active_model": target,
                    "installed_models": [],
                    "detail": "Ollama is running but no models are installed",
                    "setup_steps": [f"Run `ollama pull {target}`"],
                }
            return {
                "available": True,
                "active_model": matched,
                "installed_models": models,
                "detail": f"Ready ({matched})",
                "setup_steps": [],
            }
        except Exception as exc:
            return {
                "available": False,
                "active_model": target,
                "installed_models": [],
                "detail": f"Ollama server not reachable at {self.settings.ollama_base_url}: {exc}",
                "setup_steps": ["Start Ollama with `ollama serve`", f"Ensure model is available: `ollama pull {target}`"],
            }

    def _setup_steps_for(self, provider: str, model: str) -> list[str]:
        if provider == "ollama":
            return ["Verify `ollama serve` is running", f"Verify model with `ollama pull {model}`"]
        if provider == "gemini":
            return ["Verify GEMINI_API_KEY is valid and has quota", "Check outbound connectivity to Google Gemini API"]
        return []

