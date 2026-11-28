import json
import logging
import re

import ollama
try:
    from probatio import to_openapi as convert
except ImportError:
    from voluptuous_openapi import convert

from homeassistant.components.ai_task import (
    AITaskEntity,
    AITaskEntityFeature,
    GenDataTask,
    GenDataTaskResult,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.util.ssl import get_default_context

_LOGGER = logging.getLogger(__name__)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up the AI Task entity from a config entry."""
    async_add_entities([CustomAITaskEntity(hass, entry)])


class CustomAITaskEntity(AITaskEntity):
    """Exposes the Local Custom AI to background automation scripts."""

    # Tells Home Assistant this entity supports generating structured data
    _attr_supported_features = AITaskEntityFeature.GENERATE_DATA

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        self.hass = hass
        self.entry = entry
        self._attr_name = "Custom AI Task Engine"
        self._attr_unique_id = f"{entry.entry_id}_ai_task"

        # Match the exact option keys saved by config_flow.py (with legacy fallbacks)
        self.llm_url = (
            entry.options.get("llm_url")
            or entry.options.get("url")
            or "http://localhost:11434"
        )
        self.llm_api_key = (
            entry.options.get("llm_api_key")
            or entry.options.get("api_key")
            or ""
        )
        self.llm_model = entry.options.get("llm_model", "qwen2.5:latest")
        raw_keep_alive = entry.options.get("keep_alive", -1)
        self.keep_alive = -1 if raw_keep_alive == -1 else f"{raw_keep_alive}m"
        self._ollama_client: ollama.AsyncClient | None = None

    async def _get_ollama_client(self) -> ollama.AsyncClient:
        """Create and cache the Ollama client off the event loop."""
        if self._ollama_client is None:
            def _create_client() -> ollama.AsyncClient:
                return ollama.AsyncClient(
                    host=self.llm_url,
                    headers={"Authorization": f"Bearer {self.llm_api_key}"} if self.llm_api_key else None,
                    verify=get_default_context(),
                )

            self._ollama_client = await self.hass.async_add_executor_job(_create_client)
        return self._ollama_client

    async def _async_generate_data(self, task: GenDataTask, chat_log) -> GenDataTaskResult:
        """Handle a background task from an automation service call."""
        # 1. Grab the user's prompt from the automation payload
        user_prompt = chat_log.content[-1].content

        _LOGGER.info(f"🤖 [AI Task] Received background data generation request: {user_prompt}")

        # 2. Reuse the cached Ollama client
        client = await self._get_ollama_client()

        # Convert Voluptuous task.structure into a JSON schema dict if needed
        response_format = None
        if task.structure:
            if isinstance(task.structure, (dict, str)):
                response_format = task.structure
            else:
                response_format = convert(task.structure)

        # 3. Request the data from Ollama (using the JSON schema if the automation provided one)
        try:
            response = await client.chat(
                model=self.llm_model,
                messages=[{"role": "user", "content": user_prompt}],
                format=response_format,
                keep_alive=self.keep_alive,
                stream=False,
            )

            raw_message = response.get("message", {}) if isinstance(response, dict) else getattr(response, "message", {})
            raw_text = raw_message.get("content", "") if isinstance(raw_message, dict) else getattr(raw_message, "content", "")
            raw_text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()

            # 4. If the automation asked for structured data, parse it back into JSON
            if task.structure:
                try:
                    final_data = json.loads(raw_text)
                except json.JSONDecodeError:
                    _LOGGER.error(f"❌ Failed to parse Ollama JSON task response: {raw_text}")
                    final_data = {}
            else:
                final_data = raw_text

            return GenDataTaskResult(
                conversation_id=chat_log.conversation_id,
                data=final_data,
            )

        except Exception as e:
            _LOGGER.error(f"❌ AI Task Execution failed: {e}")
            return GenDataTaskResult(conversation_id=chat_log.conversation_id, data={"error": str(e)})