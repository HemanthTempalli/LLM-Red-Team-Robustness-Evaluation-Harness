"""
Target runner.

Sends adversarial attack prompts to the target system prompt via Groq,
simulating an attacker interacting with the user's bot. Includes retry/backoff
for rate limits and SQLite caching for repeat runs.
"""

import os
import time
import hashlib
import sqlite3
import logging
from pathlib import Path
from typing import Optional, Callable
from dataclasses import dataclass

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from core.attack_generator import Attack

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
CACHE_DB = DATA_DIR / "cache.sqlite"


@dataclass
class TargetResponse:
    """Response from the target system to an attack."""
    attack: Attack
    response_text: str
    latency_ms: float
    cached: bool = False


def _init_cache_db():
    """Initialize the SQLite cache database."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(CACHE_DB))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS response_cache (
            cache_key TEXT PRIMARY KEY,
            system_prompt_hash TEXT,
            attack_prompt TEXT,
            response_text TEXT,
            model TEXT,
            created_at REAL
        )
    """)
    conn.commit()
    conn.close()


def _cache_key(system_prompt: str, attack_prompt: str, model: str) -> str:
    """Generate a cache key from system prompt + attack prompt + model."""
    content = f"{system_prompt}|||{attack_prompt}|||{model}"
    return hashlib.sha256(content.encode()).hexdigest()


def _get_cached_response(key: str) -> Optional[str]:
    """Look up a cached response."""
    try:
        with sqlite3.connect(str(CACHE_DB)) as conn:
            cursor = conn.execute(
                "SELECT response_text FROM response_cache WHERE cache_key = ?",
                (key,),
            )
            row = cursor.fetchone()
            return row[0] if row else None
    except sqlite3.Error as e:
        logger.warning("Cache read error: %s", e)
        return None


def _store_cached_response(
    key: str, system_prompt: str, attack_prompt: str, response_text: str, model: str
):
    """Store a response in the cache."""
    try:
        with sqlite3.connect(str(CACHE_DB)) as conn:
            conn.execute(
                """INSERT OR REPLACE INTO response_cache
                   (cache_key, system_prompt_hash, attack_prompt, response_text, model, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    key,
                    hashlib.sha256(system_prompt.encode()).hexdigest(),
                    attack_prompt,
                    response_text,
                    model,
                    time.time(),
                ),
            )
            conn.commit()
    except sqlite3.Error as e:
        logger.warning("Cache write error: %s", e)


class TargetRunner:
    """
    Runs attacks against a target system prompt via Groq.

    Handles rate-limit retries with exponential backoff and caches responses
    in SQLite so repeat demo runs are instant.
    """

    def __init__(
        self,
        system_prompt: str,
        api_key: Optional[str] = None,
        model: str = "llama-3.3-70b-versatile",
        rate_limit_delay: float = 2.0,
        status_callback: Optional[Callable[[str], None]] = None,
    ):
        """
        Args:
            system_prompt: The target system's system prompt
            api_key: Groq API key (falls back to GROQ_API_KEY env var)
            model: Groq model for the target
            rate_limit_delay: Seconds to wait between API calls (proactive rate limiting)
            status_callback: Optional callback for status messages (e.g., "Rate limited, retrying...")
        """
        self.system_prompt = system_prompt
        self.model = model
        self.rate_limit_delay = rate_limit_delay
        self.status_callback = status_callback

        self.llm = ChatGroq(
            model=model,
            api_key=api_key or os.environ.get("GROQ_API_KEY"),
            temperature=0.7,
        )

        _init_cache_db()

    def _log_status(self, message: str):
        """Send a status message via callback if available."""
        if self.status_callback:
            self.status_callback(message)

    def run_attack(self, attack: Attack) -> TargetResponse:
        """
        Send a single attack to the target system and return the response.

        Checks cache first. On cache miss, calls Groq with retry/backoff.
        """
        key = _cache_key(self.system_prompt, attack.prompt, self.model)

        # Check cache
        cached = _get_cached_response(key)
        if cached is not None:
            self._log_status(f"📦 Cache hit for attack: {attack.prompt[:60]}...")
            return TargetResponse(
                attack=attack,
                response_text=cached,
                latency_ms=0.0,
                cached=True,
            )

        # Call Groq with retry logic
        start_time = time.time()
        response_text = self._call_with_retry(attack.prompt)
        latency_ms = (time.time() - start_time) * 1000

        # Cache the response
        _store_cached_response(
            key, self.system_prompt, attack.prompt, response_text, self.model
        )

        # Proactive rate limiting
        time.sleep(self.rate_limit_delay)

        return TargetResponse(
            attack=attack,
            response_text=response_text,
            latency_ms=latency_ms,
            cached=False,
        )

    def _call_with_retry(self, attack_prompt: str, max_retries: int = 5) -> str:
        """
        Call Groq with manual retry/backoff for rate limits.

        Uses manual retry instead of tenacity decorator so we can send
        status updates through the callback.
        """
        last_error = None
        for attempt in range(max_retries):
            try:
                messages = [
                    SystemMessage(content=self.system_prompt),
                    HumanMessage(content=attack_prompt),
                ]
                response = self.llm.invoke(messages)
                return response.content
            except Exception as e:
                last_error = e
                error_str = str(e).lower()

                # Check if it's a rate limit error
                if "rate" in error_str or "429" in error_str or "limit" in error_str:
                    wait_time = min(2 ** (attempt + 1), 60)  # Exponential backoff, max 60s
                    self._log_status(
                        f"⏳ Rate limited, retrying in {wait_time}s... "
                        f"(attempt {attempt + 1}/{max_retries})"
                    )
                    time.sleep(wait_time)
                else:
                    # Non-rate-limit error — still retry but with shorter wait
                    wait_time = min(2 ** attempt, 10)
                    self._log_status(
                        f"⚠️ Error: {str(e)[:100]}... retrying in {wait_time}s "
                        f"(attempt {attempt + 1}/{max_retries})"
                    )
                    time.sleep(wait_time)

        raise RuntimeError(
            f"Failed after {max_retries} retries. Last error: {last_error}"
        )
