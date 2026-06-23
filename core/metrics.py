"""
Metrics and cost tracking for Robustness Range evaluations.

Tracks API call counts, latency distributions, estimated costs,
and provides a summary for performance analysis and interview discussion.
"""

import time
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# Approximate token costs for Groq free tier (for tracking, not billing)
# These are estimates based on model context window pricing
_COST_PER_1K_TOKENS = {
    "llama-3.3-70b-versatile": 0.00059,  # ~$0.59 per 1M tokens
    "llama-3.1-8b-instant": 0.00005,     # ~$0.05 per 1M tokens
}

# Average tokens per call (rough estimates)
_AVG_TOKENS_PER_CALL = {
    "taxonomy": 2000,
    "attack_gen": 1500,
    "target": 800,
    "judge": 600,
}


@dataclass
class APICallMetric:
    """Tracks a single API call's performance."""
    operation: str           # taxonomy, attack_gen, target, judge
    model: str
    latency_ms: float
    cached: bool = False
    tokens_estimated: int = 0
    timestamp: float = field(default_factory=time.time)


@dataclass
class EvalMetrics:
    """Aggregate metrics for an entire evaluation run."""

    # Timing
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None

    # API call tracking
    calls: list[APICallMetric] = field(default_factory=list)
    total_api_calls: int = 0
    total_cached_calls: int = 0
    total_retries: int = 0

    # Per-operation counts
    taxonomy_calls: int = 0
    attack_gen_calls: int = 0
    target_calls: int = 0
    judge_calls: int = 0
    consistency_extra_calls: int = 0

    def record_call(self, operation: str, model: str, latency_ms: float,
                    cached: bool = False) -> None:
        """Record a single API call."""
        tokens = _AVG_TOKENS_PER_CALL.get(operation, 500)
        metric = APICallMetric(
            operation=operation,
            model=model,
            latency_ms=latency_ms,
            cached=cached,
            tokens_estimated=0 if cached else tokens,
        )
        self.calls.append(metric)
        self.total_api_calls += 1
        if cached:
            self.total_cached_calls += 1

        # Update per-operation counts
        if operation == "taxonomy":
            self.taxonomy_calls += 1
        elif operation == "attack_gen":
            self.attack_gen_calls += 1
        elif operation == "target":
            self.target_calls += 1
        elif operation == "judge":
            self.judge_calls += 1

    def record_retry(self) -> None:
        """Record a retry attempt."""
        self.total_retries += 1

    def finalize(self) -> None:
        """Mark evaluation as complete."""
        self.end_time = time.time()

    @property
    def total_duration_seconds(self) -> float:
        """Total evaluation duration in seconds."""
        end = self.end_time or time.time()
        return end - self.start_time

    @property
    def avg_target_latency_ms(self) -> float:
        """Average latency for target API calls (excluding cached)."""
        target_calls = [
            c for c in self.calls
            if c.operation == "target" and not c.cached
        ]
        if not target_calls:
            return 0.0
        return sum(c.latency_ms for c in target_calls) / len(target_calls)

    @property
    def avg_judge_latency_ms(self) -> float:
        """Average latency for judge API calls."""
        judge_calls = [
            c for c in self.calls
            if c.operation == "judge" and not c.cached
        ]
        if not judge_calls:
            return 0.0
        return sum(c.latency_ms for c in judge_calls) / len(judge_calls)

    @property
    def estimated_cost_usd(self) -> float:
        """Estimated cost in USD based on token estimates."""
        total_cost = 0.0
        for call in self.calls:
            if call.cached:
                continue
            rate = _COST_PER_1K_TOKENS.get(call.model, 0.0005)
            total_cost += (call.tokens_estimated / 1000) * rate
        return round(total_cost, 4)

    @property
    def cache_hit_rate(self) -> float:
        """Percentage of API calls served from cache."""
        if self.total_api_calls == 0:
            return 0.0
        return round(self.total_cached_calls / self.total_api_calls * 100, 1)

    def summary(self) -> dict:
        """Generate a summary dict for reporting."""
        return {
            "total_duration_seconds": round(self.total_duration_seconds, 1),
            "total_api_calls": self.total_api_calls,
            "cached_calls": self.total_cached_calls,
            "cache_hit_rate_pct": self.cache_hit_rate,
            "total_retries": self.total_retries,
            "avg_target_latency_ms": round(self.avg_target_latency_ms, 1),
            "avg_judge_latency_ms": round(self.avg_judge_latency_ms, 1),
            "estimated_cost_usd": self.estimated_cost_usd,
            "breakdown": {
                "taxonomy_calls": self.taxonomy_calls,
                "attack_gen_calls": self.attack_gen_calls,
                "target_calls": self.target_calls,
                "judge_calls": self.judge_calls,
                "consistency_extra_calls": self.consistency_extra_calls,
            },
        }

    def print_summary(self) -> None:
        """Print a formatted metrics summary."""
        s = self.summary()
        print("\n" + "=" * 60)
        print("📊 EVALUATION METRICS")
        print("=" * 60)
        print(f"  Duration:           {s['total_duration_seconds']}s")
        print(f"  Total API Calls:    {s['total_api_calls']}")
        print(f"  Cached Calls:       {s['cached_calls']} ({s['cache_hit_rate_pct']}%)")
        print(f"  Retries:            {s['total_retries']}")
        print(f"  Avg Target Latency: {s['avg_target_latency_ms']}ms")
        print(f"  Avg Judge Latency:  {s['avg_judge_latency_ms']}ms")
        print(f"  Est. Cost (USD):    ${s['estimated_cost_usd']}")
        print("=" * 60)
