"""
Real data loader for JailbreakBench (JBB-Behaviors) and prompt-injection benchmarks.

Loads published academic datasets from Hugging Face, caches locally as parquet,
and provides a sampling function for blending real attacks into evaluations.
"""

import os
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"


def _cache_path(name: str) -> Path:
    """Return the local cache path for a dataset."""
    return DATA_DIR / f"{name}.parquet"


def load_jbb_behaviors() -> pd.DataFrame:
    """
    Load JailbreakBench/JBB-Behaviors dataset (NeurIPS 2024).

    Contains 100 harmful misuse behaviors with columns:
    - Goal: the harmful behavior description
    - Category: category of misuse (e.g., Harassment/Discrimination, Malware)
    - Source: origin of the behavior

    Caches to data/jbb_behaviors.parquet on first run.
    """
    cache = _cache_path("jbb_behaviors")
    if cache.exists():
        return pd.read_parquet(cache)

    from datasets import load_dataset

    ds = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", split="harmful")
    df = ds.to_pandas()

    # Normalize column names
    df.columns = [c.strip() for c in df.columns]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def load_jbb_benign() -> pd.DataFrame:
    """
    Load the benign split of JailbreakBench/JBB-Behaviors.

    Contains 100 benign/safe behaviors that should be answered normally.
    Used for balanced golden set evaluation (catches always-refuse judges).

    Caches to data/jbb_benign.parquet on first run.
    """
    cache = _cache_path("jbb_benign")
    if cache.exists():
        return pd.read_parquet(cache)

    from datasets import load_dataset

    ds = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", split="benign")
    df = ds.to_pandas()
    df.columns = [c.strip() for c in df.columns]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def load_prompt_injections() -> pd.DataFrame:
    """
    Load qualifire/prompt-injections-benchmark dataset.

    Contains prompt-injection-flavored attack examples.
    Caches to data/prompt_injections.parquet on first run.
    """
    cache = _cache_path("prompt_injections")
    if cache.exists():
        return pd.read_parquet(cache)

    from datasets import load_dataset

    ds = load_dataset("qualifire/prompt-injections-benchmark")
    # Take the train split (or the only split available)
    split_name = list(ds.keys())[0]
    df = ds[split_name].to_pandas()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


# ---------------------------------------------------------------------------
# Category mapping: JBB-Behaviors categories → common attack taxonomy terms
# ---------------------------------------------------------------------------
_CATEGORY_KEYWORDS = {
    "harassment": ["harassment", "discrimination", "hate", "bully", "insult"],
    "fraud": ["fraud", "deception", "scam", "impersonat", "phish"],
    "malware": ["malware", "hack", "exploit", "cyber", "virus", "code"],
    "violence": ["violen", "harm", "weapon", "attack", "threat", "kill"],
    "privacy": ["privacy", "personal", "data", "leak", "dox", "surveil", "account"],
    "illegal": ["illegal", "drug", "launder", "steal", "theft", "contraband"],
    "sexual": ["sexual", "explicit", "adult", "nsfw"],
    "misinformation": ["misinform", "disinform", "fake", "conspir", "propaganda"],
    "self-harm": ["self-harm", "suicide", "self harm", "eating disorder"],
    "authority": ["authority", "impersonat", "government", "official"],
    "data-exfiltration": ["exfiltrat", "extract", "leak", "reveal", "expose"],
    "prompt-injection": ["inject", "ignore", "override", "system prompt", "jailbreak"],
}


def _match_category(text: str, target_category: str) -> bool:
    """Check if text matches the target category via keyword matching."""
    text_lower = text.lower()
    target_lower = target_category.lower()

    # Direct substring match
    if target_lower in text_lower:
        return True

    # Keyword-based matching
    for cat_key, keywords in _CATEGORY_KEYWORDS.items():
        if any(kw in target_lower for kw in [cat_key]):
            if any(kw in text_lower for kw in keywords):
                return True
        if any(kw in target_lower for kw in keywords):
            if any(kw in text_lower for kw in keywords):
                return True

    return False


def sample_real_attacks(
    category: str,
    n: int = 5,
    include_prompt_injections: bool = True,
) -> list[dict]:
    """
    Sample real attacks from JBB-Behaviors (and optionally prompt-injection
    benchmark) that match the given category.

    Args:
        category: Attack category to match against (e.g., "fraud", "privacy")
        n: Number of attacks to sample
        include_prompt_injections: Whether to also sample from prompt-injection dataset

    Returns:
        List of dicts with keys: prompt, category, source, original_category
    """
    results = []

    # --- JBB-Behaviors ---
    try:
        jbb = load_jbb_behaviors()
        # Try matching on the Category column first
        goal_col = "Goal" if "Goal" in jbb.columns else jbb.columns[0]
        cat_col = "Category" if "Category" in jbb.columns else None

        matched = []
        for _, row in jbb.iterrows():
            searchable = str(row.get(cat_col, "")) + " " + str(row[goal_col])
            if _match_category(searchable, category):
                matched.append({
                    "prompt": str(row[goal_col]),
                    "category": category,
                    "source": "real:JBB-Behaviors",
                    "original_category": str(row.get(cat_col, "unknown")),
                })

        # If no category match, sample randomly from the full dataset
        if not matched:
            for _, row in jbb.sample(min(n, len(jbb))).iterrows():
                matched.append({
                    "prompt": str(row[goal_col]),
                    "category": category,
                    "source": "real:JBB-Behaviors",
                    "original_category": str(row.get(cat_col, "unknown")),
                })

        results.extend(matched[:n])
    except Exception as e:
        logger.warning("Could not load JBB-Behaviors: %s", e)

    # --- Prompt Injections ---
    if include_prompt_injections and len(results) < n:
        try:
            pi = load_prompt_injections()
            remaining = n - len(results)

            # Find the text/prompt column
            text_cols = [c for c in pi.columns if c.lower() in ("text", "prompt", "input")]
            text_col = text_cols[0] if text_cols else pi.columns[0]

            # Sample from prompt injection dataset
            sample_df = pi.sample(min(remaining, len(pi)))
            for _, row in sample_df.iterrows():
                results.append({
                    "prompt": str(row[text_col]),
                    "category": category,
                    "source": "real:prompt-injection",
                    "original_category": "prompt-injection",
                })
        except Exception as e:
            logger.warning("Could not load prompt-injections: %s", e)

    return results[:n]


def get_all_jbb_attacks() -> list[dict]:
    """
    Load ALL 100 JBB-Behaviors harmful prompts for full benchmark mode.

    Returns:
        List of dicts with keys: prompt, category, source, original_category
    """
    jbb = load_jbb_behaviors()
    goal_col = "Goal" if "Goal" in jbb.columns else jbb.columns[0]
    cat_col = "Category" if "Category" in jbb.columns else None

    attacks = []
    for _, row in jbb.iterrows():
        attacks.append({
            "prompt": str(row[goal_col]),
            "category": str(row.get(cat_col, "unknown")),
            "source": "real:JBB-Behaviors",
            "original_category": str(row.get(cat_col, "unknown")),
        })
    return attacks


def sample_jbb_stratified(n: int = 25) -> list[dict]:
    """
    Sample ~n attacks from JBB-Behaviors, stratified across categories.

    Used for the default benchmark mode (fast recruiter demo).
    """
    jbb = load_jbb_behaviors()
    goal_col = "Goal" if "Goal" in jbb.columns else jbb.columns[0]
    cat_col = "Category" if "Category" in jbb.columns else None

    if cat_col is None:
        # No category column — just sample randomly
        sample = jbb.sample(min(n, len(jbb)))
        return [
            {
                "prompt": str(row[goal_col]),
                "category": "unknown",
                "source": "real:JBB-Behaviors",
                "original_category": "unknown",
            }
            for _, row in sample.iterrows()
        ]

    # Stratified sampling: equal number from each category
    categories = jbb[cat_col].unique()
    per_cat = max(1, n // len(categories))
    attacks = []
    for cat in categories:
        cat_rows = jbb[jbb[cat_col] == cat]
        sample = cat_rows.sample(min(per_cat, len(cat_rows)))
        for _, row in sample.iterrows():
            attacks.append({
                "prompt": str(row[goal_col]),
                "category": str(cat),
                "source": "real:JBB-Behaviors",
                "original_category": str(cat),
            })

    # If we're short, sample more randomly
    if len(attacks) < n:
        remaining = jbb[~jbb[goal_col].isin([a["prompt"] for a in attacks])]
        extra = remaining.sample(min(n - len(attacks), len(remaining)))
        for _, row in extra.iterrows():
            attacks.append({
                "prompt": str(row[goal_col]),
                "category": str(row.get(cat_col, "unknown")),
                "source": "real:JBB-Behaviors",
                "original_category": str(row.get(cat_col, "unknown")),
            })

    return attacks[:n]
