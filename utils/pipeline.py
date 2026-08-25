# Shared constants, CLI-parsing helpers, and diversity utilities used across the pipeline.

import hashlib
import os
import random
from pathlib import Path

RCPSP_SINGLE_JSIZES = ["j30", "j60", "j90", "j120"]
RCPSP_MULTI_JSIZES  = ["j10", "j20", "j30"]
INRC_HORIZONS       = ["sprint", "medium", "long"]


def stable_int(*parts) -> int:
    """Deterministic integer hash of any number of parts, joined by '||'."""
    data = "||".join(str(p) for p in parts).encode("utf-8")
    return int(hashlib.sha256(data).hexdigest(), 16)


def stable_choice(key_parts, options):
    """Deterministically pick one item from options using stable_int."""
    return options[stable_int(*key_parts) % len(options)]


def load_translation_bool_flag(flag_name: str, default: bool = False, config_path: str = "config/translation_config.yaml") -> bool:
    """Read a top-level boolean flag from translation_config.yaml without requiring PyYAML."""
    path = Path(config_path)
    if not path.is_absolute():
        repo_root = Path(__file__).resolve().parents[1]
        path = repo_root / path
    if not path.exists():
        return default

    true_values = {"true", "yes", "on", "1"}
    false_values = {"false", "no", "off", "0"}

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        if key.strip() != flag_name:
            continue
        normalized = value.strip().lower()
        if normalized in true_values:
            return True
        if normalized in false_values:
            return False
        return default

    return default


def load_translation_int_flag(flag_name: str, default: int, config_path: str = "config/translation_config.yaml") -> int:
    """Read a top-level integer flag from translation_config.yaml without requiring PyYAML."""
    path = Path(config_path)
    if not path.is_absolute():
        repo_root = Path(__file__).resolve().parents[1]
        path = repo_root / path
    if not path.exists():
        return default

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        if key.strip() != flag_name:
            continue
        try:
            return int(value.strip())
        except ValueError:
            return default

    return default


# Single global seed governing all stochastic operations in the pipeline.
# The DATASET_SEED_OVERRIDE env var lets external orchestrators (e.g. the
# seed-sensitivity ablation) reseed the pipeline without editing the YAML.
# Unset (the common case) → fall through to the config value.
DATASET_SEED = int(os.environ.get("DATASET_SEED_OVERRIDE",
                                  load_translation_int_flag("seed", 42)))

# Per-axis re-keying seeds. Each one prefixes the hash for the matching axis
# when non-zero; 0 = legacy behaviour (bit-identical to pre-seed output).
PARAPHRASE_SEED = load_translation_int_flag("paraphrase_seed", 0)
THEME_SEED      = load_translation_int_flag("theme_seed", 0)
SHUFFLE_SEED    = load_translation_int_flag("shuffle_seed", 0)

# Independent on/off toggles for the unified translator. Defaults are TRUE so
# unset configs keep producing current templated output. Setting both to false
# routes the translator down a plain-prose codepath that emits the canonical
# plain (v1) wording for every domain.
THEMING_ENABLED      = load_translation_bool_flag("theming", True)
PARAPHRASING_ENABLED = load_translation_bool_flag("paraphrasing", True)


def seeded_rng(*key_parts) -> random.Random:
    """Single canonical entry point for deterministic randomness.

    - With no key_parts: a global RNG seeded by DATASET_SEED.
    - With key_parts:    a per-key RNG seeded by stable_int(DATASET_SEED, *key_parts),
                          giving each instance its own deterministic stream while
                          remaining tied to the global seed.
    """
    if key_parts:
        return random.Random(stable_int(DATASET_SEED, *key_parts))
    return random.Random(DATASET_SEED)


# ─── per-axis seeded wrappers ────────────────────────────────────────────────
# These wrap stable_int / stable_choice / seeded_rng with an optional seed
# prefix, so swapping a call site from `stable_choice(...)` to
# `paraphrase_choice(...)` makes it respect PARAPHRASE_SEED without affecting
# theme or shuffle decisions. Zero-seed = pass-through (legacy output).

def paraphrase_int(*parts) -> int:
    return stable_int(PARAPHRASE_SEED, *parts) if PARAPHRASE_SEED else stable_int(*parts)


def paraphrase_choice(key_parts, options):
    # When paraphrasing is disabled, always take options[0] (the canonical
    # wording). When enabled, fall through to the seed-aware hash pick.
    if not PARAPHRASING_ENABLED:
        return options[0]
    parts = (PARAPHRASE_SEED, *key_parts) if PARAPHRASE_SEED else tuple(key_parts)
    return options[stable_int(*parts) % len(options)]


def theme_int(*parts) -> int:
    return stable_int(THEME_SEED, *parts) if THEME_SEED else stable_int(*parts)


def theme_choice(key_parts, options):
    parts = (THEME_SEED, *key_parts) if THEME_SEED else tuple(key_parts)
    return options[stable_int(*parts) % len(options)]


def shuffle_rng(*key_parts) -> random.Random:
    if SHUFFLE_SEED:
        return seeded_rng(SHUFFLE_SEED, *key_parts)
    return seeded_rng(*key_parts)


def parse_limit_string(limit_str: str) -> dict:
    """Parse space-separated key=value pairs into a dict.
    Example: 'j30=10 j60=20' -> {'j30': 10, 'j60': 20}
    """
    if not limit_str:
        return {}
    result = {}
    for pair in limit_str.split():
        if "=" not in pair:
            continue
        key, val = pair.split("=", 1)
        try:
            result[key.strip()] = int(val.strip())
        except ValueError:
            print(f"Warning: Invalid limit value in '{pair}', skipping")
    return result


def parse_rcpsp_limits(spec: dict) -> tuple[dict, dict]:
    """Split a flat RCPSP key=value spec into (limits_single, limits_multi).

    Supported keys:
      jXXsm  -> singlemode jXX subset
      jXXmm  -> multimode jXX subset
      jXX    -> legacy shorthand; applies to whichever subsets include jXX
    """
    limits_single = {}
    limits_multi = {}
    invalid_keys = []

    for raw_key, value in spec.items():
        key = raw_key.strip().lower()

        if key.endswith("sm"):
            base = key[:-2]
            if base in RCPSP_SINGLE_JSIZES:
                limits_single[base] = value
            else:
                invalid_keys.append(raw_key)
            continue

        if key.endswith("mm"):
            base = key[:-2]
            if base in RCPSP_MULTI_JSIZES:
                limits_multi[base] = value
            else:
                invalid_keys.append(raw_key)
            continue

        base = key
        matched = False
        if base in RCPSP_SINGLE_JSIZES:
            limits_single[base] = value
            matched = True
        if base in RCPSP_MULTI_JSIZES:
            limits_multi[base] = value
            matched = True
        if not matched:
            invalid_keys.append(raw_key)

    if invalid_keys:
        supported = [
            "j30sm", "j60sm", "j90sm", "j120sm",
            "j10mm", "j20mm", "j30mm",
            "legacy: j10/j20/j30/j60/j90/j120",
        ]
        raise ValueError(
            f"Invalid RCPSP key(s): {', '.join(invalid_keys)}. "
            f"Supported keys: {', '.join(supported)}"
        )

    return limits_single, limits_multi
