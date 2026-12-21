"""Versioned, fail-closed API list-price estimates for AI usage.

The estimate deliberately covers standard, uncached API tokens only.  Batch,
priority, cache-read/write, regional, negotiated, tax, and subscription pricing
are outside this contract.  Unknown models return no dollar value instead of
guessing.  Operators can replace individual rows with a versioned local
contract at ``~/.physiogazing/config/ai_pricing.json``.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
from typing import Any

from nova_services.app_metadata import profile_directory


PRICING_SCHEMA_VERSION = 1
BUNDLED_CONTRACT_ID = "supernova-standard-api-list-prices-2026-07-18"
BUNDLED_CONTRACT_AS_OF = "2026-07-18"
PRICING_OVERRIDE_PATH = profile_directory() / "config" / "ai_pricing.json"


@dataclass(frozen=True)
class ModelRate:
    provider: str
    model: str
    input_usd_per_million: Decimal
    output_usd_per_million: Decimal
    source_url: str
    contract_id: str
    as_of: str


@dataclass(frozen=True)
class CostEstimate:
    estimated_cost_usd: float | None
    reason: str
    provider: str
    model: str
    contract_id: str | None = None
    contract_as_of: str | None = None
    source_url: str | None = None
    input_usd_per_million: float | None = None
    output_usd_per_million: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimated_cost_usd": self.estimated_cost_usd,
            "cost_estimate_reason": self.reason,
            "pricing_provider": self.provider or None,
            "pricing_model": self.model or None,
            "pricing_contract_id": self.contract_id,
            "pricing_contract_as_of": self.contract_as_of,
            "pricing_source_url": self.source_url,
            "input_usd_per_million": self.input_usd_per_million,
            "output_usd_per_million": self.output_usd_per_million,
        }


_ANTHROPIC_SOURCE = "https://platform.claude.com/docs/en/about-claude/pricing"
_OPENAI_SOURCE = "https://developers.openai.com/api/docs/pricing"

# Standard API list-price rows, USD per one million uncached tokens.  Keep
# exact model IDs: aliases such as ``chat-latest`` intentionally do not match.
_BUNDLED_RATE_VALUES: dict[tuple[str, str], tuple[str, str, str]] = {
    ("anthropic", "claude-fable-5"): ("10", "50", _ANTHROPIC_SOURCE),
    ("anthropic", "claude-opus-4-8"): ("5", "25", _ANTHROPIC_SOURCE),
    # Introductory rate published through 2026-08-31.  The dated contract
    # metadata keeps the estimate auditable when the later standard rate
    # takes effect; operators can install an updated local contract sooner.
    ("anthropic", "claude-sonnet-5"): ("2", "10", _ANTHROPIC_SOURCE),
    ("anthropic", "claude-haiku-4-5"): ("1", "5", _ANTHROPIC_SOURCE),
    ("anthropic", "claude-opus-4-6"): ("5", "25", _ANTHROPIC_SOURCE),
    ("anthropic", "claude-sonnet-4-6"): ("3", "15", _ANTHROPIC_SOURCE),
    ("openai", "gpt-5.6-sol"): ("5", "30", _OPENAI_SOURCE),
    ("openai", "gpt-5.6-terra"): ("2.5", "15", _OPENAI_SOURCE),
    ("openai", "gpt-5.6-luna"): ("1", "6", _OPENAI_SOURCE),
    ("openai", "gpt-5.5"): ("5", "30", _OPENAI_SOURCE),
    ("openai", "gpt-5.4"): ("2.5", "15", _OPENAI_SOURCE),
    ("openai", "gpt-5.4-mini"): ("0.75", "4.5", _OPENAI_SOURCE),
    ("openai", "gpt-5.4-nano"): ("0.2", "1.25", _OPENAI_SOURCE),
    ("openai", "gpt-4.1"): ("2", "8", _OPENAI_SOURCE),
    ("openai", "gpt-4.1-mini"): ("0.4", "1.6", _OPENAI_SOURCE),
    ("openai", "o3"): ("2", "8", _OPENAI_SOURCE),
    ("openai", "o4-mini"): ("1.1", "4.4", _OPENAI_SOURCE),
}


def _bundled_rates() -> dict[tuple[str, str], ModelRate]:
    return {
        key: ModelRate(
            provider=key[0],
            model=key[1],
            input_usd_per_million=Decimal(values[0]),
            output_usd_per_million=Decimal(values[1]),
            source_url=values[2],
            contract_id=BUNDLED_CONTRACT_ID,
            as_of=BUNDLED_CONTRACT_AS_OF,
        )
        for key, values in _BUNDLED_RATE_VALUES.items()
    }


def _positive_decimal(value: Any, field_name: str) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a positive number")
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{field_name} must be a positive number") from exc
    if not parsed.is_finite() or parsed <= 0:
        raise ValueError(f"{field_name} must be a positive finite number")
    return parsed


def _load_rates(path: Path | None) -> dict[tuple[str, str], ModelRate]:
    rates = _bundled_rates()
    target = path or PRICING_OVERRIDE_PATH
    if not target.exists():
        return rates
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read pricing override contract: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("pricing override contract must be a JSON object")
    if payload.get("schema_version") != PRICING_SCHEMA_VERSION:
        raise ValueError("unsupported pricing override schema_version")
    contract_id = payload.get("contract_id")
    as_of = payload.get("as_of")
    source_url = payload.get("source_url")
    rows = payload.get("rates")
    if not all(isinstance(value, str) and value.strip() for value in (
        contract_id, as_of, source_url
    )):
        raise ValueError("pricing override requires contract_id, as_of, and source_url")
    if not isinstance(rows, list):
        raise ValueError("pricing override rates must be a list")
    seen: set[tuple[str, str]] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"pricing rate {index} must be an object")
        provider = str(row.get("provider", "")).strip().casefold()
        model = str(row.get("model", "")).strip()
        if provider not in {"anthropic", "openai"} or not model:
            raise ValueError(f"pricing rate {index} has invalid provider/model")
        key = (provider, model)
        if key in seen:
            raise ValueError(f"duplicate pricing override row for {provider}:{model}")
        seen.add(key)
        rates[key] = ModelRate(
            provider=provider,
            model=model,
            input_usd_per_million=_positive_decimal(
                row.get("input_usd_per_million"), "input_usd_per_million"
            ),
            output_usd_per_million=_positive_decimal(
                row.get("output_usd_per_million"), "output_usd_per_million"
            ),
            source_url=source_url.strip(),
            contract_id=contract_id.strip(),
            as_of=as_of.strip(),
        )
    return rates


def estimate_api_cost(
    *,
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    override_path: Path | None = None,
) -> CostEstimate:
    """Estimate standard API cost, returning a reason when unavailable."""
    normalized_provider = str(provider or "").strip().casefold()
    normalized_model = str(model or "").strip()
    if normalized_provider not in {"anthropic", "openai"} or not normalized_model:
        return CostEstimate(
            None,
            "provider_model_rate_not_configured",
            normalized_provider,
            normalized_model,
        )
    if (
        isinstance(input_tokens, bool)
        or isinstance(output_tokens, bool)
        or not isinstance(input_tokens, int)
        or not isinstance(output_tokens, int)
        or input_tokens < 0
        or output_tokens < 0
    ):
        return CostEstimate(
            None,
            "invalid_token_counts",
            normalized_provider,
            normalized_model,
        )
    try:
        rates = _load_rates(override_path)
    except ValueError:
        return CostEstimate(
            None,
            "pricing_contract_invalid",
            normalized_provider,
            normalized_model,
        )
    rate = rates.get((normalized_provider, normalized_model))
    if rate is None:
        return CostEstimate(
            None,
            "provider_model_rate_not_found",
            normalized_provider,
            normalized_model,
        )
    cost = (
        Decimal(input_tokens) * rate.input_usd_per_million
        + Decimal(output_tokens) * rate.output_usd_per_million
    ) / Decimal(1_000_000)
    return CostEstimate(
        estimated_cost_usd=float(cost.quantize(Decimal("0.000001"))),
        reason="standard_uncached_api_list_price",
        provider=normalized_provider,
        model=normalized_model,
        contract_id=rate.contract_id,
        contract_as_of=rate.as_of,
        source_url=rate.source_url,
        input_usd_per_million=float(rate.input_usd_per_million),
        output_usd_per_million=float(rate.output_usd_per_million),
    )
