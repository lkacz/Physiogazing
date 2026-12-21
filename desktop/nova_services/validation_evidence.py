"""Contracts for preregistered, comparator, and multi-site validation evidence.

This module provides the machinery needed to create credible evidence.  It
does not label bundled synthetic data as external and it cannot substitute for
an independent organization, outcome-data embargo, or public registry.
"""

from __future__ import annotations

import base64
import binascii
from datetime import UTC, datetime
import hashlib
import hmac
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable

from nova_services.report_writer import atomic_write_text


PROTOCOL_KIND = "supernova_external_validation_protocol"
CORPUS_KIND = "supernova_locked_comparator_corpus"
SITE_EVIDENCE_KIND = "supernova_site_validation_evidence"
SITE_SIGNATURE_ALGORITHM = "hmac-sha256"
_SITE_SIGNING_DOMAIN = b"supernova.validation.site-evidence.v1\0"
_FORBIDDEN_SITE_KEYS = frozenset({
    "participant",
    "participant_id",
    "patient",
    "patient_id",
    "subject",
    "subject_id",
    "raw_data",
    "source_path",
})


class ValidationEvidenceError(ValueError):
    """Raised when validation evidence violates a versioned contract."""


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationEvidenceError(f"cannot read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValidationEvidenceError(f"{path} must contain a JSON object")
    return value


def _write_object(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def _nonempty_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationEvidenceError(f"{field} must be a non-empty string")
    return value.strip()


def _positive_int(value: Any, field: str, *, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValidationEvidenceError(f"{field} must be an integer >= {minimum}")
    return value


def _parse_timestamp(value: Any, field: str) -> datetime:
    text = _nonempty_string(value, field)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValidationEvidenceError(f"{field} must be ISO-8601") from exc
    if parsed.tzinfo is None:
        raise ValidationEvidenceError(f"{field} must include a timezone")
    return parsed


def _safe_resolve(base: Path, raw_path: Any, field: str) -> Path:
    text = _nonempty_string(raw_path, field)
    relative = Path(text)
    if relative.is_absolute():
        raise ValidationEvidenceError(f"{field} must be relative")
    resolved_base = base.resolve()
    candidate = (resolved_base / relative).resolve()
    try:
        candidate.relative_to(resolved_base)
    except ValueError as exc:
        raise ValidationEvidenceError(f"{field} escapes its evidence directory") from exc
    if not candidate.is_file():
        raise ValidationEvidenceError(f"{field} does not exist: {text}")
    return candidate


def _relative_to_output(path: Path, output_path: Path) -> str:
    try:
        return path.resolve().relative_to(output_path.parent.resolve()).as_posix()
    except ValueError as exc:
        raise ValidationEvidenceError(
            f"evidence file {path} must be inside {output_path.parent}"
        ) from exc


def _finite_number(value: Any) -> bool:
    return type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max


def _metric_tolerances(metric: dict[str, Any]) -> tuple[float, float]:
    absolute = metric.get("absolute_tolerance", 0.0)
    relative = metric.get("relative_tolerance", 0.0)
    for tolerance in (absolute, relative):
        if not _finite_number(tolerance) or tolerance < 0:
            raise ValidationEvidenceError("metric tolerances must be finite and non-negative")
    return float(absolute), float(relative)


def _require_registered_tolerance(endpoint: dict[str, Any]) -> None:
    if "absolute_tolerance" not in endpoint and "relative_tolerance" not in endpoint:
        raise ValidationEvidenceError(
            f"Primary endpoint {endpoint['metric']!r} needs a registered numeric "
            "absolute_tolerance or relative_tolerance for automated comparison"
        )


def _validate_protocol_payload(payload: dict[str, Any], *, draft: bool) -> None:
    if payload.get("schema_version") != 1 or payload.get("kind") != PROTOCOL_KIND:
        raise ValidationEvidenceError("protocol must use schema_version 1 and its typed kind")
    _nonempty_string(payload.get("protocol_id"), "protocol_id")
    _nonempty_string(payload.get("version"), "version")
    _nonempty_string(payload.get("title"), "title")
    if draft and payload.get("status") != "draft":
        raise ValidationEvidenceError("only a draft protocol can be registered")
    if payload.get("outcome_data_accessed") is not False:
        raise ValidationEvidenceError(
            "protocol registration requires outcome_data_accessed=false"
        )
    hypotheses = payload.get("hypotheses")
    if not isinstance(hypotheses, list) or not hypotheses:
        raise ValidationEvidenceError("hypotheses must be a non-empty list")
    for index, hypothesis in enumerate(hypotheses):
        if not isinstance(hypothesis, dict):
            raise ValidationEvidenceError(f"hypotheses[{index}] must be an object")
        _nonempty_string(hypothesis.get("id"), f"hypotheses[{index}].id")
        _nonempty_string(
            hypothesis.get("statement"), f"hypotheses[{index}].statement"
        )
    endpoints = payload.get("primary_endpoints")
    if not isinstance(endpoints, list) or not endpoints:
        raise ValidationEvidenceError("primary_endpoints must be a non-empty list")
    metric_names: set[str] = set()
    for index, endpoint in enumerate(endpoints):
        if not isinstance(endpoint, dict):
            raise ValidationEvidenceError(f"primary_endpoints[{index}] must be an object")
        name = _nonempty_string(endpoint.get("metric"), f"primary_endpoints[{index}].metric")
        if name in metric_names:
            raise ValidationEvidenceError(f"duplicate primary endpoint: {name}")
        metric_names.add(name)
        if draft:
            _require_registered_tolerance(endpoint)
        _metric_tolerances(endpoint)
        _nonempty_string(
            endpoint.get("acceptance_rule"),
            f"primary_endpoints[{index}].acceptance_rule",
        )
    _nonempty_string(payload.get("analysis_plan"), "analysis_plan")
    _nonempty_string(payload.get("missing_data_policy"), "missing_data_policy")
    _positive_int(payload.get("target_sites"), "target_sites", minimum=2)
    _positive_int(
        payload.get("minimum_external_sites"),
        "minimum_external_sites",
        minimum=2,
    )
    if payload["minimum_external_sites"] > payload["target_sites"]:
        raise ValidationEvidenceError(
            "minimum_external_sites cannot exceed target_sites"
        )
    comparator = payload.get("comparator")
    if not isinstance(comparator, dict):
        raise ValidationEvidenceError("comparator must be an object")
    _nonempty_string(comparator.get("name"), "comparator.name")
    _nonempty_string(comparator.get("version"), "comparator.version")
    if comparator.get("independent_required") is not True:
        raise ValidationEvidenceError("comparator.independent_required must be true")
    if any(key in payload for key in ("results", "outcomes", "effect_estimates")):
        raise ValidationEvidenceError("a preregistration cannot contain outcome results")


def register_external_validation_protocol(
    draft_path: Path,
    output_path: Path,
    *,
    registry_uri: str,
    registration_id: str,
    registered_by: str,
) -> dict[str, Any]:
    """Freeze a protocol before outcome access and write an immutable record."""
    if output_path.exists():
        raise ValidationEvidenceError(
            f"registered protocol already exists and will not be overwritten: {output_path}"
        )
    payload = _read_object(draft_path)
    _validate_protocol_payload(payload, draft=True)
    registry = _nonempty_string(registry_uri, "registry_uri")
    if not registry.startswith("https://"):
        raise ValidationEvidenceError("registry_uri must be an HTTPS external registry")
    frozen = dict(payload)
    frozen.update({
        "status": "registered",
        "registered_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "registry_uri": registry,
        "registration_id": _nonempty_string(registration_id, "registration_id"),
        "registered_by": _nonempty_string(registered_by, "registered_by"),
    })
    digest_payload = dict(frozen)
    frozen["protocol_sha256"] = hashlib.sha256(
        canonical_json_bytes(digest_payload)
    ).hexdigest()
    _write_object(output_path, frozen)
    return frozen


def verify_registered_protocol(path: Path) -> dict[str, Any]:
    payload = _read_object(path)
    _validate_protocol_payload(payload, draft=False)
    if payload.get("status") != "registered":
        raise ValidationEvidenceError("protocol status must be registered")
    _parse_timestamp(payload.get("registered_at"), "registered_at")
    registry = _nonempty_string(payload.get("registry_uri"), "registry_uri")
    if not registry.startswith("https://"):
        raise ValidationEvidenceError("registry_uri must be HTTPS")
    _nonempty_string(payload.get("registration_id"), "registration_id")
    digest = payload.get("protocol_sha256")
    unsigned = dict(payload)
    unsigned.pop("protocol_sha256", None)
    expected = hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest()
    if not isinstance(digest, str) or not hmac.compare_digest(digest, expected):
        raise ValidationEvidenceError("registered protocol digest does not match")
    return payload


def _check_registered_comparisons(protocol: dict[str, Any], corpus: dict[str, Any]) -> None:
    """Check both newly built and previously frozen locks against their protocol."""
    origin = corpus.get("origin")
    comparator = protocol["comparator"]
    if not isinstance(origin, dict):
        raise ValidationEvidenceError("corpus origin must be an object")
    if (
        origin.get("comparator_name") != comparator["name"].strip()
        or origin.get("comparator_version") != comparator["version"].strip()
    ):
        raise ValidationEvidenceError(
            "corpus comparator name/version differs from registered protocol"
        )

    required = {}
    for endpoint in protocol["primary_endpoints"]:
        _require_registered_tolerance(endpoint)
        required[endpoint["metric"].strip()] = _metric_tolerances(endpoint)
    cases = corpus.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValidationEvidenceError("cases must be a non-empty list")
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get("metrics"), list):
            raise ValidationEvidenceError("each corpus case needs a list of metrics")
        seen = set()
        for metric in case["metrics"]:
            if not isinstance(metric, dict):
                raise ValidationEvidenceError("metric definitions must be objects")
            name = _nonempty_string(metric.get("name"), "metric.name")
            if name in seen:
                raise ValidationEvidenceError(f"duplicate metric {name!r} in case {case.get('case_id')!r}")
            seen.add(name)
            tolerances = _metric_tolerances(metric)
            if name in required and required[name] != tolerances:
                raise ValidationEvidenceError(f"{name!r} differs from the registered tolerances")
        missing = required.keys() - seen
        if missing:
            raise ValidationEvidenceError(
                f"case {case.get('case_id')!r} omits registered primary endpoints: {sorted(missing)}"
            )


def lock_comparator_corpus(spec_path: Path, output_path: Path) -> dict[str, Any]:
    """Hash-lock input and independent comparator artifacts from a corpus spec."""
    if output_path.exists():
        raise ValidationEvidenceError(
            f"locked corpus already exists and will not be overwritten: {output_path}"
        )
    spec = _read_object(spec_path)
    if spec.get("schema_version") != 1:
        raise ValidationEvidenceError("corpus spec schema_version must be 1")
    corpus_id = _nonempty_string(spec.get("corpus_id"), "corpus_id")
    corpus_version = _nonempty_string(spec.get("corpus_version"), "corpus_version")
    origin = spec.get("origin")
    if not isinstance(origin, dict):
        raise ValidationEvidenceError("origin must be an object")
    classification = _nonempty_string(origin.get("classification"), "origin.classification")
    if classification not in {"external", "internal_synthetic"}:
        raise ValidationEvidenceError(
            "origin.classification must be external or internal_synthetic"
        )
    organization = _nonempty_string(origin.get("organization"), "origin.organization")
    comparator_name = _nonempty_string(
        origin.get("comparator_name"), "origin.comparator_name"
    )
    comparator_version = _nonempty_string(
        origin.get("comparator_version"), "origin.comparator_version"
    )
    independent = origin.get("independent") is True
    if classification == "external" and not independent:
        raise ValidationEvidenceError(
            "an external comparator corpus must declare independent=true"
        )
    protocol_path = _safe_resolve(
        spec_path.parent,
        spec.get("registered_protocol_path"),
        "registered_protocol_path",
    )
    protocol = verify_registered_protocol(protocol_path)

    raw_cases = spec.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValidationEvidenceError("cases must be a non-empty list")
    case_ids: set[str] = set()
    cases: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_cases):
        if not isinstance(raw, dict):
            raise ValidationEvidenceError(f"cases[{index}] must be an object")
        case_id = _nonempty_string(raw.get("case_id"), f"cases[{index}].case_id")
        if case_id in case_ids:
            raise ValidationEvidenceError(f"duplicate case_id: {case_id}")
        case_ids.add(case_id)
        input_path = _safe_resolve(
            spec_path.parent, raw.get("input_path"), f"cases[{index}].input_path"
        )
        comparator_path = _safe_resolve(
            spec_path.parent,
            raw.get("comparator_output_path"),
            f"cases[{index}].comparator_output_path",
        )
        metrics = raw.get("metrics")
        if not isinstance(metrics, list) or not metrics:
            raise ValidationEvidenceError(f"cases[{index}].metrics must be a list")
        normalized_metrics: list[dict[str, Any]] = []
        for metric_index, metric in enumerate(metrics):
            if not isinstance(metric, dict):
                raise ValidationEvidenceError("metric definitions must be objects")
            name = _nonempty_string(
                metric.get("name"),
                f"cases[{index}].metrics[{metric_index}].name",
            )
            absolute, relative = _metric_tolerances(metric)
            normalized_metrics.append({
                "name": name,
                "absolute_tolerance": absolute,
                "relative_tolerance": relative,
            })
        cases.append({
            "case_id": case_id,
            "input": {
                "path": _relative_to_output(input_path, output_path),
                "bytes": input_path.stat().st_size,
                "sha256": sha256_file(input_path),
            },
            "comparator_output": {
                "path": _relative_to_output(comparator_path, output_path),
                "bytes": comparator_path.stat().st_size,
                "sha256": sha256_file(comparator_path),
            },
            "metrics": normalized_metrics,
        })

    locked = {
        "schema_version": 1,
        "kind": CORPUS_KIND,
        "corpus_id": corpus_id,
        "corpus_version": corpus_version,
        "locked": True,
        "locked_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "origin": {
            "classification": classification,
            "organization": organization,
            "independent": independent,
            "comparator_name": comparator_name,
            "comparator_version": comparator_version,
            "license": _nonempty_string(origin.get("license"), "origin.license"),
        },
        "registered_protocol": {
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": protocol["protocol_sha256"],
            "path": _relative_to_output(protocol_path, output_path),
        },
        "cases": cases,
    }
    _check_registered_comparisons(protocol, locked)
    locked["lock_sha256"] = hashlib.sha256(canonical_json_bytes(locked)).hexdigest()
    _write_object(output_path, locked)
    return locked


def verify_locked_comparator_corpus(path: Path) -> dict[str, Any]:
    payload = _read_object(path)
    if (
        payload.get("schema_version") != 1
        or payload.get("kind") != CORPUS_KIND
        or payload.get("locked") is not True
    ):
        raise ValidationEvidenceError("invalid locked comparator corpus header")
    lock_digest = payload.get("lock_sha256")
    unsigned = dict(payload)
    unsigned.pop("lock_sha256", None)
    expected_lock = hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest()
    if not isinstance(lock_digest, str) or not hmac.compare_digest(
        lock_digest, expected_lock
    ):
        raise ValidationEvidenceError("locked corpus digest does not match")
    protocol_ref = payload.get("registered_protocol")
    if not isinstance(protocol_ref, dict):
        raise ValidationEvidenceError("registered_protocol must be an object")
    protocol_path = _safe_resolve(
        path.parent, protocol_ref.get("path"), "registered_protocol.path"
    )
    protocol = verify_registered_protocol(protocol_path)
    if protocol.get("protocol_sha256") != protocol_ref.get("protocol_sha256"):
        raise ValidationEvidenceError("registered protocol hash mismatch")
    if protocol["protocol_id"] != protocol_ref.get("protocol_id"):
        raise ValidationEvidenceError("registered protocol ID mismatch")
    _check_registered_comparisons(protocol, payload)
    for index, case in enumerate(payload.get("cases", [])):
        if not isinstance(case, dict):
            raise ValidationEvidenceError(f"cases[{index}] must be an object")
        for role in ("input", "comparator_output"):
            artifact = case.get(role)
            if not isinstance(artifact, dict):
                raise ValidationEvidenceError(f"cases[{index}].{role} must be an object")
            artifact_path = _safe_resolve(
                path.parent,
                artifact.get("path"),
                f"cases[{index}].{role}.path",
            )
            if artifact_path.stat().st_size != artifact.get("bytes"):
                raise ValidationEvidenceError(f"cases[{index}].{role} size mismatch")
            if sha256_file(artifact_path) != artifact.get("sha256"):
                raise ValidationEvidenceError(f"cases[{index}].{role} hash mismatch")
    return payload


def compare_locked_corpus(
    corpus_path: Path,
    actual_results_dir: Path,
) -> dict[str, Any]:
    """Compare top-level numeric JSON metrics against locked comparator output."""
    corpus = verify_locked_comparator_corpus(corpus_path)
    comparisons: list[dict[str, Any]] = []
    for case in corpus["cases"]:
        case_id = case["case_id"]
        expected_path = _safe_resolve(
            corpus_path.parent,
            case["comparator_output"]["path"],
            f"{case_id}.comparator_output.path",
        )
        actual_path = (actual_results_dir / f"{case_id}.json").resolve()
        if not actual_path.is_file():
            comparisons.extend({
                "case_id": case_id,
                "metric": metric["name"],
                "passed": False,
                "reason": "actual_result_missing",
            } for metric in case["metrics"])
            continue
        expected = _read_object(expected_path)
        actual = _read_object(actual_path)
        for metric in case["metrics"]:
            name = metric["name"]
            expected_value = expected.get(name)
            actual_value = actual.get(name)
            difference = limit = None
            passed = False
            reason = "non_numeric_or_missing_metric"
            if _finite_number(expected_value) and _finite_number(actual_value):
                absolute, relative = _metric_tolerances(metric)
                difference = abs(float(actual_value) - float(expected_value))
                limit = absolute + relative * abs(float(expected_value))
                if math.isfinite(difference) and math.isfinite(limit):
                    passed = difference <= limit
                    reason = None
                else:
                    difference = limit = None
                    reason = "comparison_out_of_numeric_range"
            comparisons.append({
                "case_id": case_id,
                "metric": name,
                "expected": expected_value,
                "actual": actual_value,
                "absolute_difference": difference,
                "acceptance_limit": limit,
                "passed": passed,
                "reason": reason,
            })
    failed = sum(not item["passed"] for item in comparisons)
    return {
        "schema_version": 1,
        "kind": "supernova_locked_comparator_comparison_report",
        "generated_at": datetime.now(UTC).isoformat(),
        "corpus_id": corpus["corpus_id"],
        "corpus_version": corpus["corpus_version"],
        "corpus_lock_sha256": corpus["lock_sha256"],
        "protocol_id": corpus["registered_protocol"]["protocol_id"],
        "origin": corpus["origin"],
        "results": {
            "total": len(comparisons),
            "passed": len(comparisons) - failed,
            "failed": failed,
        },
        "comparisons": comparisons,
        "status": "ok" if comparisons and failed == 0 else "failed",
    }


def _find_forbidden_key(value: Any) -> str | None:
    if isinstance(value, dict):
        for key, item in value.items():
            normalized = str(key).strip().casefold()
            if normalized in _FORBIDDEN_SITE_KEYS:
                return str(key)
            nested = _find_forbidden_key(item)
            if nested:
                return nested
    elif isinstance(value, list):
        for item in value:
            nested = _find_forbidden_key(item)
            if nested:
                return nested
    return None


def _validate_site_payload(payload: dict[str, Any]) -> None:
    if (
        payload.get("schema_version") != 1
        or payload.get("kind") != SITE_EVIDENCE_KIND
    ):
        raise ValidationEvidenceError("invalid site evidence header")
    for field in (
        "site_id",
        "protocol_id",
        "protocol_sha256",
        "corpus_id",
        "corpus_lock_sha256",
    ):
        _nonempty_string(payload.get(field), field)
    _parse_timestamp(payload.get("generated_at"), "generated_at")
    results = payload.get("results")
    if not isinstance(results, dict):
        raise ValidationEvidenceError("results must be an object")
    total = _positive_int(results.get("total"), "results.total")
    passed = _positive_int(results.get("passed"), "results.passed", minimum=0)
    failed = _positive_int(results.get("failed"), "results.failed", minimum=0)
    if passed + failed != total:
        raise ValidationEvidenceError("site result counts do not add up")
    forbidden = _find_forbidden_key(payload)
    if forbidden:
        raise ValidationEvidenceError(
            f"site evidence contains forbidden participant-level field: {forbidden}"
        )


def sign_site_validation_evidence(
    payload: dict[str, Any],
    *,
    key_id: str,
    secret: bytes,
) -> dict[str, Any]:
    """Sign aggregate-only evidence for one validation site."""
    if len(secret) < 32:
        raise ValidationEvidenceError("site signing secret must contain at least 32 bytes")
    unsigned = dict(payload)
    unsigned.pop("signature", None)
    _validate_site_payload(unsigned)
    signature = hmac.new(
        secret,
        _SITE_SIGNING_DOMAIN + canonical_json_bytes(unsigned),
        hashlib.sha256,
    ).hexdigest()
    signed = dict(unsigned)
    signed["signature"] = {
        "algorithm": SITE_SIGNATURE_ALGORITHM,
        "key_id": _nonempty_string(key_id, "key_id"),
        "signature_hex": signature,
    }
    return signed


def load_site_trust_store(path: Path) -> dict[str, dict[str, Any]]:
    payload = _read_object(path)
    if payload.get("schema_version") != 1 or not isinstance(payload.get("sites"), list):
        raise ValidationEvidenceError("invalid site trust store")
    sites: dict[str, dict[str, Any]] = {}
    for index, site in enumerate(payload["sites"]):
        if not isinstance(site, dict):
            raise ValidationEvidenceError(f"sites[{index}] must be an object")
        site_id = _nonempty_string(site.get("site_id"), f"sites[{index}].site_id")
        if site_id in sites:
            raise ValidationEvidenceError(f"duplicate trusted site: {site_id}")
        try:
            secret = base64.b64decode(site.get("secret_base64"), validate=True)
        except (TypeError, ValueError, binascii.Error) as exc:
            raise ValidationEvidenceError(f"invalid secret for site {site_id}") from exc
        if len(secret) < 32:
            raise ValidationEvidenceError(f"secret for site {site_id} is too short")
        sites[site_id] = {
            "site_id": site_id,
            "organization": _nonempty_string(
                site.get("organization"), f"sites[{index}].organization"
            ),
            "external": site.get("external") is True,
            "key_id": _nonempty_string(site.get("key_id"), f"sites[{index}].key_id"),
            "secret": secret,
        }
    return sites


def verify_site_validation_evidence(
    payload: dict[str, Any],
    trusted_sites: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    unsigned = dict(payload)
    signature = unsigned.pop("signature", None)
    _validate_site_payload(unsigned)
    site_id = unsigned["site_id"]
    trust = trusted_sites.get(site_id)
    if trust is None:
        raise ValidationEvidenceError(f"site is not trusted: {site_id}")
    if not isinstance(signature, dict):
        raise ValidationEvidenceError("site evidence signature is missing")
    if (
        signature.get("algorithm") != SITE_SIGNATURE_ALGORITHM
        or signature.get("key_id") != trust["key_id"]
    ):
        raise ValidationEvidenceError("site evidence signature metadata mismatch")
    expected = hmac.new(
        trust["secret"],
        _SITE_SIGNING_DOMAIN + canonical_json_bytes(unsigned),
        hashlib.sha256,
    ).hexdigest()
    actual = signature.get("signature_hex")
    if not isinstance(actual, str) or not hmac.compare_digest(actual, expected):
        raise ValidationEvidenceError("site evidence signature does not match")
    return {
        **unsigned,
        "organization": trust["organization"],
        "external": trust["external"],
        "key_id": trust["key_id"],
    }


def aggregate_multisite_evidence(
    bundle_paths: Iterable[Path],
    trust_store_path: Path,
    *,
    registered_protocol_path: Path,
    corpus_lock_path: Path,
    minimum_sites: int = 2,
    minimum_external_sites: int = 2,
) -> dict[str, Any]:
    """Verify and aggregate compatible, signed site-level result counts."""
    minimum_sites = _positive_int(minimum_sites, "minimum_sites", minimum=2)
    minimum_external_sites = _positive_int(
        minimum_external_sites, "minimum_external_sites", minimum=2
    )
    protocol = verify_registered_protocol(registered_protocol_path)
    corpus = verify_locked_comparator_corpus(corpus_lock_path)
    registered = corpus["registered_protocol"]
    for field in ("protocol_id", "protocol_sha256"):
        if registered[field] != protocol[field]:
            raise ValidationEvidenceError(f"corpus {field} differs from the registered protocol")
    expected_comparisons = sum(len(case["metrics"]) for case in corpus["cases"])
    minimum_external_sites = max(minimum_external_sites, protocol["minimum_external_sites"])
    trusted_sites = load_site_trust_store(trust_store_path)
    verified = [
        verify_site_validation_evidence(_read_object(path), trusted_sites)
        for path in bundle_paths
    ]
    if len(verified) < minimum_sites:
        raise ValidationEvidenceError(
            f"at least {minimum_sites} signed site bundles are required"
        )
    site_ids = [item["site_id"] for item in verified]
    if len(set(site_ids)) != len(site_ids):
        raise ValidationEvidenceError("duplicate site evidence bundle")
    identity = {
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol["protocol_sha256"],
        "corpus_id": corpus["corpus_id"],
        "corpus_lock_sha256": corpus["lock_sha256"],
    }
    for site in verified:
        for field, expected in identity.items():
            if site[field] != expected:
                raise ValidationEvidenceError(
                    f"site {site['site_id']!r} {field} differs from verified evidence"
                )
    comparison_counts_match = all(site["results"]["total"] == expected_comparisons for site in verified)
    external_count = sum(item["external"] for item in verified)
    totals = {
        key: sum(item["results"][key] for item in verified)
        for key in ("total", "passed", "failed")
    }
    requirements_met = (
        len(verified) >= minimum_sites
        and external_count >= minimum_external_sites
        and comparison_counts_match
        and totals["failed"] == 0
    )
    return {
        "schema_version": 1,
        "kind": "supernova_multisite_validation_report",
        "generated_at": datetime.now(UTC).isoformat(),
        "status": "ok" if requirements_met else "failed",
        **identity,
        "expected_comparisons_per_site": expected_comparisons,
        "comparison_counts_match": comparison_counts_match,
        "site_count": len(verified),
        "external_site_count": external_count,
        "minimum_sites": minimum_sites,
        "minimum_external_sites": minimum_external_sites,
        "results": totals,
        "sites": [{
            "site_id": item["site_id"],
            "organization": item["organization"],
            "external": item["external"],
            "key_id": item["key_id"],
            "results": item["results"],
            "comparison_count_matches": item["results"]["total"] == expected_comparisons,
        } for item in verified],
    }
