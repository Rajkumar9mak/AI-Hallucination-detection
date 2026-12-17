"""
Optional LLM-based secondary claim verifier using the shared Gemini client.

Evaluates a claim strictly against supplied retrieved evidence, produces
structured reasoning and explicit uncertainty notes, and treats Gemini strictly
as a secondary opinion (never overriding NLI/factual verification failures).
"""

import json
import logging
import re
from typing import Optional

from config.settings import Verdict

logger = logging.getLogger(__name__)


_LLM_VERIFY_PROMPT = """You are a careful secondary claim verifier. Evaluate the CLAIM strictly against the provided EVIDENCE passages.

CLAIM: {claim}

EVIDENCE:
{evidence}

Operational labels:
- SUPPORTED: Provided evidence directly supports the complete claim.
- CONTRADICTED: Provided evidence directly conflicts with the claim.
- PARTIALLY SUPPORTED: Evidence supports some factual part(s) of the claim while other factual part(s) remain unsupported or conflict.
- INSUFFICIENT EVIDENCE: Provided evidence does not contain enough information to confirm or refute the claim (does NOT mean false).
- NOT VERIFIABLE: The claim is subjective, speculative, or cannot be verified using factual evidence.

Rules:
1. Base your reasoning strictly on the supplied EVIDENCE passages (cite passage numbers like [1]).
2. Do NOT rely on unverified external memory or invent missing facts.
3. Explicitly state any uncertainty or missing details.

Respond ONLY with a valid JSON object using these keys:
{{
  "verdict": "SUPPORTED | CONTRADICTED | PARTIALLY SUPPORTED | INSUFFICIENT EVIDENCE | NOT VERIFIABLE",
  "reasoning": "concise explanation citing passage numbers",
  "uncertainty": "what remains uncertain or unestablished, or 'None'"
}}"""


_LABEL_NORMALIZATION = {
    "SUPPORTED": Verdict.SUPPORTED,
    "CONTRADICTED": Verdict.CONTRADICTED,
    "PARTIALLY SUPPORTED": Verdict.PARTIALLY_SUPPORTED,
    "PARTIALLY_SUPPORTED": Verdict.PARTIALLY_SUPPORTED,
    "INSUFFICIENT EVIDENCE": Verdict.INSUFFICIENT,
    "INSUFFICIENT_EVIDENCE": Verdict.INSUFFICIENT,
    "NOT VERIFIABLE": Verdict.NOT_VERIFIABLE,
    "NOT_VERIFIABLE": Verdict.NOT_VERIFIABLE,
}


def _parse_llm_verdict(raw: str) -> tuple[str, str, str]:
    """
    Parse structured JSON or line-based verdict output into
    ``(verdict_label, reasoning, uncertainty)``.
    """
    cleaned = (raw or "").strip()
    # Attempt JSON extraction (handling optional markdown code fences)
    json_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if json_match:
        try:
            payload = json.loads(json_match.group(0))
            if isinstance(payload, dict):
                raw_label = str(payload.get("verdict", "")).upper().strip()
                mapped = _LABEL_NORMALIZATION.get(raw_label)
                if mapped is None:
                    if "PARTIAL" in raw_label:
                        mapped = Verdict.PARTIALLY_SUPPORTED
                    elif "NOT VERIFIABLE" in raw_label or "UNVERIFIABLE" in raw_label:
                        mapped = Verdict.NOT_VERIFIABLE
                    elif "CONTRADICT" in raw_label:
                        mapped = Verdict.CONTRADICTED
                    elif "INSUFFICIENT" in raw_label:
                        mapped = Verdict.INSUFFICIENT
                    elif "SUPPORTED" in raw_label:
                        mapped = Verdict.SUPPORTED
                    else:
                        mapped = Verdict.INSUFFICIENT
                reasoning = str(payload.get("reasoning") or payload.get("explanation") or "").strip()
                uncertainty = str(payload.get("uncertainty") or "").strip()
                return mapped, reasoning, uncertainty
        except (ValueError, TypeError):
            pass

    # Fallback plain-text parsing
    lines = cleaned.split("\n", 1)
    first_line = lines[0].strip().upper()
    explanation = lines[1].strip() if len(lines) > 1 else ""

    if "PARTIALLY SUPPORTED" in first_line:
        return Verdict.PARTIALLY_SUPPORTED, explanation, ""
    if "NOT VERIFIABLE" in first_line or "UNVERIFIABLE" in first_line:
        return Verdict.NOT_VERIFIABLE, explanation, "Model marked claim not verifiable."
    if "SUPPORTED" in first_line and "INSUFFICIENT" not in first_line:
        return Verdict.SUPPORTED, explanation, ""
    if "CONTRADICTED" in first_line or "CONTRADICT" in first_line:
        return Verdict.CONTRADICTED, explanation, ""
    if "INSUFFICIENT" in first_line:
        return Verdict.INSUFFICIENT, explanation, explanation

    logger.warning("Could not parse structured LLM verdict from: %s", first_line[:80])
    return Verdict.INSUFFICIENT, cleaned, "Unable to parse structured Gemini verdict label."


def verify_claim_with_llm(
    claim: str,
    evidence_chunks: list[dict],
    model_name: str = "gemini-3.8-flash",
    api_key: Optional[str] = None,
) -> dict:
    """
    Verify a claim using Gemini as an optional secondary judge anchored strictly in evidence.
    """
    if not evidence_chunks:
        return {
            "verdict": Verdict.INSUFFICIENT,
            "explanation": "No evidence was supplied for secondary Gemini verification.",
            "uncertainty": "Missing retrieved evidence passages.",
            "claim": claim,
            "evidence": [],
            "model": model_name,
            "verification_status": "verified",
            "unverified": False,
            "error": None,
            "error_type": None,
        }

    evidence_text = "\n\n".join(
        f"[{i + 1}] (Source: {c.get('source_name', '?')}, "
        f"Page: {c.get('page_number', '?')})\n{c.get('text', '')}"
        for i, c in enumerate(evidence_chunks)
    )

    from generation.gemini_client import call_gemini_text

    prompt = _LLM_VERIFY_PROMPT.format(claim=claim, evidence=evidence_text)
    res = call_gemini_text(
        prompt=prompt,
        model_name=model_name,
        api_key=api_key,
        temperature=0.0,
        max_tokens=320,
    )
    if not res["ok"] or not res["text"]:
        err_msg = res.get("error") or "LLM verification failed."
        return {
            "verdict": Verdict.INSUFFICIENT,
            "explanation": f"Secondary Gemini verifier unavailable: {err_msg}",
            "uncertainty": err_msg,
            "claim": claim,
            "evidence": evidence_chunks,
            "model": "none" if res.get("error_type") in ("missing_api_key", "sdk_missing") else model_name,
            "verification_status": "error",
            "unverified": True,
            "error": err_msg,
            "error_type": res.get("error_type"),
        }

    raw = res["text"]
    verdict, reasoning, uncertainty = _parse_llm_verdict(raw)

    return {
        "verdict": verdict,
        "explanation": reasoning or raw,
        "uncertainty": uncertainty,
        "claim": claim,
        "evidence": evidence_chunks,
        "model": model_name,
        "verification_status": "verified",
        "unverified": False,
        "error": None,
        "error_type": None,
        "raw_response": raw,
    }
