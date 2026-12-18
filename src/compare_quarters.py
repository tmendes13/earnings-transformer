import json
import re
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

MIN_SENTENCES_PER_DOC = 20
LOW_CONFIDENCE_SENTENCE_THRESHOLD = 30
MIN_QUARTER_GAP_DAYS = 60
MAX_QUARTER_GAP_DAYS = 120

PR_ANNOUNCEMENT_PATTERNS = [
    r"\b(announced|partnered|collaboration|introduced|launched|reinvented|unveiled|showcasing)\b",
    r"\b(benchmark|mlperf|world record|award)\b",
]

EVIDENCE_WEIGHTS = {
    "financial_result": 1.5,
    "guidance": 1.5,
    "balance_sheet": 1.3,
    "risk": 1.4,
    "announcement": 0.6,
}

def classify_evidence_type(sent: str, label: str) -> str:
    lower = sent.lower()
    if any(k in lower for k in ["expect", "guidance", "outlook", "forecast", "full year", "fourth quarter", "next quarter"]):
        return "guidance"
    if any(k in lower for k in ["cash", "debt", "repurchase", "buyback", "liquidity", "inventory", "receivable", "dso", "lease", "commitments", "balance sheet"]):
        return "balance_sheet"
    if label == "negative" and any(k in lower for k in ["risk", "headwind", "default", "exposure", "adverse", "uncertainty", "decline", "decreased", "down from", "concern"]):
        return "risk"
    if any(k in lower for k in ["revenue", "margin", "earnings", "eps", "profit", "ebitda", "operating income", "operating expenses", "free cash flow", "year over year", "year-over-year", "sequentially"]):
        return "financial_result"
    if any(re.search(pat, lower) for pat in PR_ANNOUNCEMENT_PATTERNS):
        return "announcement"
    return "financial_result"

def normalize_for_comparison(text: str) -> str:
    t = text.lower()
    t = re.sub(r"\$?\d+(\.\d+)?\s*(billion|million|thousand|%|percent)?", "<num>", t)
    t = re.sub(r"\b(first|second|third|fourth|q[1-4])\b", "<q>", t)
    return t

def is_similar(sent_a: str, sent_b: str, threshold: float = 0.65) -> bool:
    return SequenceMatcher(None, normalize_for_comparison(sent_a), normalize_for_comparison(sent_b)).ratio() >= threshold

def has_similar_match(target: str, pool: list[str], threshold: float = 0.65) -> bool:
    return any(is_similar(target, candidate, threshold) for candidate in pool)

def classify_direction(delta: float, is_low_confidence: bool) -> str:
    if is_low_confidence:
        return "low_confidence"
    abs_d = abs(delta)
    if abs_d < 0.03:
        return "stable"
    elif abs_d <= 0.08:
        return "slight_improvement" if delta > 0 else "slight_deterioration"
    else:
        return "material_improvement" if delta > 0 else "material_deterioration"

def enrich_and_rank_evidence(items: list[dict], label: str) -> list[dict]:
    enriched = []
    for x in items:
        ev_type = classify_evidence_type(x["sentence"], label)
        weight = EVIDENCE_WEIGHTS[ev_type]
        weighted_score = round(x["prob"] * weight, 4)
        enriched.append({
            "type": ev_type,
            "prob": x["prob"],
            "weighted_score": weighted_score,
            "sentence": x["sentence"],
        })
    return sorted(enriched, key=lambda item: item["weighted_score"], reverse=True)

def compare_quarters(current_report: dict, previous_report: dict) -> dict:
    curr_meta = current_report["metadata"]
    prev_meta = previous_report["metadata"]
    exhibit = curr_meta["exhibit"]

    curr_date_str = curr_meta["filing_date"]
    prev_date_str = prev_meta["filing_date"]
    days_apart = (
        datetime.strptime(curr_date_str, "%Y-%m-%d")
        - datetime.strptime(prev_date_str, "%Y-%m-%d")
    ).days

    base_header = {
        "company": curr_meta["company"],
        "exhibit": exhibit,
        "current_filing_date": curr_date_str,
        "previous_filing_date": prev_date_str,
        "days_apart": days_apart,
        "model_name": curr_meta["model_name"],
    }

    # Guardrail 1: Validar janela temporal (~1 trimestre = 60 a 120 dias)
    if not (MIN_QUARTER_GAP_DAYS <= days_apart <= MAX_QUARTER_GAP_DAYS):
        return {
            **base_header,
            "status": "invalid_document_pair",
            "reason": f"Filing gap of {days_apart} days is outside expected quarterly window ({MIN_QUARTER_GAP_DAYS}-{MAX_QUARTER_GAP_DAYS} days).",
            "sections": {},
        }

    curr_sections = current_report.get("sections", {})
    prev_sections = previous_report.get("sections", {})

    # Guardrail 2: Validar número mínimo de frases em ambos os documentos
    curr_total_sents = sum(s.get("sentence_count", 0) for s in curr_sections.values())
    prev_total_sents = sum(s.get("sentence_count", 0) for s in prev_sections.values())

    if curr_total_sents < MIN_SENTENCES_PER_DOC or prev_total_sents < MIN_SENTENCES_PER_DOC:
        return {
            **base_header,
            "status": "invalid_document_pair",
            "reason": f"Insufficient prose sentences ({curr_total_sents} current vs {prev_total_sents} previous; minimum {MIN_SENTENCES_PER_DOC} required).",
            "sections": {},
        }

    comparison = {**base_header, "status": "valid", "sections": {}}

    for section, curr_data in curr_sections.items():
        prev_data = prev_sections.get(section)
        if not prev_data:
            comparison["sections"][section] = {"status": "no_previous_section_data"}
            continue

        curr_n = curr_data["sentence_count"]
        prev_n = prev_data["sentence_count"]
        curr_counts = curr_data["label_counts"]
        prev_counts = prev_data["label_counts"]

        delta_pos = curr_counts["positive"] - prev_counts["positive"]
        delta_neg = curr_counts["negative"] - prev_counts["negative"]

        # Guardrail 3: Baixa confiança se o documento for curto (<30 frases) ou se a mudança depender de <= 3 frases
        is_low_conf = (
            min(curr_n, prev_n) < LOW_CONFIDENCE_SENTENCE_THRESHOLD
            or (abs(delta_pos) + abs(delta_neg)) <= 3
        )

        delta_tone = round(curr_data["net_tone"] - prev_data["net_tone"], 4)
        direction = classify_direction(delta_tone, is_low_conf)

        # Proporções (%) para evitar distorção quando o tamanho do documento muda (ex: NFLX 120 -> 84)
        proportions = {}
        for lbl in ("positive", "neutral", "negative"):
            curr_pct = round(curr_counts[lbl] / max(curr_n, 1), 4)
            prev_pct = round(prev_counts[lbl] / max(prev_n, 1), 4)
            proportions[lbl] = {
                "current": curr_pct,
                "previous": prev_pct,
                "delta": round(curr_pct - prev_pct, 4),
            }

        prev_neg_texts = [x["sentence"] for x in prev_data.get("evidence_negative", [])]
        raw_new_negs = [
            x for x in curr_data.get("evidence_negative", [])
            if x["prob"] >= 0.50 and not has_similar_match(x["sentence"], prev_neg_texts)
        ]
        new_negatives = enrich_and_rank_evidence(raw_new_negs, "negative")

        prev_pos_texts = [x["sentence"] for x in prev_data.get("evidence_positive", [])]
        raw_new_pos = [
            x for x in curr_data.get("evidence_positive", [])
            if x["prob"] >= 0.50 and not has_similar_match(x["sentence"], prev_pos_texts)
        ]
        new_positives = enrich_and_rank_evidence(raw_new_pos, "positive")

        disappeared_positives = []
        if exhibit != "99.1":
            curr_pos_texts = [x["sentence"] for x in curr_data.get("evidence_positive", [])]
            raw_disappeared = [
                x for x in prev_data.get("evidence_positive", [])
                if x["prob"] >= 0.50 and not has_similar_match(x["sentence"], curr_pos_texts)
            ]
            disappeared_positives = [
                x for x in enrich_and_rank_evidence(raw_disappeared, "positive")
                if x["type"] != "announcement"
            ]

        comparison["sections"][section] = {
            "direction": direction,
            "confidence": "low" if is_low_conf else "high",
            "net_tone": {
                "current": curr_data["net_tone"],
                "previous": prev_data["net_tone"],
                "delta": delta_tone,
            },
            "sentence_counts": {
                "current": curr_n,
                "previous": prev_n,
                "delta": curr_n - prev_n,
            },
            "label_counts": {
                "positive": {"current": curr_counts["positive"], "previous": prev_counts["positive"], "delta": delta_pos},
                "neutral": {"current": curr_counts["neutral"], "previous": prev_counts["neutral"], "delta": curr_counts["neutral"] - prev_counts["neutral"]},
                "negative": {"current": curr_counts["negative"], "previous": prev_counts["negative"], "delta": delta_neg},
            },
            "label_proportions": proportions,
            "new_negative_evidence": new_negatives,
            "new_positive_evidence": new_positives,
            "disappeared_positive_evidence": disappeared_positives,
        }

    return comparison

def build_combined_verdict(qoq_by_exhibit: dict[str, dict]) -> dict:
    valid_exhibits = {
        ex: data for ex, data in qoq_by_exhibit.items()
        if data.get("status") == "valid"
    }

    if not valid_exhibits:
        reasons = {ex: d.get("reason", "unavailable") for ex, d in qoq_by_exhibit.items()}
        return {
            "signal": "invalid_document_pair",
            "summary": "Comparison rejected by quality guardrails.",
            "details": reasons,
        }

    pr = valid_exhibits.get("99.1", {}).get("sections", {}).get("general")
    cfo = valid_exhibits.get("99.2", {}).get("sections", {}).get("general")

    pr_dir = pr["direction"] if pr else "unavailable"
    cfo_dir = cfo["direction"] if cfo else "unavailable"

    all_new_negs = (
        (pr.get("new_negative_evidence", []) if pr else [])
        + (cfo.get("new_negative_evidence", []) if cfo else [])
    )
    new_neg_count = len(all_new_negs)
