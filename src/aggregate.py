import json
from collections import Counter, defaultdict
from pathlib import Path

def save_jsonl(records: list[dict], metadata: dict, output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for r in records:
            row = {
                "sentence": r["sentence"],
                "label": r["label"],
                "probs": r["probs"],
                "company": metadata["company"],
                "filing_date": metadata["filing_date"],
                "form": metadata["form"],
                "item": metadata["item"],
                "exhibit": metadata["exhibit"],
                "section": r["section"],
                "model_name": metadata["model_name"],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def aggregate_report(scored_records: list[dict], metadata: dict, top_k: int = 5) -> dict:
    by_section = defaultdict(list)
    boilerplate_count = 0

    for r in scored_records:
        if r["section"] == "boilerplate":
            boilerplate_count += 1
            continue
        by_section[r["section"]].append(r)

    sections_summary = {}
    for section, items in by_section.items():
        n = len(items)
        avg_pos = sum(x["probs"]["positive"] for x in items) / n
        avg_neu = sum(x["probs"]["neutral"] for x in items) / n
        avg_neg = sum(x["probs"]["negative"] for x in items) / n
        net_tone = round(avg_pos - avg_neg, 4)
        counts = Counter(x["label"] for x in items)

        all_positive = sorted(
            [x for x in items if x["label"] == "positive"],
            key=lambda x: x["probs"]["positive"],
            reverse=True,
        )
        all_negative = sorted(
            [x for x in items if x["label"] == "negative"],
            key=lambda x: x["probs"]["negative"],
            reverse=True,
        )

        sections_summary[section] = {
            "sentence_count": n,
            "label_counts": {
                "positive": counts["positive"],
                "neutral": counts["neutral"],
                "negative": counts["negative"],
            },
            "net_tone": net_tone,
            "avg_probs": {
                "positive": round(avg_pos, 4),
                "neutral": round(avg_neu, 4),
                "negative": round(avg_neg, 4),
            },
            "evidence_positive": [
                {"prob": x["probs"]["positive"], "sentence": x["sentence"]}
                for x in all_positive[:top_k]
            ],
            "evidence_negative": [
                {"prob": x["probs"]["negative"], "sentence": x["sentence"]}
                for x in all_negative[:top_k]
            ],
        }

    return {
        "metadata": {**metadata, "excluded_boilerplate_sentences": boilerplate_count},
        "sections": sections_summary,
    }

def compare_models(records_a: list[dict], name_a: str, records_b: list[dict], name_b: str) -> dict:
    disagreements = []
    for a, b in zip(records_a, records_b):
        if a["section"] == "boilerplate":
            continue
        if a["label"] != b["label"]:
            disagreements.append({
                "section": a["section"],
                "sentence": a["sentence"],
                name_a: {"label": a["label"], "prob": a["probs"][a["label"]]},
                name_b: {"label": b["label"], "prob": b["probs"][b["label"]]},
            })

    valid_total = sum(1 for r in records_a if r["section"] != "boilerplate")
    agreement_rate = round(1 - (len(disagreements) / max(valid_total, 1)), 4)

    return {
        "total_compared_sentences": valid_total,
        "agreement_rate": agreement_rate,
        "disagreement_count": len(disagreements),
        "sample_disagreements": disagreements[:10],
    }
