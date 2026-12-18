import argparse
import json
from pathlib import Path
from edgar_fetcher import download_earnings_exhibits
from extract import extract_document
from segment import segment_document
from sentiment_analysis import FinBertAnalyzer
from aggregate import aggregate_report, save_jsonl
from compare_quarters import compare_quarters, build_combined_verdict

PRIMARY_MODEL = "nickmuchi/deberta-v3-base-finetuned-finance-text-classification"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run QoQ earnings sentiment pipeline.")
    parser.add_argument("--ticker", type=str, default="NVDA", help="Stock ticker symbol (e.g., NVDA, NFLX, AMD, DLO, RDDT)")
    parser.add_argument("--quarters", type=int, default=2, help="Number of recent quarters to fetch (default: 2)")
    args = parser.parse_args()

    ticker = args.ticker.upper()
    num_quarters = args.quarters

    print(f"==================== FETCHING LAST {num_quarters} EARNINGS FOR {ticker} ====================")
    filings = download_earnings_exhibits(ticker, limit=num_quarters)

    analyzer = FinBertAnalyzer(PRIMARY_MODEL)
    reports_by_exhibit: dict[str, list[dict]] = {"99.1": [], "99.2": []}

    for filing_idx, exhibits in enumerate(filings):
        quarter_tag = "CURRENT" if filing_idx == 0 else f"PREVIOUS (-{filing_idx}Q)"
        for doc_meta in exhibits:
            ex_num = doc_meta["exhibit"]
            filing_date = doc_meta["filing_date"]
            print(f"\n[PROCESSING] {ticker} | {quarter_tag} ({filing_date}) | EX-{ex_num}")

            raw_text = extract_document(doc_meta["file_path"])
            records = segment_document(
                raw_text,
                company=doc_meta["company"],
                quarter=filing_date,
                source=f"{doc_meta['form']}_EX-{ex_num}",
            )

            meta_primary = {**doc_meta, "model_name": PRIMARY_MODEL}
            scored = analyzer.score_records(records)

            base_name = f"{ticker.lower()}_{filing_date}_ex{ex_num.replace('.', '')}"
            save_jsonl(scored, meta_primary, f"data/processed/{base_name}.jsonl")

            report = aggregate_report(scored, meta_primary)
            report_path = Path(f"data/reports/{base_name}_report.json")
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

            reports_by_exhibit.setdefault(ex_num, []).append(report)

    print(f"\n==================== QOQ COMPARISON ({ticker}) ====================")
    qoq_results: dict[str, dict] = {}

    for ex_num, rep_list in reports_by_exhibit.items():
        if len(rep_list) >= 2:
            qoq = compare_quarters(current_report=rep_list[0], previous_report=rep_list[1])
            qoq_results[ex_num] = qoq

            qoq_path = Path(f"data/reports/{ticker.lower()}_qoq_ex{ex_num.replace('.', '')}.json")
            qoq_path.write_text(json.dumps(qoq, indent=2, ensure_ascii=False), encoding="utf-8")

            print(f"\n--- QoQ DELTA: EXHIBIT {ex_num} ({rep_list[1]['metadata']['filing_date']} -> {rep_list[0]['metadata']['filing_date']}) ---")
            print(json.dumps(qoq, indent=2, ensure_ascii=False))
        elif len(rep_list) == 1:
            print(f"\n[INFO] Only 1 quarter found for EX-{ex_num} ({rep_list[0]['metadata']['filing_date']}).")

    if qoq_results:
        verdict = build_combined_verdict(qoq_results)
        verdict_path = Path(f"data/reports/{ticker.lower()}_qoq_verdict.json")
        verdict_path.write_text(json.dumps(verdict, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"\n==================== COMBINED VERDICT ({ticker}) ====================")
        print(json.dumps(verdict, indent=2, ensure_ascii=False))
