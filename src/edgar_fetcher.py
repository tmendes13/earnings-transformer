import time
from datetime import datetime
from pathlib import Path
import requests
from bs4 import BeautifulSoup

HEADERS = {"User-Agent": "EarningsTransformer/1.0 (zacoipt@gmail.com)"}

SEC_WWW = "https://www." + "sec.gov"
SEC_DATA = "https://data." + "sec.gov"

EARNINGS_6K_KEYWORDS = [
    "three months ended",
    "quarter ended",
    "financial results",
    "earnings release",
    "adjusted ebitda",
]

def get_cik_by_ticker(ticker: str) -> str:
    url = SEC_WWW + "/files/company_tickers.json"
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    ticker_upper = ticker.upper()
    for entry in data.values():
        if entry["ticker"] == ticker_upper:
            return str(entry["cik_str"]).zfill(10)
    raise ValueError(f"Ticker not found on SEC EDGAR: {ticker}")

def download_earnings_exhibits(
    ticker: str, output_dir: str = "data/raw", limit: int = 2
) -> list[list[dict]]:
    cik = get_cik_by_ticker(ticker)
    submissions_url = f"{SEC_DATA}/submissions/CIK{cik}.json"

    time.sleep(0.15)
    resp = requests.get(submissions_url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    recent = resp.json()["filings"]["recent"]

    filings_collected = []
    last_accepted_date = None

    for idx, form in enumerate(recent["form"]):
        if len(filings_collected) >= limit:
            break

        items_list = recent["items"][idx]
        is_us_earnings = (form == "8-K" and "2.02" in items_list)
        is_foreign_6k = (form == "6-K")

        if not (is_us_earnings or is_foreign_6k):
            continue

        filing_date = recent["filingDate"][idx]
        curr_dt = datetime.strptime(filing_date, "%Y-%m-%d")

        # Ignora submissões com menos de 50 dias de diferença (evita 6-K avulsos entre trimestres)
        if last_accepted_date and (last_accepted_date - curr_dt).days < 50:
            continue

        accession_dashes = recent["accessionNumber"][idx]
        accession_num = accession_dashes.replace("-", "")
        cik_int = str(int(cik))

        base_archive = f"{SEC_WWW}/Archives/edgar/data/{cik_int}/{accession_num}"
        index_html_url = f"{base_archive}/{accession_dashes}-index.htm"

        time.sleep(0.15)
        idx_resp = requests.get(index_html_url, headers=HEADERS, timeout=15)
        idx_resp.raise_for_status()

        soup = BeautifulSoup(idx_resp.text, "html.parser")
        table = soup.find("table", class_="tableFile")
        if not table:
            continue

        found_exhibits = {}
        for row in table.find_all("tr")[1:]:
            cols = [c.get_text(strip=True) for c in row.find_all("td")]
            if len(cols) >= 4:
                doc_name = cols[2]
                doc_type = cols[3].upper()
                if doc_type in ("EX-99.1", "EX-99.2") and doc_name.lower().endswith((".htm", ".html")):
                    exhibit_num = doc_type.replace("EX-", "")
                    found_exhibits[exhibit_num] = doc_name

        if not found_exhibits:
            continue

        filing_results = []
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        for exhibit_num in sorted(found_exhibits.keys()):
            filename = found_exhibits[exhibit_num]
            doc_url = f"{base_archive}/{filename}"

            time.sleep(0.15)
            doc_resp = requests.get(doc_url, headers=HEADERS, timeout=15)
            doc_resp.raise_for_status()
            html_text = doc_resp.text

            # Para 6-K, confirma que é mesmo um comunicado de resultados trimestrais
            if is_foreign_6k:
                lower_html = html_text.lower()
                if len(html_text) < 8000 or not any(kw in lower_html for kw in EARNINGS_6K_KEYWORDS):
                    continue

            out_path = Path(output_dir) / f"{ticker.upper()}_{filing_date}_{form}_EX-{exhibit_num}.html"
            out_path.write_text(html_text, encoding="utf-8")
            print(f"[EDGAR] Downloaded {form} EX-{exhibit_num}: {out_path} ({filename})")

            filing_results.append({
                "file_path": str(out_path),
                "company": ticker.upper(),
                "filing_date": filing_date,
                "form": form,
                "item": "2.02" if is_us_earnings else "6-K",
                "exhibit": exhibit_num,
                "exhibit_filename": filename,
                "url": doc_url,
            })

        if filing_results:
            filings_collected.append(filing_results)
            last_accepted_date = curr_dt

    if not filings_collected:
        raise RuntimeError(f"No valid quarterly earnings exhibits found for {ticker}")

    return filings_collected
