import csv
from pathlib import Path
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    BertTokenizer,
    BertForSequenceClassification,
)
from sklearn.metrics import classification_report, f1_score, recall_score


VALID_LABELS = {"positive", "neutral", "negative"}
LABEL_NORMALIZER = {
    "positive": "positive",
    "bullish": "positive",
    "negative": "negative",
    "bearish": "negative",
    "neutral": "neutral",
}


class UniversalFinanceAnalyzer:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Usa BertTokenizer/BertForSequenceClassification para o finbert-tone (config antigo)
        if "finbert-tone" in model_name:
            self.tokenizer = BertTokenizer.from_pretrained(model_name)
            self.model = BertForSequenceClassification.from_pretrained(model_name)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)

        self.model.to(self.device)
        self.model.eval()
        self.id2label = {
            idx: LABEL_NORMALIZER.get(label.lower(), label.lower())
            for idx, label in self.model.config.id2label.items()
        }

    def predict(self, sentences: list[str], batch_size: int = 32) -> list[dict]:
        results = []
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i : i + batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                probs_batch = torch.softmax(outputs.logits, dim=-1).cpu().tolist()

            for raw_probs in probs_batch:
                prob_map = {
                    self.id2label[idx]: p for idx, p in enumerate(raw_probs)
                }
                pred_label = max(prob_map, key=prob_map.get)
                results.append({
                    "label": pred_label,
                    "probs": {
                        "positive": prob_map.get("positive", 0.0),
                        "neutral": prob_map.get("neutral", 0.0),
                        "negative": prob_map.get("negative", 0.0),
                    },
                })
        return results

def load_labeled_csv(csv_path: str) -> list[dict]:
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row["my_label"].strip().lower()
            if label in VALID_LABELS:
                rows.append({
                    "sentence": row["sentence"],
                    "true_label": label,
                })
    return rows

if __name__ == "__main__":
    csv_path = "data/eval/to_label.csv"
    if not Path(csv_path).exists():
        raise FileNotFoundError(f"Labeled file not found: {csv_path}")

    dataset = load_labeled_csv(csv_path)
    y_true = [d["true_label"] for d in dataset]
    sentences = [d["sentence"] for d in dataset]
    print(f"[EVAL] Loaded {len(dataset)} manually labeled sentences.\n")

    model_names = [
        "ProsusAI/finbert",
        "yiyanghkust/finbert-tone",
        "nickmuchi/sec-bert-finetuned-finance-classification",
        "nickmuchi/deberta-v3-base-finetuned-finance-text-classification",
    ]

    summary_table = []
    all_outputs = {}

    for name in model_names:
        print(f"[RUNNING] Evaluating {name}...")
        try:
            analyzer = UniversalFinanceAnalyzer(name)
            preds_full = analyzer.predict(sentences)
            all_outputs[name] = preds_full
            y_pred = [p["label"] for p in preds_full]

            macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
            neg_recall = recall_score(
                y_true, y_pred, labels=["negative"], average="macro", zero_division=0
            )
            acc = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)

            summary_table.append((name, acc, macro_f1, neg_recall))

            print(f"\n--- Detailed Report: {name} ---")
            print(classification_report(y_true, y_pred, digits=4, zero_division=0))
        except Exception as e:
            print(f"[ERROR] Failed to run {name}: {e}\n")

    print("\n================ FINAL LEADERBOARD (SORTED BY MACRO-F1) ================")
    print(f"{'Model Name':<62} | {'Acc':<7} | {'Macro-F1':<8} | {'Neg-Recall':<10}")
    print("-" * 96)
    for name, acc, mf1, nrec in sorted(summary_table, key=lambda x: x[2], reverse=True):
        print(f"{name:<62} | {acc:.4f}  | {mf1:.4f}   | {nrec:.4f}")
