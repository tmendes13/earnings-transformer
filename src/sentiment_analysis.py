import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    BertTokenizer,
    BertForSequenceClassification,
)

DEFAULT_MODEL = "nickmuchi/deberta-v3-base-finetuned-finance-text-classification"

LABEL_NORMALIZER = {
    "positive": "positive",
    "bullish": "positive",
    "negative": "negative",
    "bearish": "negative",
    "neutral": "neutral",
}

def cap_prob(val: float) -> float:
    return round(min(val, 0.9999), 4)

class FinBertAnalyzer:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    def score_records(self, records: list[dict], batch_size: int = 32) -> list[dict]:
        sentences = [r["sentence"] for r in records]
        results = []

        for i in range(0, len(sentences), batch_size):
            batch_sentences = sentences[i : i + batch_size]
            inputs = self.tokenizer(
                batch_sentences,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                probs_batch = torch.softmax(outputs.logits, dim=-1).cpu().tolist()

            for record, raw_probs in zip(records[i : i + batch_size], probs_batch):
                prob_map = {
                    self.id2label[idx]: cap_prob(p)
                    for idx, p in enumerate(raw_probs)
                }
                pred_label = max(prob_map, key=prob_map.get)

                results.append({
                    **record,
                    "label": pred_label,
                    "probs": {
                        "positive": prob_map.get("positive", 0.0),
                        "neutral": prob_map.get("neutral", 0.0),
                        "negative": prob_map.get("negative", 0.0),
                    },
                })

        return results
