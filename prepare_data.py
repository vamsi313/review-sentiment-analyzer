"""Download and prepare DynaSent review sentences. Run once before training."""
from pathlib import Path
import hashlib
import json
import re
import unicodedata
import urllib.request
import zipfile

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REVISION = "707b6208978bfe7ff251a0c3263c9f0552c27b48"
URL = f"https://raw.githubusercontent.com/cgpotts/dynasent/{REVISION}/dynasent-v1.1.zip"
EXPECTED_SHA256 = "33001cf394618aa38f9530c43ca87072b92f5ee609a02afa2d168d25560cedfd"
LABELS = {"negative", "neutral", "positive"}


def text_key(text):
    """One stable key for detecting duplicate sentences, without learning anything."""
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\W+", " ", text).strip()


def prepare():
    raw = DATA / "raw" / "dynasent-v1.1.zip"
    raw.parent.mkdir(parents=True, exist_ok=True)
    if not raw.exists():
        print("Downloading the public DynaSent dataset...")
        urllib.request.urlretrieve(URL, raw)
    checksum = hashlib.sha256(raw.read_bytes()).hexdigest()
    if checksum != EXPECTED_SHA256:
        raise ValueError("Dataset checksum changed. Check the source before continuing.")

    seen_texts = set()
    seen_reviews = set()
    summary = {}
    with zipfile.ZipFile(raw) as archive:
        for split, suffix in [("train", "train"), ("validation", "dev"), ("test", "test")]:
            rows = []
            for round_name, source in [("round01-yelp", "DynaSent Round 1"),
                                       ("round02-dynabench", "DynaSent Round 2")]:
                member = f"dynasent-v1.1/dynasent-v1.1-{round_name}-{suffix}.jsonl"
                # Read only the known data member; do not extract an archive into the project.
                for line in archive.read(member).splitlines():
                    record = json.loads(line)
                    if record["gold_label"] not in LABELS:
                        continue  # Mixed/no-majority labels are not relabelled as Neutral.
                    text = record["sentence"].strip()
                    if not text:
                        continue
                    prompt = record.get("prompt_data") or {}
                    review_id = record.get("review_id") or prompt.get("review_id")
                    rows.append({"review": text, "sentiment": record["gold_label"],
                                 "source": source, "source_id": record["text_id"],
                                 "review_group": review_id or record["text_id"],
                                 "text_key": text_key(text)})

            frame = pd.DataFrame(rows)
            original_count = len(frame)
            # Remove contradictory duplicates rather than choose their labels arbitrarily.
            label_counts = frame.groupby("text_key")["sentiment"].nunique()
            conflicting = set(label_counts[label_counts > 1].index)
            frame = frame[~frame["text_key"].isin(conflicting)]
            frame = frame.drop_duplicates("text_key")
            frame = frame[~frame["text_key"].isin(seen_texts)]
            frame = frame[~frame["review_group"].isin(seen_reviews)]
            seen_texts.update(frame["text_key"])
            seen_reviews.update(frame["review_group"])
            frame = frame.drop(columns="text_key").reset_index(drop=True)
            frame.to_csv(DATA / f"{split}.csv", index=False)
            summary[split] = {"rows": len(frame), "removed": original_count - len(frame),
                              "labels": frame["sentiment"].value_counts().to_dict()}
            print(split, summary[split])

    provenance = {"dataset": "DynaSent v1.1 (Rounds 1 and 2)", "revision": REVISION,
                  "download_url": URL, "sha256": checksum, "splits": summary,
                  "labels": "Human majority labels; mixed/no-majority examples excluded.",
                  "preparation": "Official splits retained; duplicate text and cross-split review groups removed.",
                  "source": "https://github.com/cgpotts/dynasent",
                  "license": "Dataset: CC BY 4.0 per upstream README. See DATA_SOURCE.md."}
    (DATA / "source.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return provenance


if __name__ == "__main__":
    prepare()
