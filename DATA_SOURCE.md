# Dataset source and preparation

## Attribution

This project uses **DynaSent: A Dynamic Benchmark for Sentiment Analysis**, by **Christopher Potts, Zhengxuan Wu, Atticus Geiger and Douwe Kiela** (2021).

- Official repository and documentation: https://github.com/cgpotts/dynasent
- Paper: https://aclanthology.org/2021.acl-long.186/
- Dataset version: **v1.1**, Rounds 1 and 2.
- Pinned repository revision: `707b6208978bfe7ff251a0c3263c9f0552c27b48`.
- Exact download: https://raw.githubusercontent.com/cgpotts/dynasent/707b6208978bfe7ff251a0c3263c9f0552c27b48/dynasent-v1.1.zip
- Archive SHA-256: `33001cf394618aa38f9530c43ca87072b92f5ee609a02afa2d168d25560cedfd`.

`prepare_data.py` downloads this archive and verifies its checksum. It reads only the expected JSONL members and does not execute code from the dataset.

## What the examples represent

Round 1 contains naturally occurring **Yelp review sentences**. Round 2 contains **crowd-written challenging examples**, often prompted by review material. Annotators assigned sentiment labels. This project uses the upstream `gold_label` majority labels for **negative**, **neutral** and **positive**.

Neutral is a human-provided category. It is not created by guessing from star ratings. Examples labelled mixed or without a majority label are excluded rather than forced into Neutral. An apparently factual sentence may still have contextual sentiment, and annotators can disagree.

This is not an Amazon or Flipkart review collection. The model has not been independently evaluated for those platforms. Uploaded product reviews can be tried, but the domain difference should be acknowledged.

## License and inherited-source note

The upstream README states that the **dataset is distributed under Creative Commons Attribution 4.0 (CC BY 4.0)**. Credit the authors, name the dataset, link the source and state modifications when reusing it.

The repository's **Apache 2.0 LICENSE concerns its code**; it should not be confused with the dataset license. The upstream datasheet discusses uncertainty around conditions inherited from the Yelp Academic Dataset. Consult those upstream documents and applicable source terms before redistributing raw review data or using it commercially. This local learning project keeps raw and prepared training data in ignored paths, and does not publish them.

License reference: https://creativecommons.org/licenses/by/4.0/

## Our preparation changes

The official train/development/test membership is the starting point. We do not randomly mix official test examples into training.

For each split, in order **train → validation → test**:

1. Keep only the three supported gold labels and nonempty sentences.
2. Build a duplicate key using Unicode normalization, lowercase and punctuation/spacing normalization. This key is for duplicate checks only; the original sentence remains the model input.
3. Remove sentences with conflicting labels within that split, and keep one copy of repeated text.
4. Remove normalized sentence keys already accepted into an earlier split.
5. Remove rows whose source review ID already occurs in an earlier split. For Round 2, use the source ID from `prompt_data` where present. Where no review ID exists, use the example ID as a fallback.

Removing shared review groups reduces leakage between sentences originating from the same review. It cannot prove that every semantic paraphrase or related business is independent. These are **our cleaned subsets**, so our scores are not directly comparable to published scores on the full official benchmark.

| Split | Negative | Neutral | Positive | Total | Removed after 3-label filtering |
|---|---:|---:|---:|---:|---:|
| Train | 18,503 | 46,898 | 27,195 | 92,596 | 957 |
| Validation | 583 | 548 | 610 | 1,741 | 2,579 |
| Test | 560 | 505 | 602 | 1,667 | 2,653 |

The final column includes duplicate, contradiction and earlier-review-group exclusions; it does not count labels excluded before building the three-class table. Substantial development/test removal is deliberate because source review groups overlap across the original files.

Prepared CSV columns are `review`, `sentiment`, `source`, `source_id`, and `review_group`. **Only `review` is a model feature and `sentiment` is the training target.** Metadata columns never enter TF-IDF or the classifier.

Actual preparation results are saved in `data/source.json` and copied into `models/metrics.json`. Unit checks verify that accepted normalized text and review groups do not overlap between the three prepared splits.

## Demonstration data

`data/demo_reviews.csv` contains **12 author-written synthetic demonstration rows**, including two invalid inputs. It is a UI sample, not training data or an accuracy benchmark. It contains no real customer records.
