"""Behavior checks for the actual saved classifier and bounded CSV workflow."""
import csv
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import sentiment


class ReviewValidationTests(unittest.TestCase):
    def test_trims_text(self):
        self.assertEqual(sentiment.validate_review("  Good quality. \n"), "Good quality.")

    def test_rejects_empty_nontext_and_symbols(self):
        for value in [None, 42, float("nan"), "", "  \n", "1234", "!!!😊"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                sentiment.validate_review(value)

    def test_character_limit(self):
        self.assertEqual(len(sentiment.validate_review("a" * 5000)), 5000)
        with self.assertRaisesRegex(ValueError, "5,000"):
            sentiment.validate_review("a" * 5001)


class CsvTests(unittest.TestCase):
    def test_keeps_other_columns_and_handles_quoted_commas_newlines(self):
        content = b'id, Review ,product\n01,"Good, useful\nand comfortable",Headphones\n'
        frame = sentiment.read_review_csv(content)
        self.assertEqual(list(frame.columns), ["id", "review", "product"])
        self.assertEqual(frame.iloc[0]["id"], "01")
        self.assertEqual(frame.iloc[0]["review"], "Good, useful\nand comfortable")

    def test_bom_and_unicode(self):
        frame = sentiment.read_review_csv("review\nCafé quality is excellent\n".encode("utf-8-sig"))
        self.assertEqual(frame.iloc[0]["review"], "Café quality is excellent")

    def test_blank_review_cells_are_preserved(self):
        frame = sentiment.read_review_csv(b'id,review\n1,\n2,""\n\n3,good\n')
        self.assertEqual(len(frame), 3)
        self.assertEqual(frame["review"].tolist(), ["", "", "good"])

    def test_literal_na_is_not_changed_to_missing(self):
        frame = sentiment.read_review_csv(b'review\nNA\nnull\n')
        self.assertEqual(frame["review"].tolist(), ["NA", "null"])

    def test_bad_headers(self):
        for content in [b'text\ngood\n', b'review,Review\ngood,bad\n',
                        b'review,\ngood,x\n', b'review,model_score\ngood,1\n',
                        b'review, PREDICTED_SENTIMENT\ngood,x\n',
                        b'review,analysis_note\ngood,x\n']:
            with self.subTest(content=content), self.assertRaises(ValueError):
                sentiment.read_review_csv(content)

    def test_bad_format(self):
        for content in [b'', b'review\n', b'review\n\n', b'review\n"not closed',
                        b'review,id\ngood\n', b'review\ngood,unexpected\n',
                        b'review\n\xff\n', b'review\nabc\x00def\n']:
            with self.subTest(content=content), self.assertRaises(ValueError):
                sentiment.read_review_csv(content)

    def test_row_limit(self):
        content = b'review\n' + b'good\n' * 1000
        self.assertEqual(len(sentiment.read_review_csv(content)), 1000)
        with self.assertRaisesRegex(ValueError, "1,000"):
            sentiment.read_review_csv(content + b'one more\n')

    def test_file_size_limit(self):
        with self.assertRaisesRegex(ValueError, "2 MB"):
            sentiment.read_review_csv(b'x' * (sentiment.MAX_FILE_BYTES + 1))

    def test_large_field_is_read_for_row_level_validation(self):
        text = 'a' * 150000
        frame = sentiment.read_review_csv(('review\n' + text + '\n').encode())
        self.assertEqual(frame.iloc[0]['review'], text)
        with self.assertRaisesRegex(ValueError, '5,000'):
            sentiment.validate_review(frame.iloc[0]['review'])

    def test_formula_escape_does_not_mutate_original(self):
        frame = pd.DataFrame({"=unsafe_header": ["=1+1", " +SUM(A1)", "@name", "-cmd", "\t=1", "ordinary"],
                              "model_score": [0.8] * 6})
        original = frame.copy(deep=True)
        data = sentiment.export_csv(frame)
        self.assertTrue(data.startswith(b'\xef\xbb\xbf'))
        rows = list(csv.reader(io.StringIO(data.decode('utf-8-sig'))))
        self.assertEqual(rows[0][0], "'=unsafe_header")
        for row in rows[1:6]:
            self.assertTrue(row[0].startswith("'"))
            self.assertEqual(row[1], "0.8")
        self.assertEqual(rows[6][0], "ordinary")
        pd.testing.assert_frame_equal(frame, original)


class SavedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = sentiment.load_model()
        cls.report = sentiment.load_metrics()

    def test_three_classes_and_probabilities(self):
        self.assertEqual(list(self.model.classes_), ["negative", "neutral", "positive"])
        probabilities = self.model.predict_proba(["Good quality", "Very disappointing"])
        np.testing.assert_allclose(probabilities.sum(axis=1), [1, 1])
        self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())

    def test_three_clear_examples(self):
        texts = ["Excellent quality and great value for money. I love this product and highly recommend it.",
                 "The product stopped working after two days. Terrible quality and a complete waste of money.",
                 "The box contains a charging cable and an instruction booklet."]
        results = sentiment.analyze_reviews(self.model, texts)
        self.assertEqual(results['predicted_sentiment'].tolist(), ["Positive", "Negative", "Neutral"])

    def test_invalid_and_unknown_reviews_keep_positions(self):
        inputs = ["Excellent quality", "", None, "12345", "a" * 5001, "zxqvzzzz qqqxxxzzz", "Poor service"]
        results = sentiment.analyze_reviews(self.model, inputs)
        self.assertEqual(len(results), len(inputs))
        self.assertEqual(results.iloc[1:6]["predicted_sentiment"].tolist(), ["Not analyzed"] * 5)
        self.assertTrue(results.iloc[1:6]["model_score"].isna().all())
        self.assertTrue(results.iloc[1:6]["analysis_note"].str.len().gt(0).all())
        self.assertIn(results.iloc[-1]['predicted_sentiment'], sentiment.LABELS)

    def test_empty_batch(self):
        results = sentiment.analyze_reviews(self.model, [])
        self.assertEqual(list(results.columns), sentiment.RESULT_COLUMNS)
        self.assertTrue(results.empty)

    def test_entire_batch_can_be_skipped_without_prediction_scores(self):
        results = sentiment.analyze_reviews(self.model, ['', '12345', '!!!', 'zzxqqqqq vvvzzxxx'])
        self.assertEqual(results['predicted_sentiment'].tolist(), ['Not analyzed'] * 4)
        self.assertTrue(results['model_score'].isna().all())
        self.assertTrue(results['analysis_note'].str.len().gt(0).all())

    def test_batch_and_single_predictions_match(self):
        texts = ["Very good service", "Nothing worked", "It has two ports"]
        batch = sentiment.analyze_reviews(self.model, texts)
        singles = pd.concat([sentiment.analyze_reviews(self.model, [text]) for text in texts], ignore_index=True)
        pd.testing.assert_frame_equal(batch, singles)

    def test_output_label_uses_largest_probability(self):
        texts = ["The design is nice but the battery is terrible", "It is okay", "not good"]
        probabilities = self.model.predict_proba(texts)
        expected = [self.model.classes_[int(scores.argmax())].title() for scores in probabilities]
        results = sentiment.analyze_reviews(self.model, texts)
        self.assertEqual(results['predicted_sentiment'].tolist(), expected)
        for row, scores in zip(results.to_dict('records'), probabilities):
            self.assertEqual(row['model_score'], round(float(max(scores)), 4))
            self.assertEqual(row['analysis_note'].startswith('Low model score'), float(max(scores)) < 0.55)

    def test_sample_csv_end_to_end(self):
        frame = sentiment.read_review_csv((sentiment.ROOT / 'data/demo_reviews.csv').read_bytes())
        results = sentiment.analyze_reviews(self.model, frame['review'])
        combined = pd.concat([frame, results], axis=1)
        exported = pd.read_csv(io.BytesIO(sentiment.export_csv(combined)), keep_default_na=False)
        self.assertEqual(len(exported), 12)
        self.assertEqual(int((exported['predicted_sentiment'] == 'Not analyzed').sum()), 2)
        self.assertEqual(exported['review_id'].tolist(), list(range(1, 13)))

    def test_artifact_hash_matches(self):
        checksum = hashlib.sha256(sentiment.MODEL_PATH.read_bytes()).hexdigest()
        self.assertEqual(checksum, self.report['model_sha256'])

    def test_missing_model_has_clear_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(sentiment, 'MODEL_PATH', Path(directory) / 'absent.joblib'):
                with self.assertRaisesRegex(FileNotFoundError, 'not trained'):
                    sentiment.load_model()

    def test_corrupt_model_is_rejected_before_deserialization(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'broken.joblib'
            path.write_bytes(b'not a model')
            with patch.object(sentiment, 'MODEL_PATH', path), patch.object(sentiment.joblib, 'load') as loader:
                with self.assertRaisesRegex(ValueError, 'damaged'):
                    sentiment.load_model()
                loader.assert_not_called()

    def test_version_mismatch_is_rejected(self):
        report = {**self.report, 'sklearn_version': '0.0.0'}
        with patch.object(sentiment, 'load_metrics', return_value=report):
            with self.assertRaisesRegex(ValueError, 'version'):
                sentiment.load_model()


if __name__ == '__main__':
    unittest.main()
