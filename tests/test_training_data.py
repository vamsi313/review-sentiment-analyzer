"""Check the documented split separation and frozen-model evaluation."""
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from prepare_data import DATA, text_key
from sentiment import load_metrics, load_model


class TrainingDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = load_metrics()
        cls.frames = {name: pd.read_csv(DATA / f'{name}.csv', keep_default_na=False)
                      for name in ['train', 'validation', 'test']}

    def test_counts_and_label_scope(self):
        for name, frame in self.frames.items():
            with self.subTest(split=name):
                self.assertEqual(len(frame), self.report['dataset']['splits'][name]['rows'])
                self.assertEqual(set(frame['sentiment']), {'negative', 'neutral', 'positive'})
                self.assertTrue(frame['review'].str.strip().str.len().gt(0).all())
                self.assertEqual(frame['sentiment'].value_counts().to_dict(),
                                 self.report['dataset']['splits'][name]['labels'])

    def test_normalized_text_unique_and_disjoint(self):
        seen = set()
        for name, frame in self.frames.items():
            with self.subTest(split=name):
                keys = frame['review'].map(text_key)
                self.assertEqual(len(set(keys)), len(keys))
                self.assertFalse(seen.intersection(keys))
                seen.update(keys)

    def test_source_review_groups_disjoint(self):
        seen = set()
        for name, frame in self.frames.items():
            with self.subTest(split=name):
                groups = set(frame['review_group'])
                self.assertNotIn('', groups)
                self.assertFalse(seen.intersection(groups))
                seen.update(groups)

    def test_selected_setting_is_best_validation_macro_f1(self):
        best = max(self.report['candidates'], key=lambda candidate: candidate['validation_macro_f1'])
        self.assertEqual(self.report['selected_C'], best['C'])

    def test_frozen_model_reproduces_report(self):
        model = load_model()
        test = self.frames['test']
        prediction = model.predict(test['review'])
        self.assertAlmostEqual(accuracy_score(test['sentiment'], prediction), self.report['test']['accuracy'])
        self.assertAlmostEqual(f1_score(test['sentiment'], prediction, average='macro'), self.report['test']['macro_f1'])
        np.testing.assert_array_equal(confusion_matrix(test['sentiment'], prediction,
                                                       labels=self.report['labels']),
                                      self.report['test']['confusion_matrix'])
        self.assertGreater(self.report['test']['macro_f1'], self.report['majority_baseline_macro_f1'])


if __name__ == '__main__':
    unittest.main()
