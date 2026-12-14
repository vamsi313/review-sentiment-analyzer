"""Exercise real Streamlit form submissions and navigation without a web driver."""
from pathlib import Path
import unittest
from unittest.mock import patch
import io

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / 'app.py'


class AppTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(APP), default_timeout=30).run()
        self.assertEqual(len(self.app.exception), 0)

    def submit(self, text):
        self.app.text_area[0].input(text)
        self.app.button[-1].click().run()
        self.assertEqual(len(self.app.exception), 0)

    def test_clear_examples_work_in_form(self):
        for button_index, expected in [(0, 'Positive'), (1, 'Negative'), (2, 'Neutral')]:
            self.app.button[button_index].click().run()
            self.app.button[-1].click().run()
            self.assertEqual(len(self.app.exception), 0)
            self.assertEqual(self.app.session_state['single_result']['predicted_sentiment'], expected)

    def test_bad_input_clears_old_prediction(self):
        self.submit('Excellent quality and great value')
        self.assertIn('single_result', self.app.session_state)
        self.submit('   ')
        self.assertNotIn('single_result', self.app.session_state)
        self.assertTrue(any('enter a review' in error.value for error in self.app.error))

    def test_new_example_clears_old_prediction(self):
        self.submit('Excellent quality and great value')
        self.app.button[1].click().run()
        self.assertNotIn('single_result', self.app.session_state)

    def test_unknown_words_show_help(self):
        self.submit('zzxqqqqq vvvzzxxx')
        self.assertTrue(any('No familiar words' in warning.value for warning in self.app.warning))

    def test_returning_to_single_review_restores_analyzed_text(self):
        text = 'Excellent quality and great value'
        self.submit(text)
        self.app.radio[0].set_value('Model report').run()
        self.app.radio[0].set_value('Analyze a review').run()
        self.assertEqual(len(self.app.exception), 0)
        self.assertEqual(self.app.text_area[0].value, text)
        self.assertEqual(self.app.session_state['single_result']['text'], text)

    def test_all_pages_render_and_report_is_real(self):
        for page in ['Analyze CSV', 'Model report', 'How it works', 'Analyze a review']:
            self.app.radio[0].set_value(page).run()
            self.assertEqual(len(self.app.exception), 0, page)
            if page == 'Model report':
                self.assertEqual(self.app.metric[0].value, '67.4%')
                self.assertEqual(self.app.metric[2].value, '1,667')
            if page == 'Analyze CSV':
                self.assertTrue(any('sample CSV' in item.value for item in self.app.info))

    def test_csv_analysis_chart_filter_and_changed_upload(self):
        # AppTest has no file-upload helper. Supply in-memory file bytes at the UI boundary.
        sample = (APP.parent / 'data/demo_reviews.csv').read_bytes()
        with patch('streamlit.file_uploader', return_value=io.BytesIO(sample)):
            self.app.radio[0].set_value('Analyze CSV').run()
            self.app.button[0].click().run()
            self.assertEqual(len(self.app.exception), 0)
            result = self.app.session_state['batch_result']
            self.assertEqual(len(result), 12)
            self.assertEqual([metric.value for metric in self.app.metric], ['2', '3', '5', '2'])
            self.assertEqual(len(self.app.get('vega_lite_chart')), 1)
            self.app.selectbox[0].set_value('Negative').run()
            self.assertEqual(len(self.app.exception), 0)
            self.assertEqual(len(self.app.dataframe[-1].value), 2)
            self.assertEqual(len(self.app.session_state['batch_result']), 12)
        with patch('streamlit.file_uploader', return_value=io.BytesIO(b'review\nA new review\n')):
            self.app.run()
            self.assertNotIn('batch_result', self.app.session_state)

    def test_malformed_csv_shows_error(self):
        with patch('streamlit.file_uploader', return_value=io.BytesIO(b'review\ngood,extra\n')):
            self.app.radio[0].set_value('Analyze CSV').run()
            self.assertEqual(len(self.app.exception), 0)
            self.assertTrue(any('same number of columns' in error.value for error in self.app.error))

    def test_all_skipped_csv_and_empty_filter_render(self):
        content = (APP.parent / 'tests/fixtures/invalid_reviews.csv').read_bytes()
        with patch('streamlit.file_uploader', return_value=io.BytesIO(content)):
            self.app.radio[0].set_value('Analyze CSV').run()
            self.app.button[0].click().run()
            self.assertEqual(len(self.app.exception), 0)
            self.assertEqual([metric.value for metric in self.app.metric], ['0', '0', '0', '4'])
            self.app.selectbox[0].set_value('Positive').run()
            self.assertEqual(len(self.app.exception), 0)
            self.assertTrue(self.app.dataframe[-1].value.empty)
            self.assertEqual(len(self.app.session_state['batch_result']), 4)

    def test_removing_upload_clears_batch(self):
        with patch('streamlit.file_uploader', return_value=io.BytesIO(b'review\nExcellent quality\n')):
            self.app.radio[0].set_value('Analyze CSV').run()
            self.app.button[0].click().run()
            self.assertIn('batch_result', self.app.session_state)
        with patch('streamlit.file_uploader', return_value=None):
            self.app.run()
            self.assertNotIn('batch_result', self.app.session_state)


if __name__ == '__main__':
    unittest.main()
