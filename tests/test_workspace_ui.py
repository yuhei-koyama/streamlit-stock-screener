from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from test_screening_workspace import prices


ROOT = Path(__file__).resolve().parents[1]


class WorkspaceUITests(unittest.TestCase):
    def test_exit_f_defaults_settings_and_detail(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = Mock()
            store.root = Path(temporary)
            store.read.return_value = prices()
            store.refresh.return_value = (prices(),False)
            with patch('stock_screener.workspace_ui.DailyStore',return_value=store):
                screen = AppTest.from_file(str(ROOT/'app.py'),default_timeout=20).run()
                screen.selectbox(key='search_exit').select('F').run()
                self.assertEqual(screen.selectbox(key='search_f_stop').value,8.)
                self.assertEqual(screen.selectbox(key='search_progressive_step').value,2.)
                self.assertEqual(screen.number_input(key='search_initial_profit').value,24.)
                screen.selectbox(key='search_progressive_step').select(4.).run()
                screen.number_input(key='search_initial_profit').set_value(18.).run()
                screen.selectbox(key='search_f_stop').select(5.).run()
                screen.session_state['search_scope']='コード指定'
                screen.session_state['search_codes']='7203'
                screen.session_state['search_turnover']=0.
                screen.session_state['requested_date']=prices().index[-1].date()
                screen.run()
                next(b for b in screen.button if b.label=='この条件で検索').click().run()
                self.assertEqual(len(screen.exception),0)
                settings = screen.session_state['search_output']['settings']
                self.assertEqual(settings['exit_policy'],'F')
                self.assertEqual(settings['initial_stop'],.05)
                self.assertEqual(settings['initial_profit'],.18)
                self.assertEqual(settings['progressive_step'],.04)
                self.assertTrue(any('未検証' in item.value for item in screen.info))
                screen.multiselect(key='result_states').set_value(['成立','不成立','判定不可']).run()
                next(b for b in screen.button if b.label=='選択した銘柄を開く').click().run()
                self.assertEqual(len(screen.exception),0)
                self.assertTrue(any('出口F' in item.value for item in screen.markdown))
                next(b for b in screen.button if b.label=='検索結果へ戻る').click().run()
                self.assertEqual(screen.selectbox(key='search_progressive_step').value,4.)
                self.assertEqual(screen.number_input(key='search_initial_profit').value,18.)
                self.assertEqual(screen.selectbox(key='search_f_stop').value,5.)

    def test_exit_e_threshold_and_saved_search(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = Mock()
            store.root = Path(temporary)
            store.read.return_value = prices()
            store.refresh.return_value = (prices(),False)
            with patch('stock_screener.workspace_ui.DailyStore',return_value=store):
                screen = AppTest.from_file(str(ROOT/'app.py'),default_timeout=20).run()
                self.assertTrue(screen.selectbox(key='search_breakeven_trigger').disabled)
                screen.selectbox(key='search_exit').select('E').run()
                self.assertFalse(screen.selectbox(key='search_breakeven_trigger').disabled)
                self.assertEqual(screen.selectbox(key='search_breakeven_trigger').value,4.)
                screen.selectbox(key='search_breakeven_trigger').select(8.).run()
                screen.session_state['search_scope']='コード指定'
                screen.session_state['search_codes']='7203'
                screen.session_state['search_turnover']=0.
                screen.session_state['requested_date']=prices().index[-1].date()
                screen.run()
                next(b for b in screen.button if b.label=='この条件で検索').click().run()
                self.assertEqual(len(screen.exception),0)
                settings = screen.session_state['search_output']['settings']
                self.assertEqual(settings['exit_policy'],'E')
                self.assertEqual(settings['breakeven_trigger'],.08)
                self.assertTrue(any('未検証' in item.value for item in screen.info))

    def test_initial_values_and_no_initial_fetch(self):
        with patch('stock_screener.workspace_ui.DailyStore') as store:
            store.return_value.root = ROOT/'outputs'/'test_ui'
            screen = AppTest.from_file(str(ROOT/'app.py'),default_timeout=20).run()
            self.assertEqual(len(screen.exception),0)
            self.assertEqual(screen.number_input(key='search_turnover').value,10.)
            self.assertEqual(screen.number_input(key='search_limit').value,100)
            self.assertEqual(screen.number_input(key='search_commission').value,0.)
            self.assertEqual(screen.number_input(key='search_slippage').value,.05)
            self.assertEqual(screen.selectbox(key='search_stop').value,10.)
            self.assertFalse(screen.checkbox(key='search_budget_enabled').value)
            self.assertTrue(screen.checkbox(key='search_liquidity_enabled').value)
            screen.checkbox(key='search_liquidity_enabled').uncheck().run()
            self.assertTrue(screen.number_input(key='search_turnover').disabled)
            self.assertTrue(screen.number_input(key='search_limit').disabled)
            self.assertEqual(screen.number_input(key='search_turnover').value,10.)
            self.assertFalse(screen.checkbox(key='search_budget_enabled').value)
            store.return_value.refresh.assert_not_called()

    def test_custom_search_detail_and_return(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = Mock()
            store.root = Path(temporary)
            store.read.return_value = prices()
            store.refresh.return_value = (prices(),False)
            with patch('stock_screener.workspace_ui.DailyStore',return_value=store):
                screen = AppTest.from_file(str(ROOT/'app.py'),default_timeout=25).run()
                screen.session_state['search_scope']='コード指定'
                screen.session_state['search_codes']='7203,1306'
                screen.session_state['search_turnover']=0.
                screen.session_state['requested_date']=prices().index[-1].date()
                screen.run()
                next(b for b in screen.button if b.label=='この条件で検索').click().run()
                self.assertEqual(len(screen.exception),0)
                self.assertEqual(len(screen.session_state['search_output']['records']),2)

                screen.multiselect(key='result_states').set_value(['成立','不成立','判定不可']).run()
                next(b for b in screen.button if b.label=='選択した銘柄を開く').click().run()
                self.assertEqual(len(screen.exception),0)
                self.assertEqual(screen.title[0].value,'銘柄詳細')
                next(b for b in screen.button if b.label=='検索結果へ戻る').click().run()
                self.assertEqual(len(screen.exception),0)
                self.assertEqual(screen.title[0].value,'銘柄検索')
                self.assertEqual(screen.number_input(key='search_turnover').value,0.)
                self.assertEqual(screen.session_state['search_scope'],'コード指定')
                self.assertEqual(len(screen.session_state['search_output']['records']),2)
                # 判定日の価格が失われた場合も検索条件を保って戻れる。
                store.read.return_value = prices().iloc[:-1]
                next(b for b in screen.button if b.label=='選択した銘柄を開く').click().run()
                self.assertEqual(len(screen.exception),0)
                self.assertTrue(any('判定日の価格が不足' in item.value for item in screen.warning))
                next(b for b in screen.button if b.label=='検索結果へ戻る').click().run()
                self.assertEqual(screen.title[0].value,'銘柄検索')


if __name__=='__main__':
    unittest.main()
