"""実際の売却日を起点とする同一銘柄の再購入待機。"""
from dataclasses import dataclass

@dataclass(frozen=True)
class ReentryCooldown:
    wait_sessions:int=3
    mode:str='stops_only'
    def __post_init__(self):
        if type(self.wait_sessions) is not int or self.wait_sessions not in (3,5,10) or self.mode not in ('stops_only','all_exits'):
            raise ValueError('待機は3/5/10営業日、損切りのみ／全売却を指定します')
    def applies(self,reason):
        return self.mode=='all_exits' or reason in ('stop','gap_stop','S_next_open_stop','S_next_open_gap_stop')

def cooldown_settings():
    return [dict(setting_id='baseline',name='待機なし',cooldown=None),
        *[dict(setting_id=f'{mode}_{n}',name=f'{"損切り後のみ" if mode=="stops_only" else "全売却後"}・{n}営業日待機',
            cooldown=ReentryCooldown(n,mode)) for mode in ['stops_only','all_exits'] for n in [3,5,10]]]
