"""切り上げない固定利確。今回承認された3入口・18設定の計画だけを定義する。"""
from .linda_versions import ANTI_310, ANTI_STOCH


ENTRIES = (
    dict(entry_id='anti310_single',kind='single',anti=ANTI_310,name='Anti 3/10単独'),
    dict(entry_id='anti310_rsi2',kind='and',anti=ANTI_310,name='Anti 3/10 AND RSI2'),
    dict(entry_id='anti7410_rsi2',kind='and',anti=ANTI_STOCH,name='Anti 7/4/10 AND RSI2'),
)


def fixed_profit_settings():
    rows = []
    for entry in ENTRIES:
        for profit in (.08,.16,.24):
            for with_signal in (False,True):
                rows.append(dict(**entry,setting_id=f"{entry['entry_id']}--tp{round(profit*100):02d}--anti{int(with_signal)}",
                    profit=profit,with_signal=with_signal,
                    label=entry['name']+f'・利確{profit:.0%}・'+('Anti売却併用' if with_signal else '利確・損切りのみ')))
    if len(rows)!=18 or len({r['setting_id'] for r in rows})!=18:
        raise ArithmeticError('固定利確18設定が不一致です')
    return rows
