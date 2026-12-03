"""検索画面と朝の通知で使う上場一覧を読み込む。"""

import hashlib
import io
import json

import pandas as pd

from .screening_workspace import REFERENCE


def load_catalog_with_metadata():
    metadata = json.loads((REFERENCE/'universe.json').read_text(encoding='utf-8'))
    content = (REFERENCE/'universe.csv').read_bytes()
    if hashlib.sha256(content).hexdigest() != metadata['csv_sha256']:
        raise ValueError('検索用上場一覧と保存記録のハッシュが一致しません')
    frame = pd.read_csv(io.BytesIO(content))
    if frame.ticker.duplicated().any():
        raise ValueError('検索用上場一覧にコードの重複があります')
    return frame, metadata


def load_catalog():
    frame, _ = load_catalog_with_metadata()
    return frame
