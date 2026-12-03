"""ローカルPCのブラウザーに銘柄検索の静的試作を表示する。"""

import argparse
from dataclasses import dataclass
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
import webbrowser


ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / 'web' / 'browser-screener'
DEFAULT_SNAPSHOT = ROOT / 'outputs' / 'browser-screener' / 'snapshot.json'


@dataclass(frozen=True)
class Asset:
    content_type: str
    body: bytes
    compressed: bytes

    @classmethod
    def load(cls, source, content_type):
        body = source.read_bytes()
        return cls(content_type, body, gzip.compress(body, mtime=0))


def load_assets(snapshot):
    html = Asset.load(WEB / 'index.html', 'text/html; charset=utf-8')
    return {
        '/': html,
        '/index.html': html,
        '/styles.css': Asset.load(WEB / 'styles.css', 'text/css; charset=utf-8'),
        '/app.js': Asset.load(WEB / 'app.js', 'text/javascript; charset=utf-8'),
        '/snapshot.json': Asset.load(snapshot, 'application/json; charset=utf-8'),
    }


def accepts_gzip(header):
    for item in header.lower().split(','):
        name, *parameters = (part.strip() for part in item.split(';'))
        if name != 'gzip':
            continue
        for parameter in parameters:
            key, _, value = parameter.partition('=')
            if key.strip() == 'q':
                try:
                    return float(value) > 0
                except ValueError:
                    return False
        return True
    return False


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_asset(include_body=True)

    def do_HEAD(self):
        self.send_asset(include_body=False)

    def send_asset(self, include_body):
        host = self.headers.get('Host', '').lower()
        port = self.server.server_port
        if host not in {'127.0.0.1', 'localhost', f'127.0.0.1:{port}', f'localhost:{port}'}:
            self.send_error(403)
            return
        try:
            route = urlsplit(self.path).path
        except ValueError:
            self.send_error(400)
            return
        if route == '/favicon.ico':
            self.send_response(204)
            self.end_headers()
            return
        asset = self.server.assets.get(route)
        if asset is None:
            self.send_error(404)
            return
        compressed = (len(asset.compressed) < len(asset.body)
                      and accepts_gzip(self.headers.get('Accept-Encoding', '')))
        body = asset.compressed if compressed else asset.body
        self.send_response(200)
        self.send_header('Content-Type', asset.content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Vary', 'Accept-Encoding')
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy',
                         "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        if compressed:
            self.send_header('Content-Encoding', 'gzip')
        self.end_headers()
        if include_body:
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                # 切替・再読込で中止したリクエストを終了する。
                return


class LocalServer(ThreadingHTTPServer):
    def __init__(self, port, assets):
        self.assets = assets
        super().__init__(('127.0.0.1', port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--snapshot', type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument('--open', action='store_true', dest='open_browser')
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error('ポートは0〜65535の範囲で指定してください。')
    try:
        assets = load_assets(args.snapshot)
    except FileNotFoundError as exc:
        parser.exit(2, f'表示用ファイルが見つかりません。{exc.filename}\n'
                    '検索データの作成手順は docs/specs/browser-stock-screener-memo.md を参照してください。\n')
    try:
        server = LocalServer(args.port, assets)
    except OSError as exc:
        parser.exit(2, f'ローカルの表示を開始できませんでした。{exc}\n')
    with server:
        url = f'http://127.0.0.1:{server.server_port}/'
        print(f'ブラウザー版 銘柄検索\n{url}\n停止は Ctrl+C', flush=True)
        if args.open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print('表示を停止しました。')


if __name__ == '__main__':
    main()
