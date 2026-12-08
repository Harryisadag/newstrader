"""Prediction markets are PAPER ONLY. These tests prove that:

- event-contract orders can only ever go to Alpaca's paper address (no live address anywhere, no way to change the
  address, nothing sent in live mode, only the paper keys),
- only the prediction broker can send anything but a GET, and only to that paper address,
- Polymarket is read-only: no wallet, no keys, no signing, no order endpoint - and no Kalshi trading API either.

Each scanner first proves itself by catching planted examples."""

from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path

import pytest

from newstrader.predictions import alpaca as A

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = sorted((ROOT / "newstrader" / "predictions").glob("*.py"))
EXTRA = [p for p in (ROOT / "newstrader" / "api" / "routes" / "predictions.py",
                     ROOT / "newstrader" / "web" / "js" / "predictions.js") if p.exists()]
SCANNED = PACKAGE + EXTRA
FORBIDDEN = {
    "Alpaca's live address": r"(?<!paper-)api\.alpaca\.markets",
    "live keys": r"alpaca_live|ALPACA_LIVE|live_key|live_secret",
    "a private key": r"private[\s_-]?key",
    "a seed phrase": r"seed[\s_-]?phrase|mnemonic|bip39",
    "a crypto wallet library": r"eth_account|\bweb3\b|py_clob_client|clob_client|eth_keys|coincurve|\bsolders\b",
    "signing": r"sign_?(typed|message|order|transaction)|signTypedData|eip[-_]?712|\.sign\(|ecdsa",
    "Polymarket's trading API": r"clob\.polymarket\.com|polymarket\.com/(order|orders)\b",
    "Kalshi's trading API": r"KALSHI-ACCESS|/portfolio/(orders|positions|balance)",
}
BAD_IMPORTS = {"eth_account", "web3", "py_clob_client", "cryptography", "Crypto", "nacl", "ecdsa", "eth_keys",
               "coincurve", "solders", "solana", "kalshi_python", "alpaca"}
ALLOWED_URLS = {
    "https://api.elections.kalshi.com/trade-api/v2",
    "https://paper-api.alpaca.markets",
    "https://data.alpaca.markets/v1/event_contracts",
    "https://gamma-api.polymarket.com",
    "https://polymarket.com/event/",  # a link the user can click, not an API
}


def findings(text: str) -> list[str]:
    return [name for name, pattern in FORBIDDEN.items() if re.search(pattern, text, re.IGNORECASE)]


def bad_imports(source: str) -> list[str]:
    out = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names if a.name.split(".")[0] in BAD_IMPORTS]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module.split(".")[0] in BAD_IMPORTS:
                out.append(node.module)
    return out


def urls(text: str) -> set[str]:
    out = set()
    for u in re.findall(r"https://[^\s\"'<>)`]+", text):
        out.add(u.split("{")[0])
    return out


@pytest.mark.parametrize("planted,what", [
    ('BASE = "https://api.alpaca.markets/v2/orders"', "Alpaca's live address"),
    ("creds = keys.alpaca_live_key", "live keys"),
    ("pk = os.environ['PRIVATE_KEY']", "a private key"),
    ("from eth_account import Account", "a crypto wallet library"),
    ("acct.sign_typed_data(order)", "signing"),
    ("signed = wallet.sign(tx)", "signing"),
    ('post("https://clob.polymarket.com/order", json=o)', "Polymarket's trading API"),
    ('headers["KALSHI-ACCESS-KEY"] = k', "Kalshi's trading API"),
    ('client.post(f"{KALSHI}/portfolio/orders")', "Kalshi's trading API"),
    ("Type your seed phrase", "a seed phrase"),
])
def test_the_scanner_catches_planted_examples(planted, what):
    assert what in findings(planted)


def test_the_scanner_leaves_paper_code_alone():
    clean = ('PAPER_TRADING = "https://paper-api.alpaca.markets"\n'
             '{"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}\n'
             "# Polymarket is read-only: we never trade there\n")
    assert findings(clean) == []
    assert bad_imports("import httpx\nfrom ..db import iso\nfrom eth_account import Account\nimport web3") == [
        "eth_account", "web3"]


def test_the_package_files_exist():
    names = {p.name for p in PACKAGE}
    assert {"alpaca.py", "kalshi.py", "polymarket.py", "sim.py", "orders.py", "risk.py"} <= names


@pytest.mark.parametrize("path", SCANNED, ids=lambda p: p.name)
def test_no_live_wallet_or_signing_code(path):
    text = path.read_text(encoding="utf-8")
    assert findings(text) == [], f"{path.name} contains something a paper-only desk must never need"
    if path.suffix == ".py":
        assert bad_imports(text) == []


def test_only_known_read_only_or_paper_addresses():
    found = set()
    for path in SCANNED:
        found |= urls(path.read_text(encoding="utf-8"))
    assert found <= ALLOWED_URLS, found - ALLOWED_URLS


def test_the_paper_address_is_fixed():
    assert A.PAPER_TRADING == "https://paper-api.alpaca.markets" and A.PAPER_HOST == "paper-api.alpaca.markets"
    params = inspect.signature(A.AlpacaPredictionBroker.__init__).parameters
    assert not {"base", "url", "base_url", "paper", "endpoint"} & set(params)  # nothing can point it elsewhere


def _calls(tree):
    """(method literal, function name) for every .request(...) / ._send(...) call."""
    out = []
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in (
                    "request", "_send", "post", "put", "patch", "delete"):
                lit = node.args[0].value if node.args and isinstance(node.args[0], ast.Constant) else None
                out.append((node.func.attr, lit, fn.name))
    return out


def test_only_the_paper_broker_can_send_anything_but_a_get():
    writers = []
    for path in PACKAGE:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        classes = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
        for attr, lit, fn in _calls(tree):
            if attr in ("post", "put", "patch", "delete") or (lit not in (None, "GET") and attr in ("request", "_send")):
                owner = next((c for c, node in classes.items() if any(
                    isinstance(f, ast.FunctionDef | ast.AsyncFunctionDef) and f.name == fn for f in node.body)), "")
                writers.append((path.name, owner, fn, lit))
    assert writers and all(p == "alpaca.py" and c == "AlpacaPredictionBroker" for p, c, _f, _m in writers), writers
    assert {m for *_x, m in writers} == {"POST", "DELETE"}


def test_every_host_is_a_module_constant():
    """JsonSource(...) is only ever built with one of the fixed addresses - never one from a setting."""
    allowed = {"KALSHI", "GAMMA", "EVENT_DATA", "PAPER_TRADING"}
    seen = set()
    for path in PACKAGE:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "JsonSource":
                base = node.args[1]
                assert isinstance(base, ast.Name) and base.id in allowed, (path.name, ast.dump(base))
                seen.add(base.id)
    assert seen == allowed


def test_the_broker_only_uses_paper_keys():
    source = inspect.getsource(A)
    assert "alpaca_paper" not in source  # it is handed the paper keys; it never looks keys up itself
    assert "credentials_for_mode" not in source  # the stock broker's helper hands out live keys when armed
