# stock-predictor

Experimental **next-day close** toy model from Yahoo Finance OHLCV data (via `yfinance`). Optional charts and optional **Alpaca** paper/live orders.

**Not financial advice.** For learning only.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

## Run

```bash
python predict.py MSFT --period 1y
python predict.py AAPL MSFT NVDA --plot multi.png
```

Alpaca (optional): set `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` (or `APCA_API_KEY_ID` / `APCA_API_SECRET_KEY`). Use `--execute buy --submit` only after you understand the risks; paper is the default unless `--live --accept-live-risk`.

## Export / share

Ship only source and docs (no API keys, no `venv`, no generated PNGs):

| Include | Purpose |
|--------|---------|
| `predict.py`, `alpaca_exec.py` | Code |
| `requirements.txt` | Dependencies |
| `README.md`, `LICENSE`, `.gitignore` | Docs & repo hygiene |
| `export.ps1` | Rebuild `dist/stock-predictor.zip` (Windows) |

**Windows:** from this folder run:

```powershell
.\export.ps1
```

That writes `dist/stock-predictor.zip`. Recipients unzip, create a venv, `pip install -r requirements.txt`, then run `python predict.py …`.

## License

MIT — see [LICENSE](LICENSE).
