# SOLBOT

**Machine Learning Trading Bot for SOL/USDT Futures**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Binance](https://img.shields.io/badge/Exchange-Binance%20Futures-yellow.svg)](https://binance.com)

A production-ready algorithmic trading system combining **Random Forest** and **BiGRU neural network** with **Bill Williams' Wiseman Filter** for SOL/USDT perpetual futures on Binance.

---

## Architecture

![Architecture](images/architecture_diagram.png)

### System Components

| Layer | Component | Description |
|-------|-----------|-------------|
| **Data Pipeline** | Dollar Bars | Volume-weighted sampling ($1000 threshold) |
| | Feature Engineering | 47 features (FFD, microstructure, TA) |
| **ML Signal** | Random Forest | AUC 80.8%, 47 features |
| | BiGRU (ONNX) | AUC 70.2%, sequence length 10 |
| | Soft Voting | `avg(RF, BiGRU) > 0.57` for LONG |
| **Wiseman Filter** | Alligator | Trend detection (Jaw/Teeth/Lips) |
| | Awesome Oscillator | Momentum confirmation |
| | Fractals | Breakout detection |
| **Position Mgmt** | Reverse Pyramiding | Pattern [1,2,2,1,1] × $15 base |
| | Trailing Stop | 7-bar Alligator TEETH |

---

## Feature Importance

![Feature Importance](images/feature_importance.png)

### Top Features (de Prado methodology)

| Rank | Feature | Importance | Category |
|------|---------|------------|----------|
| 1 | **Amihud Illiquidity** | 16.6% | Microstructure |
| 2 | **Shannon Entropy** | 12.1% | Information Theory |
| 3 | Log Return | 4.2% | Price |
| 4 | Bollinger Lower | 3.6% | Technical |
| 5 | Bollinger Upper | 3.6% | Technical |

The model relies heavily on **microstructure features** from Marcos Lopez de Prado's "Advances in Financial Machine Learning":
- **Amihud Illiquidity Ratio** - measures price impact per unit volume
- **Shannon Entropy** - measures information content in price series
- **Fractional Differentiation (FFD)** - stationary price series preserving memory

---

## Models

### Random Forest (sklearn)
```
AUC-ROC:    80.8%
Features:   47
Threshold:  0.6
File:       rf_baseline.pkl (345 KB)
```

### BiGRU Neural Network (ONNX)
```
AUC-ROC:    70.2%
Accuracy:   60.0%
F1 Score:   59.7%
Features:   51
Seq Length: 10 bars
File:       bigru.onnx (102 KB)
```

### Ensemble Modes

| Mode | Logic | Use Case |
|------|-------|----------|
| `rf_only` | RF > 0.78 | Conservative |
| `confirmation` | RF > 0.6 AND BiGRU > 0.54 | High precision |
| **`soft_voting`** | avg(RF, BiGRU) > 0.57 | **Balanced (default)** |
| `weighted` | 0.6×RF + 0.4×BiGRU > 0.65 | Custom blend |

---

## Wiseman Filter (Bill Williams)

The **Three Wisemen** pattern from Bill Williams' "Trading Chaos":

### Wiseman 1: Divergent Bar
- Awesome Oscillator divergence from price
- Entry signal after trend alignment

### Wiseman 2: Momentum Addition
- AO crosses zero in trend direction
- Adds to existing position

### Wiseman 3: Fractal Breakout
- Price breaks recent fractal
- Breakout confirmation with ATR buffer

### Alligator Indicator
```python
Jaw   = SMMA(13, offset=8)   # Blue - slow trend
Teeth = SMMA(8, offset=5)    # Red - medium trend
Lips  = SMMA(5, offset=3)    # Green - fast trend
```

**Entry conditions:**
- Alligator "awake" (lines diverging)
- Price above/below all three lines
- Angulation < 8% (not overextended)

---

## Position Management

### Reverse Pyramiding
```
Entry Pattern: [1, 2, 2, 1, 1] × $15 base
Max Position:  $105 (5 entries)
```

Unlike traditional pyramiding, we add **more** in the middle of the trend and **less** at extremes.

### Trailing Stop
- Based on 7-bar Alligator TEETH (median line)
- Updates only when price makes new extremes
- Exits via MARKET order for guaranteed fill

---

## Installation

```bash
# Clone repository
git clone https://github.com/jimbokl/SOLBOT.git
cd SOLBOT

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Requirements
```
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
onnxruntime>=1.10.0
ccxt>=2.0.0
python-dotenv>=0.19.0
requests>=2.26.0
```

---

## Configuration

Create `.env` file:
```env
BINANCE_API_KEY=your_api_key
BINANCE_API_SECRET=your_api_secret
TELEGRAM_BOT_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_chat_id
```

---

## Usage

### Live Trading
```bash
# Soft Voting mode (recommended)
python scripts/live_trading.py --live --wiseman --soft-voting --confirm

# Confirmation mode (stricter)
python scripts/live_trading.py --live --wiseman --ensemble --confirm

# RF-only mode
python scripts/live_trading.py --live --wiseman --confirm
```

### CLI Arguments
| Argument | Description |
|----------|-------------|
| `--live` | Use Binance Mainnet (real money) |
| `--testnet` | Use Binance Testnet (paper trading) |
| `--wiseman` | Enable Wiseman filter |
| `--ensemble` | Use RF + BiGRU confirmation mode |
| `--soft-voting` | Use soft voting ensemble |
| `--confirm` | Skip confirmation prompt |
| `--threshold` | Probability threshold (default: 0.6) |
| `--order-size` | Base order size in USDT (default: 15) |

### Telegram Commands
| Command | Description |
|---------|-------------|
| `/status` | Current bot status |
| `/balance` | Account balance |
| `/orders` | Open orders |
| `/stop` | Stop the bot |

---

## Project Structure

```
SOLBOT/
├── scripts/
│   └── live_trading.py      # Main trading bot
├── src/
│   ├── data/
│   │   ├── bars.py          # Dollar bars sampling
│   │   ├── features.py      # Feature engineering
│   │   └── labeling.py      # Triple barrier method
│   ├── model/
│   │   ├── onnx_inference.py # Hybrid ensemble
│   │   ├── rf_predictor.py   # RF predictor
│   │   └── deep_models.py    # BiGRU PyTorch
│   ├── exchange/
│   │   └── binance_futures.py
│   └── utils/
│       └── telegram.py
├── models/
│   ├── rf_baseline.pkl      # Random Forest
│   ├── bigru.onnx           # BiGRU ONNX
│   └── bigru_meta.pkl       # Model metadata
└── data/features/
    └── SOL_USDT_dollar_features.parquet
```

---

## Methodology

Based on **Marcos Lopez de Prado's** "Advances in Financial Machine Learning":

### Data Sampling
- **Dollar Bars** instead of time bars (volume-invariant)
- **Fractional Differentiation** for stationarity with memory

### Labeling
- **Triple Barrier Method** with volatility-based barriers
- **Meta-labeling** pattern for precision improvement

### Validation
- **Purged K-Fold CV** (no lookahead bias)
- **Embargo periods** after test sets
- **Sample uniqueness weighting**

### Backtesting
- **Deflated Sharpe Ratio** (accounts for multiple testing)
- **CPCV** for realistic performance distribution

---

## Performance

| Metric | Value |
|--------|-------|
| RF AUC-ROC | 80.8% |
| BiGRU AUC-ROC | 70.2% |
| Leverage | 1x |
| Max Position | $105 |

*Note: Past performance does not guarantee future results. Use at your own risk.*

---

## Disclaimer

This software is for educational purposes only. Cryptocurrency trading involves substantial risk of loss. The authors are not responsible for any financial losses incurred through the use of this software.

**USE AT YOUR OWN RISK.**

---

## License

MIT License - see [LICENSE](LICENSE) for details.

---

## Author

Created with ML methodology from "Advances in Financial Machine Learning" by Marcos Lopez de Prado.
