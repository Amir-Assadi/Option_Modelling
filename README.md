# Option Modelling Project

This repository provides a modular pipeline for option pricing, volatility estimation, risk metrics, Greeks calculation using Python.

---

## Directory Structure & File Overview

### Main Pipeline

- **main.py**  
  Entry point for running the pipeline.  
  Supports CLI flags for data fetching, volatility calculation, risk metrics, option pricing models, Greeks, and model comparison visualization.

---

### Configuration

- **option_pricing/instruments/instruments_config.yaml**  
  Instrument config: ticker, date range, output directories, risk-free ticker.
- **option_pricing/models/models_config.yaml**  
  Model config: pricing date, expiration, strike, option type, volatility source, output directory, and model-specific parameters.
- **option_pricing/volatility/volatility_config.yaml**  
  Volatility config: window size, output directory, EWMA/GARCH parameters.
- **option_pricing/risk/risk_config.yaml**  
  Risk metrics config: window size, confidence level, output directory, MC paths.

---

### Data Acquisition

- **option_pricing/instruments/data.py**  
  Fetches and caches historical prices, options chains, dividend yields, and risk-free rates using Yahoo Finance.
- **option_pricing/utils/data_cleaning.py**  
  Cleans CSV files (fills NaNs, removes timezones).
- **option_pricing/utils/logger.py**  
  Logger for consistent logging.

---

### Volatility Estimation

- **option_pricing/volatility/historical_vol.py**  
  Calculates historical volatility.
- **option_pricing/volatility/estimators.py**  
  Calculates EWMA, GARCH, and Maximum Likelihood volatility estimators.
- **option_pricing/volatility/implied_vol.py**  
  Calculates implied volatility for options.

---

### Option Pricing Models

- **option_pricing/models/black_scholes.py**  
  Black-Scholes pricing.
- **option_pricing/models/binomial_tree.py**  
  Binomial tree pricing (European & American) + visualization.
- **option_pricing/models/trinomial_tree.py**  
  Trinomial tree pricing (European & American) + visualization.
- **option_pricing/models/monte_carlo.py**  
  Monte Carlo simulation pricing.
- **option_pricing/models/finite_difference.py**  
  Crank-Nicolson finite difference pricing.

---

### Greeks Calculation

- **option_pricing/models/analytical_greeks.py**  
  Analytical Greeks (Black-Scholes).
- **option_pricing/models/numerical_greeks.py**  
  Numerical Greeks for Binomial, Trinomial, Monte Carlo, and Finite Difference models.

---

### Risk Metrics

- **option_pricing/risk/var_es_historical.py**  
  Historical VaR and ES.
- **option_pricing/risk/var_es_mc.py**  
  Monte Carlo VaR and ES, with path and distribution visualizations.

---

### Model Comparison Visualization

- **option_pricing/models/model_visu.py**  
  Loads output CSVs from all models, compares option prices in a bar chart, and annotates each model with its percentage difference from Black-Scholes.

---

## Required Libraries

Install with `pip install -r requirements.txt` or manually:

- numpy
- pandas
- matplotlib
- scipy
- yfinance
- PyYAML
- arch (for GARCH volatility)
- (optional) tqdm

---

## Usage

Run the pipeline from the command line:

```sh
python main.py --data           # Fetch and cache all required data
python main.py --vol            # Calculate all volatility estimators
python main.py --model          # Run all option pricing models and show comparison visualization
python main.py --greeks         # Calculate analytical and numerical Greeks
python main.py --risk           # Calculate historical VaR and ES
python main.py --risk_mc        # Calculate Monte Carlo VaR and ES
```

Edit the YAML config files to set your parameters (dates, ticker, strikes, model settings).

---

## Output

- All results are saved as CSV files in the directories specified in your config files.
- Visualizations (trees, MC paths, risk histograms, **model comparison bar chart**) are shown and/or saved as PNG files.

---

## Notes

- All models use the data and parameters specified in the YAML config files.
- The pipeline is modular: you can run only the parts you need.
- For American options, only tree models are supported.
- For Greeks, analytical formulas are used for Black-Scholes; numerical finite differences are used for other models.
- The model comparison visualization shows the price from each model and its percentage difference from Black-Scholes.

---

## Support

If you encounter issues, check your config files and ensure all required libraries are installed.  

