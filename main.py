import os
import sys
import argparse

from option_pricing.utils.logger import get_logger
from option_pricing.instruments.data import assemble_historic_dataset
from option_pricing.volatility.historical_vol import calculate_and_save_volatility
from option_pricing.volatility.estimators import calculate_and_save_estimators
from option_pricing.volatility.implied_vol import calculate_and_save_implied_vol
from option_pricing.risk.var_es_historical import main as risk_main

logger = get_logger(__name__)

def default_config_path() -> str:
    root = os.path.dirname(__file__)
    return os.path.join(root, "option_pricing", "instruments", "instruments_config.yaml")

def default_vol_config_path() -> str:
    root = os.path.dirname(__file__)
    return os.path.join(root, "option_pricing", "volatility", "volatility_config.yaml")

def main(argv=None):
    p = argparse.ArgumentParser(description="Run data pipeline (uses bundled YAML).")
    p.add_argument("--data", action="store_true", help="Run data pipeline")
    p.add_argument("--vol", action="store_true", help="Calculate historical, estimator, and implied volatility")
    p.add_argument("--risk", action="store_true", help="Calculate historical VaR and ES")
    p.add_argument("--config", default=default_config_path(), help="Path to config YAML (optional)")
    p.add_argument("--risk_mc", action="store_true", help="Calculate Monte Carlo VaR and ES")
    p.add_argument("--vol_config", default=default_vol_config_path(), help="Path to volatility config YAML (optional)")
    p.add_argument("--model", action="store_true", help="Run Black-Scholes option pricing model")  
    p.add_argument("--greeks", action="store_true", help="Calculate option Greeks (analytical and numerical)")
    args = p.parse_args(argv)

    if args.data:
        cfg_path = os.path.abspath(args.config)
        logger.info("Starting data pipeline with config: %s", cfg_path)
        try:
            res = assemble_historic_dataset(cfg_path)
            logger.info("Finished. combined_csv=%s options_csv=%s", res.get("combined_csv"), res.get("options_csv"))
            return 0
        except Exception:
            logger.exception("Data pipeline failed")
            return 2

    if args.vol:
        cfg_path = os.path.abspath(args.config)
        vol_cfg_path = os.path.abspath(args.vol_config)
        from option_pricing.instruments.data import load_config
        data_cfg = load_config(cfg_path)
        stock = data_cfg.get("stock")
        start = data_cfg.get("start_date")
        end = data_cfg.get("end_date")
        out_dir = data_cfg.get("output_dir", os.path.join(os.path.dirname(cfg_path), "histor_data"))
        prices_csv = os.path.join(out_dir, f"histor_prices_{stock}_{start}_{end}.csv")
        options_csv = os.path.join(out_dir, f"options_{stock}_{start}_{end}.csv")
        rf_csv = os.path.join(out_dir, f"rf_USD_{start}_{end}.csv")
        vol_dir = os.path.join(os.path.dirname(cfg_path), "..", "volatility", "vol")
        vol_dir = os.path.abspath(vol_dir)
        logger.info("Calculating historical volatility for: %s", prices_csv)
        try:
            # Historical volatility
            output_csv, vol_series = calculate_and_save_volatility(prices_csv, vol_cfg_path)
            logger.info("Finished. historical volatility_csv=%s", output_csv)
            # Estimator volatilities
            estimator_files = calculate_and_save_estimators(prices_csv, vol_cfg_path, stock)
            logger.info("Finished. estimator volatilities saved: %s", estimator_files)
            # Implied volatility
            div_csv = os.path.join(out_dir, f"dividend_yield_series_{stock}_{start}_{end}.csv")
            implied_vol_file = calculate_and_save_implied_vol(prices_csv, options_csv, rf_csv, div_csv, vol_dir, stock)
            logger.info("Finished. implied volatility saved: %s", implied_vol_file)
            return 0
        except Exception:
            logger.exception("Volatility calculation failed")
            return 3
        
    if args.risk:
         risk_cfg_path = os.path.abspath(
         os.path.join(os.path.dirname(__file__), "option_pricing", "risk", "risk_config.yaml")
         )
         logger.info("Starting risk calculation with config: %s", risk_cfg_path)
         try:
             import subprocess
             subprocess.run([
                sys.executable,
                "-m",
                "option_pricing.risk.var_es_historical",
                "--config", risk_cfg_path
             ], check=True)
             logger.info("Finished. Historical VaR and ES calculated and printed.")
             return 0
         except Exception:
             logger.exception("Risk calculation failed")
             return 4
        
    if hasattr(args, "risk_mc") and args.risk_mc:
         risk_cfg_path = os.path.abspath(
             os.path.join(os.path.dirname(__file__), "option_pricing", "risk", "risk_config.yaml")
         )
         logger.info("Starting Monte Carlo risk calculation with config: %s", risk_cfg_path)
         try:
             import subprocess
             subprocess.run([
                 sys.executable,
                 "-m",
                 "option_pricing.risk.var_es_mc",
                 "--config", risk_cfg_path
             ], check=True)
             logger.info("Finished. Monte Carlo VaR and ES calculated and visualized.")
             return 0
         except Exception:
             logger.exception("Monte Carlo risk calculation failed")
             return 5
    
    if args.model:
        # Run Black-Scholes model
        from option_pricing.models.black_scholes import main as bs_main
        try:
            bs_main()
            logger.info("Black-Scholes model finished successfully.")
        except Exception:
            logger.exception("Black-Scholes model failed")
            return 6

        # Run Monte Carlo model
        from option_pricing.models.monte_carlo import main as mc_main
        try:
            mc_main()
            logger.info("Monte Carlo model finished successfully.")
        except Exception:
            logger.exception("Monte Carlo model failed")
            return 7

        # Run Binomial Tree model
        from option_pricing.models.binomial_tree import main as bt_main
        try:
            bt_main()
            logger.info("Binomial Tree model finished successfully.")
        except Exception:
            logger.exception("Binomial Tree model failed")
            return 8

        # Run Trinomial Tree model
        from option_pricing.models.trinomial_tree import main as ttree_main
        try:
            ttree_main()
            logger.info("Trinomial Tree model finished successfully.")
        except Exception:
            logger.exception("Trinomial Tree model failed")
            return 9

        # Run Finite Difference model
        from option_pricing.models.finite_difference import main as fd_main
        try:
            fd_main()
            logger.info("Finite Difference model finished successfully.")
        except Exception:
            logger.exception("Finite Difference model failed")
            return 10

        # Visualize model comparison
        from option_pricing.models.model_visu import main as visu_main
        try:
            visu_main()
            logger.info("Model comparison visualization finished successfully.")
            return 0
        except Exception:
            logger.exception("Model comparison visualization failed")
            return 13
        
    if args.greeks:
        # Analytical Greeks (Black-Scholes)
        from option_pricing.models.analytical_greeks import main as bs_greeks_main
        try:
            bs_greeks_main()
            logger.info("Analytical Greeks calculated successfully.")
        except Exception:
            logger.exception("Analytical Greeks calculation failed")
            return 11
        # Numerical Greeks (finite difference, binomial, etc.)
        from option_pricing.models.numerical_greeks import main as num_greeks_main
        try:
            num_greeks_main()
            logger.info("Numerical Greeks calculated successfully.")
            return 0
        except Exception:
            logger.exception("Numerical Greeks calculation failed")
            return 12
        
    p.print_help()
    return 1

if __name__ == "__main__":
    raise SystemExit(main())