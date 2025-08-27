import os
import pandas as pd
import matplotlib.pyplot as plt

def load_results(output_dir):
    results = {}
    files = {
        "Black-Scholes": "bs_price.csv",
        "Binomial": "binomial_price.csv",
        "Trinomial": "trinomial_price.csv",
        "Monte Carlo": "mc_price.csv",
        "Finite Difference": "fd_price.csv"
    }
    for model, fname in files.items():
        fpath = os.path.join(output_dir, fname)
        if os.path.exists(fpath):
            df = pd.read_csv(fpath)
            price_col = [c for c in df.columns if "price" in c.lower()]
            if price_col:
                results[model] = df[price_col[0]].values[0]
    return results

def plot_model_comparison(results):
    models = list(results.keys())
    prices = [results[m] for m in models]
    plt.figure(figsize=(8, 5))
    bars = plt.bar(models, prices, color="skyblue")
    plt.ylabel("Option Price")
    plt.title("Comparison of Option Pricing Models")

    # Reference price: Black-Scholes
    bsm_price = results.get("Black-Scholes", None)
    for bar, price, model in zip(bars, prices, models):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{price:.2f}", 
                 ha='center', va='bottom', fontsize=10)
        if bsm_price is not None and model != "Black-Scholes":
            pct = 100 * (price - bsm_price) / bsm_price if bsm_price != 0 else 0
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height()*0.5, 
                     f"{pct:+.2f}%", ha='center', va='center', fontsize=9, color="darkred")

    plt.tight_layout()
    plt.show()

def main():
    # Change this path if needed
    output_dir = "d:\\Option_Modelling\\option_pricing\\models\\models_prices"
    results = load_results(output_dir)
    if not results:
        print("No model results found in output directory.")
        return
    plot_model_comparison(results)

if __name__ == "__main__":
    main()