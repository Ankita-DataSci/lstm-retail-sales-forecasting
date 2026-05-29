# data/download_data.py
# ─────────────────────────────────────────────────────────────
# Downloads the UCI Online Retail Dataset directly from the web
# Real dataset: 541,909 transactions from a UK online retailer (2010-2011)
# Used in 100+ published academic papers — credible for research
# ─────────────────────────────────────────────────────────────

import os
import urllib.request

# ── Where to save the file ───────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
SAVE_DIR = os.path.join(BASE_DIR, "data")
SAVE_PATH = os.path.join(SAVE_DIR, "Online_Retail.xlsx")

# ── Direct download URL (UCI ML Repository) ──────────────────
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"

def download():
    # Create the data folder if it doesn't exist
    os.makedirs(SAVE_DIR, exist_ok=True)

    # Skip download if file already exists
    if os.path.exists(SAVE_PATH):
        print(f"Dataset already exists at: {SAVE_PATH}")
        return

    print("Downloading UCI Online Retail Dataset...")
    print("Source: https://archive.ics.uci.edu/ml/datasets/Online+Retail")
    print("Size: ~23MB — this may take a moment...")

    # urllib downloads the file from the URL and saves it to SAVE_PATH
    urllib.request.urlretrieve(URL, SAVE_PATH)

    print(f"Download complete. Saved to: {SAVE_PATH}")

if __name__ == "__main__":
    download()
