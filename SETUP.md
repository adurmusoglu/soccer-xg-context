## Environment Setup Instructions

### 1. Install the following VS Code extensions:

- Python (Microsoft)
- Jupyter (Microsoft)
- Google Colab (Google)

### 2. Clone the repo

```bash
git clone <repository-url>
cd data-science-final
code .
```

### 3. Create a virtual environment

Run in terminal from code repo:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install dependencies

Run in terminal from code repo:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Configure the notebook kernel

1. Open an `.ipynb` file in VS Code.
2. Click **Select Kernel** in the top-right corner.
3. Select **Python Environments**.
4. Select the `.venv` environment.

Test the setup by running the following cell in main.ipynb:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn

print("Setup successful!")
```

## 6. GPU Acceleration (Optional)

To use Google Colab's cloud computing resources:

1. Open a notebook in VS Code.
2. Click **Select Kernel**.
3. Select **Colab**.
4. Sign in to your Google account.
5. Create a runtime and select GPU as the hardware accelerator.

Note that Colab runs in a separate remote environment.
Local files and installed dependencies are not automatically
transferred to the remote runtime.

## 7. Load Unprocessed and Processed Data

To download the raw StatsBomb data from the [hudl/open-data repository](https://github.com/hudl/open-data)
and build the processed shot tables, run from the repository root:

```bash
python scripts/download_data.py   # raw JSON into data/raw/statsbomb/ (about 3.4 GB)
python scripts/load_data.py       # optional coverage check
python scripts/build_dataset.py   # eligible shots, features and test split into data/processed/
```

Then run the notebooks in order (01 to 05). See [README.md](README.md) for the full run commands.
