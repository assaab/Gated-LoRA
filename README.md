# Gated LoRA for Isolated Domains

This project demonstrates how to use a single frozen GPT-2 model with multiple, isolated LoRA (Low-Rank Adaptation) adapters for different domains. A gating mechanism allows for selecting the appropriate domain-specific adapter at runtime.

## Project Structure

- `config/`: Configuration files.
- `data/`: For storing raw and processed data.
- `models/`: For storing trained model artifacts.
- `notebooks/`: Jupyter notebooks for exploration and experimentation.
- `scripts/`: Scripts for training and prediction.
  - `train.py`: Main script to start model training.
  - `predict.py`: Script to run inference with a trained model.
- `src/`: Source code.
  - `data/data_loader.py`: Data loading and preprocessing.
  - `features/`: Feature engineering.
  - `models/model_definition.py`: Model architecture definitions.
  - `models/training_utils.py`: Training loops, evaluation, and other model utilities.
  - `utils/helpers.py`: Helper functions.
- `tests/`: Unit tests.
- `requirements.txt`: Project dependencies.

## Setup

1.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### Training

To train the model with domain-specific LoRA adapters:

```bash
python scripts/train.py
```

### Prediction

To run inference using a trained model and a specific domain adapter:

```bash
python scripts/predict.py
```

You will need to modify `scripts/predict.py` to load your trained model checkpoint.
