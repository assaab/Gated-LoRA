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

## How It Works

The project is designed around a core concept: **a single, frozen GPT-2 base model enhanced with multiple, isolated LoRA adapters for different domains, which can be selected at runtime through a gating mechanism.**

Here is a breakdown of how the different parts of the code achieve this:

### 1. Single Frozen Base Model

The principle of keeping the large pretrained model static and only training small, efficient adapters is a key aspect of the implementation.

-   **`config/config.py`**: The `freeze_pretrained_base: True` setting explicitly defines this behavior as a configurable parameter.
-   **`src/models/model_definition.py`**: In the `PretrainedGatedLoRATransformer` class, the constructor directly freezes the base model's parameters upon initialization.
-   **`scripts/train.py`**: The main training script adds another layer of certainty by re-enforcing this rule before the training loop for each domain begins.

### 2. Isolated Per-Domain LoRA Adapters

This is the most critical concept. The code ensures that each domain's adapter is trained independently, without interfering with the others.

-   **`src/models/model_definition.py`**:
    -   The `LoRALinearMultiDomain` class maintains a `ModuleDict` of LoRA adapters, keyed by their `domain_id`. This creates a distinct set of weights for each domain.
    -   The `lora_params_for_domain(domain_id)` method in `PretrainedGatedLoRATransformer` is designed to gather trainable parameters *only* for the specified domain.
-   **`scripts/train.py`**: The training loop masterfully enforces isolation:
    1.  It iterates through each domain one by one.
    2.  Before training a domain's adapter, it freezes all parameters in the entire model.
    3.  It then calls `model.lora_params_for_domain(domain_id)` to get the parameters for **only the current domain's adapter**.
    4.  It unfreezes *only* this specific set of parameters.
    5.  Finally, the optimizer is created with just this small group of trainable parameters.

This process guarantees that when training the "math" adapter, the weights for the "physics" or "chemistry" adapters cannot be updated.

### 3. Runtime Gating Mechanism

The ability to select which adapter to use at inference time is implemented cleanly and efficiently.

-   **`src/models/model_definition.py`**:
    -   The `DomainContext` class acts as a simple, shared state manager that holds the `active_domain`.
    -   The `PretrainedGatedLoRATransformer.forward` method sets this `active_domain` just before computation.
    -   The `LoRALinearMultiDomain.forward` method reads the active domain from the context and, if it matches one of its registered adapters, applies its specific LoRA transformation.
-   **`scripts/predict.py` (via the `serve_run` function)**: This demonstrates the gating mechanism in action. It takes a human-readable `domain_key` (e.g., "math"), translates it to a `domain_id`, and passes it to the model. This effectively "opens the gate" for that domain's adapter for a single inference request.

This architecture ensures a modular, efficient, and scalable way to specialize a single large language model for multiple distinct tasks or domains.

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
