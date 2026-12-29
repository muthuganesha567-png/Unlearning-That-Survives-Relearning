# Experimental Protocol

- **Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), 16 GB system RAM, Windows 11.
- **Software:** Python `3.13.5`, PyTorch `2.11.0+cu128`, Transformers `5.27.1`, Datasets `5.2.0`, Accelerate `1.16.0`, SciPy `1.18.1`.
- **Datasets:**
  - **TOFU** (`locuslab/TOFU`): 4,000 Q&A pairs (`forget10`: 400, `retain90`: 3,600, `holdout10`: 400).
  - **MMLU** (`cais/mmlu`, 5-shot test split, 929 questions): `abstract_algebra` (100), `anatomy` (135), `college_computer_science` (100), `high_school_macroeconomics` (390), `high_school_us_history` (204).
- **Relearning Splits (`seed=42`):** `partial_forget_100` (100 Forget10 examples, 39 steps), `held_out_forget_300` (300 unseen Forget10 examples), `retain_control_400` (400 Retain90 examples, 150 steps).
