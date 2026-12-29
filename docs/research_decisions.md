# Experimental Protocol & Research Decisions

## Evolution from DRTU v1 to v3
- **DRTU v1:** Used unbounded negative NLL (`-NLL`) for forgetting. Training stopped safely at step 49/150 due to gradient explosion (`grad_norm = 2976.0`, `loss = -13.14`).
- **DRTU v2:** Replaced `-NLL` with the bounded reference-relative objective $L_{\text{forget}}$ ($\beta=0.1$), stabilizing optimization, but caused **generative collapse** (repeated token ID 364 `" '"`) starting around steps 42–45 because weight and hidden-state anchors did not constrain the output-token logits.
- **DRTU v3:** Added the retain-answer NLL output anchor ($\lambda_o L_{\text{output}}$), calibrated coefficients (`lr=5e-6`, `beta=0.25`, `lambda_w=136187535.3`, `lambda_r=3.5758`, `lambda_o=0.2262` in Stage 8D), and eliminated generative collapse (`0/1417` prompts).
- **Stage 8C vs. Stage 8D:** Stage 8C (`lambda_o=0.1131`) collapsed retention (`retain_Q_A_Prob=0.000482`); doubling `lambda_o` to `0.2262` in Stage 8D restored retention (`0.8527`) and utility (`0.5836`) while maintaining forgetting (`0.6213`).
