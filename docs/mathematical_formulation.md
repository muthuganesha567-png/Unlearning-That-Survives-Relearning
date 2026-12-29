# Mathematical Formulation (DRTU v3)

$$L_{\text{total}}(\theta) = L_{\text{forget}}(\theta) + \lambda_w L_{\text{weight}}(\theta) + \lambda_r L_{\text{representation}}(\theta) + \lambda_o L_{\text{output}}(\theta)$$

1. **Forgetting Term ($L_{\text{forget}}$):**
   $$L_{\text{forget}}(\theta) = -\frac{2}{\beta}\log\sigma\big(\beta\,(n_\theta(x_f, y_f) - n_{\text{ref}}(x_f, y_f))\big)$$
   where $n_\theta$ is the token-mean NLL on `forget10` answer tokens and $n_{\text{ref}}$ is the frozen precomputed NLL from the original fine-tuned model ($\beta = 0.25$).
2. **Weight Anchor ($L_{\text{weight}}$):**
   $$L_{\text{weight}}(\theta) = \frac{1}{N_p}\|\theta - \theta_0\|_2^2, \quad N_p = 1{,}235{,}814{,}400, \quad \lambda_w = 136{,}187{,}535.3$$
3. **Representation Anchor ($L_{\text{representation}}$):**
   $$L_{\text{representation}}(\theta) = \frac{1}{4}\sum_{l=13}^{16}\big(1 - \cos(h_\theta^l(x_r), h_{\theta_0}^l(x_r))\big), \quad \lambda_r = 3.5758$$
   computed over `retain90` answer-only tokens.
4. **Output Anchor ($L_{\text{output}}$):**
   $$L_{\text{output}}(\theta) = \mathcal{L}_{\text{NLL}}(\theta; x_r, y_r), \quad \lambda_o = 0.2262$$
   computed as token-mean NLL over `retain90` answer tokens (not KL divergence).
