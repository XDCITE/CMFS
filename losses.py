"""
SIB training losses — paper Sec. 3.3 – 3.5.

    L_total = L_diff + L_align + η · L_feat                                    (Eq. 15)

    L_diff  = (1/N_ε) ‖ε_θ(x_t, x_c, t) − ε‖²₂                                (Eq. 14)
    L_align = λ_t / (H_z W_z) Σ_{h,w} [ KL(q_VQ ‖ p_θ) + KL(p_θ ‖ q_VQ) ]       (Eq. 7)
    λ_t     = λ · sqrt(γ_t)                                                     (Eq. 8)
    L_feat  = Σ_s (1/N_s) ‖P^(s)(z_s) − ỹ^(s)‖²₂                               (Eq. 13, in model/msib.py)

Implementation notes taken from Sec. 4.2:
  * targets q_VQ are stop-gradient; both KL directions keep gradients through p_θ;
  * the two KL terms are summed (NOT divided by 2);
  * per-sample auxiliary losses are averaged over the batch.
"""
import torch
import torch.nn.functional as F


def diffusion_loss(eps_pred: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    """Unweighted element-wise MSE (Eq. 14)."""
    return F.mse_loss(eps_pred, eps, reduction="mean")


def token_weight(gamma_t: torch.Tensor, lam: float) -> torch.Tensor:
    """λ_t = λ·sqrt(γ_t): 0.600 at t=0 → ≈0.0038 at t=999 under the linear schedule (Sec. 4.4)."""
    return lam * gamma_t.sqrt()


def symmetric_kl_token_loss(logits: torch.Tensor, log_q: torch.Tensor, lambda_t: torch.Tensor) -> torch.Tensor:
    """
    logits   : ℓ_t, predicted token logits            [B, K, H_z, W_z]  (from g_θ(h_t))
    log_q    : log q_VQ(·|x_0), reference (no grad)    [B, K, H_z, W_z]
    lambda_t : per-sample weight λ·sqrt(γ_t)           [B]
    """
    log_q = log_q.detach()
    log_p = F.log_softmax(logits, dim=1)
    p, q = log_p.exp(), log_q.exp()
    kl_qp = (q * (log_q - log_p)).sum(dim=1)      # KL(q‖p) per location  [B,H,W]  (coverage)
    kl_pq = (p * (log_p - log_q)).sum(dim=1)      # KL(p‖q) per location  [B,H,W]  (penalize mass on low-q codes)
    per_sample = (kl_qp + kl_pq).mean(dim=(1, 2))  # 1/(H_z W_z) Σ_{h,w}
    return (lambda_t.view(-1) * per_sample).mean()  # batch mean
