# Post-training in numbers: the DPO loss and GRPO's group-relative advantage
import numpy as np

def dpo_loss(logp_chosen, logp_rejected, ref_chosen, ref_rejected, beta=0.1):
    """-log σ(β[(log π(y_w) - log π_ref(y_w)) - (log π(y_l) - log π_ref(y_l))])"""
    margin = beta * ((logp_chosen - ref_chosen) - (logp_rejected - ref_rejected))
    return float(np.mean(np.log1p(np.exp(-margin))))

ref_w, ref_l = np.array([-12.0, -20.0]), np.array([-11.0, -18.0])     # reference model log-probs
print(f"DPO at start (policy = reference): {dpo_loss(ref_w, ref_l, ref_w, ref_l):.3f}  (= ln 2)")
print(f"DPO after learning to prefer y_w:  {dpo_loss(ref_w + 3, ref_l - 3, ref_w, ref_l):.3f}")

def grpo_advantages(rewards):
    """No critic network: each answer is scored against the other answers to the SAME prompt."""
    r = np.asarray(rewards, float)
    return (r - r.mean()) / (r.std() + 1e-6)

# 6 sampled answers to one maths question, verifiable reward: 1 if the final number is right
print("GRPO advantages:", np.round(grpo_advantages([1, 0, 0, 1, 1, 0]), 2))
