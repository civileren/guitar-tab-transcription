"""Playability loss (proposal, "Novel Contribution" 1).

Bir frame'de iki telde basılı perdeler arasındaki fark el açıklığını (MAX_SPAN = 4)
aşarsa ceza verilir. Ağ olasılık ürettiği için cezanın beklenen değeri alınır:

  p_s(f)   = s telinin f perdesinde (f = 1..19) basılı olma olasılığı (softmax)
  C(f, g)  = max(0, |f - g| - MAX_SPAN)     aşılan perde sayısı
  ceza     = sum_{s < u} sum_{f,g} p_s(f) * p_u(g) * C(f, g)

Açık teller (perde 0) ve sessiz teller ceza almaz, çünkü eli bağlamazlar.
Teller bağımsız kabul edilir; böylece ceza matris çarpımıyla hesaplanır ve türevlenebilir.
"""
import torch

from src.eval.playability import MAX_SPAN


def span_cost(num_frets=19, max_span=MAX_SPAN, device=None):
    f = torch.arange(1, num_frets + 1, dtype=torch.float32, device=device)
    return torch.relu((f[:, None] - f[None, :]).abs() - max_span)   # (19, 19)


def playability_loss(tab_logits, max_span=MAX_SPAN):
    """tab_logits (B, T, 6, 21) -> skaler: frame başına beklenen aşım (perde)."""
    probs = tab_logits.softmax(-1)[..., 2:]          # sınıf 2.. = perde 1..19
    C = span_cost(probs.shape[-1], max_span, probs.device)
    pair = torch.einsum("btsf,fg,btug->btsu", probs, C, probs)   # (B, T, 6, 6)
    upper = torch.triu(torch.ones(6, 6, device=probs.device), diagonal=1)
    return (pair * upper).sum((-1, -2)).mean()
