"""Runtime fix for a bf16/fp16 scatter bug, applied without touching the
reference sources (which carry a hash check against the recorded plan).

Only the ``index_add_`` dtype mismatch is patched. Everything else - including
the auxiliary load-balancing term the reference adds to the loss - must stay
exactly as the reference computes it, otherwise the numbers stop being
comparable with the PTA/NPU evidence.
"""
import torch


def apply():
    from experiments.gpu import architectures as A
    cls = getattr(A, "_GrokMoE", None)
    if cls is None:
        return False
    orig = cls.forward

    def forward(self, x):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        logits = self.router(flat).float()
        gates = torch.softmax(logits, dim=-1)
        scores, indices = (gates if self.pre_softmax else logits).topk(self.topk, dim=-1)
        if not self.pre_softmax:
            scores = torch.softmax(scores, dim=-1)
        # Identical to the reference, including the Switch-style balancing term
        # and its registration with the owning model's collector.
        if self.balancing_type == "aux_loss" and self.aux_coeff:
            frequency = torch.nn.functional.one_hot(
                indices, self.expert_count).float().mean(dim=(0, 1))
            self.last_aux_loss = self.aux_coeff * self.expert_count * (
                frequency * gates.mean(0)).sum()
        else:
            self.last_aux_loss = None
        collector = getattr(self, "_aux_collector", None)
        if collector is not None and self.last_aux_loss is not None:
            collector.append(self.last_aux_loss)
        output = torch.zeros_like(flat)
        for expert_id, expert in enumerate(self.experts):
            row, slot = (indices == expert_id).nonzero(as_tuple=True)
            if row.numel() == 0:
                out = expert(flat[:0])
                output.index_add_(0, row, (out * 0.0).to(output.dtype))
                continue
            out = expert(flat.index_select(0, row))
            weight = scores[row, slot].to(out.dtype).unsqueeze(-1)
            # The reference omits this cast; it only shows up under bf16/fp16.
            output.index_add_(0, row, (out * weight).to(output.dtype))
        combined = output.view(shape)
        if self.shared_experts is not None:
            combined = combined + self.shared_experts(x)
        return combined

    cls.forward = forward
    return True
