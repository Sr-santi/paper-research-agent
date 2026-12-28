"""Core of Search-R1 in a tiny, numpy/torch-only form.

Two things make up the method (and both are the paper's main idea):
  * the multi-turn interleaved rollout: the policy emits reasoning tokens and
    <search> segments, the search engine returns an <information> block that is
    appended to the context, until the policy emits <answer>;
  * retrieved-token loss masking: every loss (policy gradient + KL) is computed
    only over tokens the policy generated; retrieved tokens are excluded.
The numeric core is a group-relative (GRPO) policy gradient step with an
outcome-only reward, operating on token indices.

Token convention used by this compact port: the policy first emits the search
query tokens, then the SEARCH trigger token which closes the query; the engine
appends the documents (gen_mask = 0) plus an INFOM token and the policy keeps
generating.  ANSWER closes the episode.
"""
import torch
import torch.nn.functional as F

SEARCH, ANSWER, INFOM, PAD = 1, 0, 2, 3


def rollout(policy, contexts, search_fn, max_turns=2, topk=2, max_new=8,
            sample=True, temperature=1.0, generator=None):
    """Multi-turn interleaved search rollout (Algorithm 1 of the paper).

    policy    : f(torch.LongTensor[B, T]) -> logits[B, T, V]
    contexts  : list[list[int]] -- the visible token ids of each example
    search_fn : f(queries: list[str]) -> list[list[int]]  (ranked document ids)
    Returns dict: seq, gen_mask (1 = policy token, 0 = environment token),
    searches.
    """
    B = len(contexts)
    seq = [[] for _ in range(B)]
    gen_mask = [[] for _ in range(B)]
    done = [False] * B
    searches = [0] * B

    for _turn in range(max_turns * 2 + 2):
        if all(done) or max(len(s) for s in seq) >= max_new:
            break
        rows = [contexts[i] + seq[i] for i in range(B)]
        L = max(len(r) for r in rows)
        inp = torch.full((B, L), PAD, dtype=torch.long)
        for i, r in enumerate(rows):
            inp[i, :len(r)] = torch.tensor(r, dtype=torch.long)
        with torch.no_grad():
            logits = policy(inp)
        nxt = logits[torch.arange(B), torch.tensor([len(r) - 1 for r in rows]), :]
        if sample:
            probs = F.softmax(nxt / temperature, dim=-1)
            nxt_id = torch.multinomial(probs, 1, generator=generator).squeeze(1)
        else:
            nxt_id = nxt.argmax(-1)

        for i in range(B):
            if done[i]:
                continue
            t = int(nxt_id[i])
            seq[i].append(t)
            gen_mask[i].append(1)
            if t == ANSWER:
                done[i] = True
            elif t == SEARCH and searches[i] < max_turns:
                searches[i] += 1
                q = " ".join(str(x) for x in seq[i][-5:-1])
                docs = search_fn([q])[0]
                for d in docs[:topk]:
                    seq[i].append(int(d))
                    gen_mask[i].append(0)      # retrieved: never optimised
                seq[i].append(INFOM)
                gen_mask[i].append(0)
    return {"seq": seq, "gen_mask": gen_mask, "searches": searches}


def masked_policy_gradient_loss(logits, target, gen_mask, advantage,
                                ref_logits=None, kl_coef=0.0):
    """Token-level log-prob loss computed ONLY on policy-generated tokens."""
    logp = F.log_softmax(logits, -1).gather(1, target.unsqueeze(1)).squeeze(1)
    mask = gen_mask.float()
    loss = -(advantage * logp * mask).sum() / mask.sum().clamp(min=1)
    if ref_logits is not None and kl_coef > 0:
        rlp = F.log_softmax(ref_logits, -1).gather(1, target.unsqueeze(1)).squeeze(1)
        loss = loss + kl_coef * ((logp - rlp) * mask).sum() / mask.sum().clamp(min=1)
    return loss


def group_advantage(rewards, eps=1e-6):
    """Group-relative advantage (GRPO) from outcome rewards [B]."""
    r = torch.as_tensor(rewards, dtype=torch.float32)
    return (r - r.mean()) / (r.std(unbiased=False) + eps)
