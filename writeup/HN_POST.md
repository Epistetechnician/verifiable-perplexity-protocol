# Show HN: Verifiable Perplexity Protocol (VPP) — Cryptographic Auditing of Open & Closed-API LLM Loss

**Repo:** https://github.com/Epistetechnician/verifiable-perplexity-protocol  
**Live Browser Verifier (WebCrypto):** https://epistetechnician.github.io/verifiable-perplexity-protocol/

OpenAI, Anthropic, and METR recently proposed pretraining log-perplexity as a cross-lab capability and governance metric—but every reported number today is evaluated on a different private corpus with an unverified harness, so cross-lab series aren't even comparable.

We built **VPP (v0.4)**, an open-source reference protocol for verifiable pretraining loss across both open-weight models (T1) and closed-weight APIs without TEEs (T1.5):

### How it works
1. **O(1) Aggregate Binding (`MerkleSumTree`):** Commits every per-token micro-nat NLL into a BLAKE3 Merkle Sum Tree so a prover cannot commit honest leaves and lie about headline bits-per-byte (BPB). Uses exact canonical UTF-8 byte counts so models with different tokenizers share an identical denominator.
2. **Sublinear O(k) Cross-Hardware Spot-Checking:** Uses offline-verified `drand` quicknet BLS12-381 randomness to re-execute only `<= 32` windows (~49x speedup on Modal L40S CUDA vs Apple Silicon MPS) and adjudicates hardware drift vs. cheating with an anytime-valid betting e-process valid on unbounded NLLs.
3. **Closed APIs Without TEEs (VPP-Closed / T1.5):** Naive `echo=true` scoring lets a closed API peek at token $x_t$ before reporting its loss. VPP-Closed sends **only the strict causal prefix $x_{1..t-1}$** (never $x_t$). Because real APIs cap `top_logprobs` (e.g., `gpt-5.6-luna` enforces `top_logprobs <= 5`, censoring 80% of tokens), we derive an exact **Censored Top-$K$ Tail Lower-Bound Supermartingale** (bounding peeking and tail-capping, though not internal weight identity):
   $$\text{NLL}_{\text{true}}(x_t) \ge -\ln(\min(q_{(K)},\; 1 - \sum_{j=1}^K q_{(j)}))$$
   that keeps honest censored APIs at zero false-positive drift while catching peeking and tail-capping in $O(k)$ calls.
4. **Real Rust TLSNotary MPC-TLS + Triple-Hybrid PQ + Rekor:** Includes a native Rust `tools/vpp-tlsn` crate (`tlsn v0.1.0-beta.1`) that redacts `Authorization` headers and private prompts/messages (`mode="mpc-tls-verified"`), plus `Ed25519 + ML-DSA-87 + SLH-DSA-SHA2-128s` signatures and offline RFC-6962 Sigstore Rekor anchoring.

### Honest limitations
- T1.5 proves a closed API did not peek ahead or shave committed NLLs on challenged positions, **not** internal weight identity (a provider could still route queries to a stronger hidden model, only mitigated by `zkAPI` ephemeral key rotation).
- Post-cutoff Common Crawl + 16 planted high-entropy canaries catch naive leakage, not a lab secretly training on the same fresh web crawl.

### Try breaking it in 10 seconds
```bash
git clone https://github.com/Epistetechnician/verifiable-perplexity-protocol
cd verifiable-perplexity-protocol
python -m vpp demo-fraud          # 5 adversarial attacks
python -m vpp demo-closed-audit   # Censored top-K supermartingale
```
Or click **Verify All Receipts in Browser** at https://epistetechnician.github.io/verifiable-perplexity-protocol/ to verify the 10-model open-weight leaderboard (`Qwen3-8B-Base` at 0.6543 BPB down to `SmolLM2-135M`) and the live `gpt-5.6-luna` Rekor-anchored T1.5 receipt directly in WebCrypto.

Feedback and adversarial red-teaming on `SPEC.md` §9 (the censored-tail e-process) and `tools/vpp-tlsn` are very welcome.
