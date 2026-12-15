#!/usr/bin/env python3
"""Modal L40S VPP T1 open-weight evaluation worker.

Mounts the self-contained `vpp` package and a pre-built offline corpus snapshot,
evaluates a list of ungated base models forward-only on L40S, and writes signed
receipts + sample Merkle proofs + `artifacts/leaderboard.json` locally.

Usage:
  modal run workers/modal_vpp_eval.py --corpus-dir artifacts/corpus/<root16>
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "abzu-vpp-t1-eval"
VPP_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MODELS = [
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-1.5B",
    "Qwen/Qwen2.5-3B",
    "Qwen/Qwen3-1.7B-Base",
    "EleutherAI/pythia-410m",
    "HuggingFaceTB/SmolLM2-135M",
    "Qwen/Qwen2.5-7B",
]

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.48.0",
        "datasets>=3.0.0",
        "huggingface_hub>=0.28.0",
        "blake3>=1.0.0",
        "cryptography>=43.0.0",
        "accelerate>=1.0.0",
        "safetensors>=0.4.0",
        "zstandard>=0.22.0",
    )
    .env(
        {
            "PYTHONUNBUFFERED": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HUB_DISABLE_TELEMETRY": "1",
        }
    )
    .add_local_dir(str(VPP_ROOT / "vpp"), remote_path="/app/vpp")
)


@app.function(
    image=image,
    gpu="L40S",
    timeout=1200,  # Hard 20-min cap per model (~$0.65 max on L40S at $1.95/hr)
)
def eval_model_remote(
    model_id: str,
    manifest_json: str,
    documents_jsonl: str,
    max_positions: int = 2_000_000,
    batch_size: int = 4,
    dump_leaves: bool = False,
    v02: bool = True,
    dtype: str = "bfloat16",
) -> dict[str, Any]:
    import tempfile

    sys.path.insert(0, "/app")
    from vpp.harness import evaluate_model_on_corpus
    from vpp.scoring import ScoringSpec, ScoringSpecV02

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        corpus_dir = tmp_path / "corpus"
        corpus_dir.mkdir(parents=True, exist_ok=True)
        (corpus_dir / "manifest.json").write_text(manifest_json, encoding="utf-8")
        (corpus_dir / "documents.jsonl").write_text(documents_jsonl, encoding="utf-8")

        out_dir = tmp_path / "out"
        key_path = tmp_path / "ephemeral.pem"
        spec = ScoringSpecV02(dtype=dtype) if v02 else ScoringSpec()

        res = evaluate_model_on_corpus(
            model_id,
            corpus_dir,
            output_dir=out_dir,
            key_path=key_path,
            chain_head_path=None,
            spec=spec,
            hardware="modal-l40s",
            device="cuda",
            batch_size=batch_size,
            max_positions=max_positions,
            dump_leaves=dump_leaves,
        )

        out: dict[str, Any] = {
            "model": model_id,
            "unsigned_receipt": json.loads(
                json.dumps(
                    {
                        k: v
                        for k, v in res.receipt.to_dict().items()
                        if k not in ("signature", "pubkey_hex", "prev_receipt_digest")
                    }
                )
            ),
            "proofs_json": (out_dir / "nll_proofs.json").read_text(encoding="utf-8"),
        }
        if dump_leaves:
            meta_path = out_dir / "nll_leaves_meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            leaves_fname = meta["filename"]
            out["leaves_filename"] = leaves_fname
            out["leaves_bytes"] = (out_dir / leaves_fname).read_bytes()
            out["leaves_meta_json"] = meta_path.read_text(encoding="utf-8")
        return out


@app.local_entrypoint()
def main(
    corpus_dir: str,
    max_positions: int = 2_000_000,
    batch_size: int = 4,
    models: str = "",
    dump_leaves: bool = False,
    output_dir: str = "",
    chain_head: str = "",
    v02: bool = True,
    dtype: str = "bfloat16",
) -> None:
    import subprocess

    cdir = Path(corpus_dir)
    manifest_json = (cdir / "manifest.json").read_text(encoding="utf-8")
    documents_jsonl = (cdir / "documents.jsonl").read_text(encoding="utf-8")

    model_list = [m.strip() for m in models.split(",") if m.strip()] if models else DEFAULT_MODELS

    key_path = VPP_ROOT / "keys" / "vpp_dev_ed25519.pem"
    chain_head_path = Path(chain_head) if chain_head else (VPP_ROOT / "artifacts" / "chain_head.txt")
    runs_dir = Path(output_dir) if output_dir else (VPP_ROOT / "artifacts" / "runs")
    is_custom_output = bool(output_dir)

    receipts_summary: list[dict[str, Any]] = []
    t_total_0 = time.perf_counter()

    sign_helper = (
        "import json, sys; from pathlib import Path; "
        "sys.path.insert(0, sys.argv[1]); "
        "from vpp.receipts import load_or_create_keypair, read_chain_head, sign_receipt, verify_receipt, save_receipt, write_chain_head; "
        "unsigned = json.loads(sys.stdin.read()); "
        "priv, pub = load_or_create_keypair(Path(sys.argv[2])); "
        "chain_p = Path(sys.argv[3]); out_p = Path(sys.argv[4]); "
        "prev = read_chain_head(chain_p); unsigned['prev_receipt_digest'] = prev; "
        "r = sign_receipt(unsigned, priv, pub); "
        "ok, digest = verify_receipt(r, expected_prev_digest=prev, check_prev_digest=True); "
        "assert ok, digest; "
        "save_receipt(r, out_p); write_chain_head(chain_p, digest); "
        "print(json.dumps({'digest': digest, 'receipt': r.to_dict()}))"
    )

    for model_id in model_list:
        print(f"\n=== [Modal L40S] Evaluating {model_id} (max_positions={max_positions:,}) ===", flush=True)
        try:
            remote_out = eval_model_remote.remote(
                model_id=model_id,
                manifest_json=manifest_json,
                documents_jsonl=documents_jsonl,
                max_positions=max_positions,
                batch_size=batch_size,
                dump_leaves=dump_leaves,
                v02=v02,
                dtype=dtype,
            )
            slug = model_id.replace("/", "__")
            out_dir = runs_dir / slug
            out_dir.mkdir(parents=True, exist_ok=True)
            receipt_path = out_dir / "receipt.json"

            proc = subprocess.run(
                [
                    "python3",
                    "-c",
                    sign_helper,
                    str(VPP_ROOT),
                    str(key_path),
                    str(chain_head_path),
                    str(receipt_path),
                ],
                input=json.dumps(remote_out["unsigned_receipt"]),
                text=True,
                capture_output=True,
                check=True,
            )
            signed_info = json.loads(proc.stdout)
            digest = signed_info["digest"]
            receipt = signed_info["receipt"]

            (out_dir / "nll_proofs.json").write_text(remote_out["proofs_json"], encoding="utf-8")
            if dump_leaves and "leaves_filename" in remote_out:
                (out_dir / remote_out["leaves_filename"]).write_bytes(remote_out["leaves_bytes"])
                (out_dir / "nll_leaves_meta.json").write_text(
                    remote_out["leaves_meta_json"], encoding="utf-8"
                )

            bpb = receipt["bits_per_byte_micro"] / 1e6
            nll_tok = receipt["mean_nll_per_token_micro_nats"] / 1e6
            print(
                f"OK {model_id}: bits/byte={bpb:.6f}, nll/tok={nll_tok:.6f}, "
                f"pos={receipt['total_positions']:,}, wall={receipt['wall_clock_seconds']}s, digest={digest[:16]}",
                flush=True,
            )
            receipts_summary.append(receipt)
        except Exception as exc:
            print(f"SKIP/FAIL {model_id}: {exc}", flush=True)

    # Build sorted leaderboard (skip overwriting main leaderboard for custom output_dir)
    receipts_summary.sort(key=lambda r: r["bits_per_byte_micro"])
    total_wall = time.perf_counter() - t_total_0
    if not is_custom_output:
        lb_path = VPP_ROOT / "artifacts" / "leaderboard.json"
        lb_path.write_text(
            json.dumps(
                {
                    "spec_version": "vpp-0.2" if v02 else "vpp-0.1",
                    "sorted_by": "bits_per_byte_micro",
                    "models": receipts_summary,
                },
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"\nLeaderboard written to {lb_path} ({len(receipts_summary)}/{len(model_list)} models, {total_wall:.1f}s total)", flush=True)
    else:
        print(f"\nDone: {len(receipts_summary)}/{len(model_list)} models written to {runs_dir} ({total_wall:.1f}s total)", flush=True)
