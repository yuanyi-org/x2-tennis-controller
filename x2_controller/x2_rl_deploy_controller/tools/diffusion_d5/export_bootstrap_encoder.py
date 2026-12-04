#!/usr/bin/env python3
"""Export the missing bootstrap encoder from the SAME frozen mixed-10k VAE.

The accepted D5 parity export provides the denoiser and the deployment decoder only.  Bootstrap
needs the deterministic-mean encoder of the identical frozen VAE cohort member
(`reference float32[1,68] -> latent float32[1,32]`, deterministic mu), with the frozen reference
normalizer applied inside the graph so the C++ side adds no extra normalization.

The tool reuses the real mjlab export and loading APIs:

* `distillation.export._EncoderGraph` is the frozen encoder graph wrapper;
* `distillation.export._graph_metadata` stamps the legacy loader's identity metadata;
* `replay_integration.load_active_contract` and `load_vae_decoder` load the frozen contract and
  the cohort member with the pinned VAE digest (the same calls `validate.py:_run` uses).

It then checks, at FP32 `atol = rtol = 1e-5`: the wrapper equals the native
`ConditionalVAE.encode` deterministic mean, and the exported ONNX graph equals the wrapper.  It
writes a NEW private output directory and never modifies the checkpoint, the manifest or mjlab.

Run from the mjlab repository root with the mjlab CPU environment:

  export CUDA_VISIBLE_DEVICES=''
  export PYTHONDONTWRITEBYTECODE=1
  export UV_PROJECT_ENVIRONMENT=/home/agiuser/projects/mjlab/.venv
  uv run --no-sync python <this file> \
    --repo-root /home/agiuser/projects/mjlab \
    --contract docs/plans/beyondmimic_diffusion_d1_no_mixtures_contract.yaml \
    --vae-checkpoint logs/distillation/mixed-10k/checkpoint-final.pt \
    --vae-manifest configs/distillation/x2_tennis_mixed.yaml \
    --vae-member tennis_001 --model-id MODEL --contract-id CONTRACT \
    --out NEW_PRIVATE_DIR

The command loads torch and ONNX Runtime on CPU and can take more than two minutes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch


class ExportError(RuntimeError):
    """The bootstrap encoder could not be built or verified."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _probe(seed: int = 20261008) -> np.ndarray:
    rng = np.random.default_rng(seed)
    probe = rng.standard_normal((1, 68)).astype(np.float32)
    probe[0, :4] = [1.0, -1.0, 0.5, -0.25]
    return probe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--vae-checkpoint", required=True, type=Path)
    parser.add_argument("--vae-manifest", required=True, type=Path)
    parser.add_argument("--vae-member", default="tennis_001")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--contract-id", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--atol", type=float, default=1.0e-5)
    parser.add_argument("--rtol", type=float, default=1.0e-5)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    repo_root = Path(args.repo_root).resolve()
    for value in (args.contract, args.vae_checkpoint, args.vae_manifest):
        if not value.is_file():
            print(f"export_bootstrap_encoder: missing source {value}", file=sys.stderr)
            return 1
    output = Path(args.out)
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        print(f"export_bootstrap_encoder: output directory {output} is not empty", file=sys.stderr)
        return 1
    source_root = repo_root / "src"
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))

    from mjlab.tasks.tracking.diffusion.replay_integration import (  # noqa: PLC0415
        load_active_contract,
        load_vae_decoder,
    )
    from mjlab.tasks.tracking.distillation.export import (  # noqa: PLC0415
        EXPORT_OPSET,
        _EncoderGraph,
        _graph_metadata,
    )

    try:
        torch.set_grad_enabled(False)
        contract = load_active_contract(args.contract)
        vae = load_vae_decoder(
            args.vae_checkpoint,
            manifest_path=args.vae_manifest,
            repo_root=repo_root,
            member=args.vae_member,
            contract=contract,
            vae_checkpoint_sha256=contract.vae_sha256,
            device="cpu",
        )
        model = vae.model
        if int(model.schema.reference_dim) != 68:
            raise ExportError("loaded VAE reference width is not 68")
        graph = _EncoderGraph(model).eval()
        probe_np = _probe()
        probe = torch.from_numpy(probe_np)
        with torch.no_grad():
            native_mu, _logvar = model.encode(probe)
            wrapped_mu = graph(probe)
        if wrapped_mu.shape != (1, 32) or native_mu.shape != (1, 32):
            raise ExportError(
                f"encoder latent shape is {tuple(wrapped_mu.shape)}, expected (1, 32)"
            )
        wrapper_vs_native = float(torch.max(torch.abs(native_mu - wrapped_mu)).item())
        if wrapper_vs_native > args.atol + args.rtol * float(torch.max(torch.abs(native_mu)).item()):
            raise ExportError(
                f"encoder graph does not reproduce the deterministic mean encoder: {wrapper_vs_native}"
            )

        output.mkdir(parents=True, exist_ok=True)
        onnx_path = output / "encoder.onnx"
        previous_fastpath = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)
        try:
            torch.onnx.export(
                graph,
                (probe,),
                str(onnx_path),
                input_names=["reference"],
                output_names=["latent"],
                dynamic_axes={"reference": {0: "batch"}, "latent": {0: "batch"}},
                opset_version=EXPORT_OPSET,
                do_constant_folding=True,
                dynamo=False,
                verbose=False,
            )
        finally:
            torch.backends.mha.set_fastpath_enabled(previous_fastpath)
        _graph_metadata(
            onnx_path,
            model_id=args.model_id,
            contract_id=args.contract_id,
            graph="encoder",
        )

        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        onnx_mu = session.run(["latent"], {"reference": probe_np})[0]
        onnx_vs_torch = float(np.max(np.abs(onnx_mu - wrapped_mu.numpy())))
        tolerance = args.atol + args.rtol * float(np.max(np.abs(wrapped_mu.numpy())))
        if not onnx_vs_torch <= tolerance:
            raise ExportError(
                f"encoder ONNX/PyTorch FP32 mismatch: {onnx_vs_torch} > {tolerance}"
            )
    except ExportError as exc:
        print(f"export_bootstrap_encoder: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - report the loader/export failure explicitly
        print(f"export_bootstrap_encoder: frozen VAE loading or export failed: {exc}", file=sys.stderr)
        return 1

    report = {
        "output": str(onnx_path.resolve()),
        "encoder_onnx_sha256": _sha256(onnx_path),
        "vae_checkpoint_sha256": _sha256(args.vae_checkpoint),
        "vae_manifest_sha256": _sha256(args.vae_manifest),
        "vae_member": args.vae_member,
        "model_id": args.model_id,
        "contract_id": args.contract_id,
        "inputs": {"reference": [1, 68]},
        "outputs": {"latent": [1, 32]},
        "latent_convention": "deterministic_encoder_mu_actually_passed_to_decoder",
        "wrapper_vs_native_max_abs": wrapper_vs_native,
        "onnx_vs_torch_fp32_max_abs": onnx_vs_torch,
        "atol": args.atol,
        "rtol": args.rtol,
        "opset": EXPORT_OPSET,
        "dynamic_batch_axis": True,
        "graph_wrapper": "mjlab.tasks.tracking.distillation.export._EncoderGraph",
    }
    (output / "encoder_report.json").write_bytes(
        json.dumps(report, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
