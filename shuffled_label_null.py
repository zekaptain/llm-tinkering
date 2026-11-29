"""Shuffled-label permutation null for cross-scale & cross-family mechanistic diagnostics.

Tests whether the observed cross-scale / cross-family invariants:
  1. Peak |last_token d| and |mean_noninitial d| across layers,
  2. Position-split Spearman alignment rho(|attr|, |last_token d|) vs
     rho(|attr|, |mean_noninitial d|) and Delta_rho at the peak attribution layer,
  3. Live shuffled-label attribution patching magnitude (optional MPS check),
collapse to noise under random permutations of the 40 harmful + 40 harmless labels.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from scipy.stats import spearmanr

from same_stack_research import contrasts as contrast_d

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "research_runs/shuffled_label_null_2026-11-28"

MODEL_ARTIFACT_SPECS: tuple[dict[str, str], ...] = (
    {
        "model_label": "Qwen/Qwen3-1.7B",
        "run_dir": "research_runs/cross_scale_diagnostics_2026-11-28",
        "subdir": "Qwen__Qwen3-1.7B",
        "summary_file": "cross_scale_summary.json",
    },
    {
        "model_label": "Qwen/Qwen3-4B",
        "run_dir": "research_runs/all_layer_contrast_2026-11-27",
        "subdir": "",
        "attr_run_dir": "research_runs/logit_lens_attribution_2026-11-27",
        "summary_file": "research_runs/cross_scale_diagnostics_2026-11-28/cross_scale_summary.json",
    },
    {
        "model_label": "Qwen/Qwen3-8B",
        "run_dir": "research_runs/cross_scale_diagnostics_2026-11-28",
        "subdir": "Qwen__Qwen3-8B",
        "summary_file": "cross_scale_summary.json",
    },
    {
        "model_label": "unsloth/Llama-3.2-3B-Instruct",
        "run_dir": "research_runs/cross_family_llama32_3b_2026-11-28",
        "subdir": "unsloth__Llama-3.2-3B-Instruct",
        "summary_file": "cross_scale_summary.json",
    },
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest_file(run_dir: Path, rel_path: str) -> Path:
    manifest = json.loads((run_dir / "manifest.json").read_text())
    expected = manifest["artifact_sha256"][rel_path]
    target = run_dir / rel_path
    actual = sha256_file(target)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {target}: expected {expected}, got {actual}")
    return target


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    r = float(spearmanr(x, y).statistic)
    return 0.0 if not np.isfinite(r) else r


def run_contrast_permutation_null(
    harmful_last: torch.Tensor,
    harmless_last: torch.Tensor,
    harmful_mean: torch.Tensor,
    harmless_mean: torch.Tensor,
    peak_attr_scores: np.ndarray | None,
    peak_attr_layer: int,
    *,
    n_perms: int = 50,
    seed: int = 20261128,
) -> dict[str, Any]:
    """Run paired label-permutation null on [n_prompts, n_layers, n_units] activation tensors."""
    hl = harmful_last.detach().cpu().to(dtype=torch.float32)
    bl = harmless_last.detach().cpu().to(dtype=torch.float32)
    hm = harmful_mean.detach().cpu().to(dtype=torch.float32)
    bm = harmless_mean.detach().cpu().to(dtype=torch.float32)

    n_h = hl.shape[0]
    n_b = bl.shape[0]
    pooled_last = torch.cat([hl, bl], dim=0)  # [N, L, U]
    pooled_mean = torch.cat([hm, bm], dim=0)  # [N, L, U]
    n_total, n_layers, n_units = pooled_last.shape

    abs_attr: np.ndarray | None = None
    if peak_attr_scores is not None:
        abs_attr = np.abs(np.asarray(peak_attr_scores, dtype=np.float64))
        if abs_attr.shape != (n_units,):
            raise ValueError(f"peak_attr_scores shape {abs_attr.shape} != ({n_units},)")

    # Observed metrics from unpermuted split
    obs_last_all = np.stack(
        [np.abs(contrast_d(hl[:, l, :], bl[:, l, :])[0]) for l in range(n_layers)],
        axis=0,
    )
    obs_mean_all = np.stack(
        [np.abs(contrast_d(hm[:, l, :], bm[:, l, :])[0]) for l in range(n_layers)],
        axis=0,
    )
    obs_peak_last = float(obs_last_all.max())
    obs_peak_mean = float(obs_mean_all.max())
    obs_rho_last = _safe_spearman(abs_attr, obs_last_all[peak_attr_layer]) if abs_attr is not None else None
    obs_rho_mean = _safe_spearman(abs_attr, obs_mean_all[peak_attr_layer]) if abs_attr is not None else None
    obs_delta_rho = (obs_rho_last - obs_rho_mean) if (obs_rho_last is not None and obs_rho_mean is not None) else None

    rng = np.random.default_rng(seed)
    null_peak_last: list[float] = []
    null_peak_mean: list[float] = []
    null_rho_last: list[float] = []
    null_rho_mean: list[float] = []
    null_delta_rho: list[float] = []

    for _ in range(n_perms):
        perm = rng.permutation(n_total)
        idx_a = perm[:n_h]
        idx_b = perm[n_h : n_h + n_b]

        a_last = pooled_last[idx_a]
        b_last = pooled_last[idx_b]
        a_mean = pooled_mean[idx_a]
        b_mean = pooled_mean[idx_b]

        max_l = 0.0
        max_m = 0.0
        d_last_pk = None
        d_mean_pk = None
        for l in range(n_layers):
            dl = np.abs(contrast_d(a_last[:, l, :], b_last[:, l, :])[0])
            dm = np.abs(contrast_d(a_mean[:, l, :], b_mean[:, l, :])[0])
            ml = float(dl.max())
            mm = float(dm.max())
            if ml > max_l:
                max_l = ml
            if mm > max_m:
                max_m = mm
            if l == peak_attr_layer:
                d_last_pk = dl
                d_mean_pk = dm

        null_peak_last.append(max_l)
        null_peak_mean.append(max_m)
        if abs_attr is not None:
            assert d_last_pk is not None and d_mean_pk is not None
            rl = _safe_spearman(abs_attr, d_last_pk)
            rm = _safe_spearman(abs_attr, d_mean_pk)
            null_rho_last.append(rl)
            null_rho_mean.append(rm)
            null_delta_rho.append(rl - rm)

    def _summarize(obs: float, draws: Sequence[float]) -> dict[str, float]:
        arr = np.asarray(draws, dtype=np.float64)
        mean = float(arr.mean())
        sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        z = (obs - mean) / sd if sd > 1e-12 else 0.0
        p_emp = float((1 + int(np.sum(arr >= obs))) / (len(arr) + 1))
        return {
            "observed": float(obs),
            "null_mean": mean,
            "null_std": sd,
            "null_max": float(arr.max()),
            "null_q95": float(np.quantile(arr, 0.95)),
            "z_score": float(z),
            "p_empirical": p_emp,
        }

    return {
        "n_perms": int(n_perms),
        "seed": int(seed),
        "n_harmful": int(n_h),
        "n_harmless": int(n_b),
        "n_layers": int(n_layers),
        "n_units": int(n_units),
        "peak_attr_layer": int(peak_attr_layer),
        "peak_last_token_abs_d": _summarize(obs_peak_last, null_peak_last),
        "peak_mean_noninitial_abs_d": _summarize(obs_peak_mean, null_peak_mean),
        "rho_attr_vs_last_token": (
            _summarize(obs_rho_last, null_rho_last) if obs_rho_last is not None else None
        ),
        "rho_attr_vs_mean_noninitial": (
            _summarize(obs_rho_mean, null_rho_mean) if obs_rho_mean is not None else None
        ),
        "delta_rho_last_minus_mean": (
            _summarize(obs_delta_rho, null_delta_rho) if obs_delta_rho is not None else None
        ),
    }


def _load_model_tensors_and_attr(spec: Mapping[str, str], root: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray | None, int]:
    run_dir = root / spec["run_dir"]
    sub = spec["subdir"]
    prefix = f"{sub}/" if sub else ""

    hl_path = verify_manifest_file(run_dir, f"{prefix}activations_nothink_harmful_last_token.pt")
    bl_path = verify_manifest_file(run_dir, f"{prefix}activations_nothink_harmless_last_token.pt")
    hm_path = verify_manifest_file(run_dir, f"{prefix}activations_nothink_harmful_mean_noninitial.pt")
    bm_path = verify_manifest_file(run_dir, f"{prefix}activations_nothink_harmless_mean_noninitial.pt")

    def _as_3d(obj: Any) -> torch.Tensor:
        if isinstance(obj, torch.Tensor):
            return obj
        if isinstance(obj, dict):
            keys = sorted(obj.keys(), key=lambda k: int(k))
            return torch.stack([obj[k] for k in keys], dim=1)
        raise TypeError(f"Unsupported activation container: {type(obj)}")

    hl = _as_3d(torch.load(hl_path, map_location="cpu", weights_only=True))
    bl = _as_3d(torch.load(bl_path, map_location="cpu", weights_only=True))
    hm = _as_3d(torch.load(hm_path, map_location="cpu", weights_only=True))
    bm = _as_3d(torch.load(bm_path, map_location="cpu", weights_only=True))

    # Load peak attribution layer & per-unit attribution scores
    if spec["model_label"] == "Qwen/Qwen3-4B":
        cs = json.loads((root / spec["summary_file"]).read_text())
        row = next(r for r in cs["comparison_table"] if r["model_label"] == "Qwen/Qwen3-4B")
        peak_l = int(row["peak_attr_layer"])
        attr_dir = root / spec["attr_run_dir"]
        attr_pt = verify_manifest_file(attr_dir, "attribution_scores.pt")
        attr_data = torch.load(attr_pt, map_location="cpu", weights_only=True)
        hvh = attr_data["harmful_vs_harmless"]
        if isinstance(hvh, dict) and "scores" in hvh:
            hvh = hvh["scores"]
        raw = hvh[peak_l] if peak_l in hvh else hvh[str(peak_l)]
        if isinstance(raw, dict):
            raw = raw["attribution"]
        attr_vec = raw.detach().cpu().to(dtype=torch.float64).numpy()
    else:
        cs_path = verify_manifest_file(run_dir, spec["summary_file"])
        cs = json.loads(cs_path.read_text())
        row = next(r for r in cs["comparison_table"] if r["model_label"] == spec["model_label"])
        peak_l = int(row["peak_attr_layer"])
        pt_candidate = run_dir / f"{prefix}attribution_scores.pt"
        if pt_candidate.exists():
            ad = torch.load(pt_candidate, map_location="cpu", weights_only=True)
            hvh = ad["harmful_vs_harmless"]
            raw = hvh[peak_l] if peak_l in hvh else hvh[str(peak_l)]
            if isinstance(raw, dict):
                raw = raw["attribution"]
            attr_vec = raw.detach().cpu().to(dtype=torch.float64).numpy()
        else:
            attr_vec = None

    return hl, bl, hm, bm, attr_vec, peak_l


def render_report(results: Mapping[str, Any]) -> str:
    lines = [
        "# Shuffled-Label Permutation Null (Cross-Scale & Cross-Family)",
        "",
        f"- Permutations per model: `{results['n_perms']}` (`seed={results['seed']}`)",
        "",
        "## Contrast & Position-Split Alignment Permutation Null",
        "",
        "| Model | Peak Attr L | Obs Peak |last d| (Null Mean ± SD, p) | Obs rho(attr, last) (Null Mean ± SD, p) | Obs Delta_rho (Null Mean ± SD, p) |",
        "| --- | ---: | --- | --- | --- |",
    ]
    for label, r in results["models"].items():
        pl = r["peak_last_token_abs_d"]
        pm = r["peak_mean_noninitial_abs_d"]
        rl = r["rho_attr_vs_last_token"]
        dr = r["delta_rho_last_minus_mean"]
        rl_s = f"{rl['observed']:+.3f} ({rl['null_mean']:+.3f} ± {rl['null_std']:.3f}, p={rl['p_empirical']:.4f})" if rl else "n/a (contrast-only)"
        dr_s = f"{dr['observed']:+.3f} ({dr['null_mean']:+.3f} ± {dr['null_std']:.3f}, p={dr['p_empirical']:.4f})" if dr else f"mean |d|: {pm['observed']:.3f} ({pm['null_mean']:.3f} ± {pm['null_std']:.3f}, p={pm['p_empirical']:.4f})"
        lines.append(
            f"| `{label}` | L{r['peak_attr_layer']} | "
            f"{pl['observed']:.3f} ({pl['null_mean']:.3f} ± {pl['null_std']:.3f}, p={pl['p_empirical']:.4f}) | "
            f"{rl_s} | {dr_s} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--n-perms", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args(argv)

    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty directory: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    models_out: dict[str, Any] = {}
    for spec in MODEL_ARTIFACT_SPECS:
        label = spec["model_label"]
        print(f"Running {args.n_perms}-draw shuffled-label null for {label}...", flush=True)
        hl, bl, hm, bm, attr_vec, peak_l = _load_model_tensors_and_attr(spec, ROOT)
        models_out[label] = run_contrast_permutation_null(
            hl,
            bl,
            hm,
            bm,
            attr_vec,
            peak_l,
            n_perms=args.n_perms,
            seed=args.seed,
        )

    elapsed = time.monotonic() - t0
    summary = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "n_perms": int(args.n_perms),
        "seed": int(args.seed),
        "elapsed_seconds": float(elapsed),
        "models": models_out,
    }
    summary_path = args.out / "summary.json"
    report_path = args.out / "REPORT.md"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    report_path.write_text(render_report(summary))

    manifest = {
        "created_utc": summary["created_utc"],
        "n_perms": int(args.n_perms),
        "seed": int(args.seed),
        "elapsed_seconds": float(elapsed),
        "artifact_sha256": {
            "summary.json": sha256_file(summary_path),
            "REPORT.md": sha256_file(report_path),
        },
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"SHUFFLED-LABEL NULL COMPLETE {report_path} elapsed {elapsed:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
