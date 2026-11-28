"""
oncosplice — deployed Modal service for oncosplice splicing + epistasis.

One app, four engines. The engine is a Modal class parameter, so each of
openspliceai / spliceai_pytorch / pangolin / spliceformer gets its own
container pool + independent scale-to-zero under a single deployed app.

Wraps oncosplice.OncospliceEngine (default: OpenSpliceAI on GPU) as a persistent
Modal Class. Container is deployed but scales to 0 when idle — first call cold-
starts (~90s), then subsequent calls run fast. Idle cost: $0 compute.

Deploy once:
    modal deploy deploy/service.py

Call from anywhere:
    import modal
    Splicing = modal.Cls.from_name("oncosplice", "Splicing")
    results = Splicing(engine="pangolin").score_variants.remote(["BRAF:7:140753336:A:T"])

Input schema (all methods take mutation_id strings in canonical form):
    "GENE:CHR:POS:REF:ALT"   e.g. "BRAF:7:140753336:A:T"  (hg38)

Methods:
    score_variants(mutation_ids: list[str])          → per-variant scores
    score_epistasis(pairs: list[dict])               → per-pair epistasis
    scan_constructs(constructs: list[list[str]])     → fast N-variant scan

Known limitation:
    Oncosplice tracks *annotated* splice sites — cryptic-site activation at
    unannotated positions may be missed. For cryptic detection, also run the
    SpliceAI CLI with ±50 scan (separate tool).
"""
import time
from pathlib import Path

import modal

# NOTE: no `from __future__ import annotations` — Modal reads the real type off
# `engine: str = modal.parameter(...)`, which deferred annotations would break.
ENGINES = ("openspliceai", "spliceai_pytorch", "pangolin", "spliceformer")

# --- image + volumes (inlined so `modal deploy service.py` works standalone) ---
FLASH_ATTN_WHEEL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/"
    "v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiTRUE-"
    "cp311-cp311-linux_x86_64.whl"
)

image = (
    modal.Image.from_registry("nvidia/cuda:12.1.0-runtime-ubuntu22.04", add_python="3.11")
    .apt_install("git", "build-essential", "clang", "wget", "pkg-config",
                 "zlib1g-dev", "libbz2-dev", "liblzma-dev", "libncurses-dev")
    .pip_install("cython", "numpy")  # build-time deps for mappy (transitive via seqmat)
    .pip_install("torch==2.6.0", extra_index_url="https://download.pytorch.org/whl/cu126")
    .pip_install(FLASH_ATTN_WHEEL)
    # oncosplice[protein] pulls in geney (SpliceSimulator dep). Needed so
    # analyze_single(protein=True, default) doesn't error at protein scoring.
    # All engine extras in one image (openspliceai pkg + einops for spliceformer;
    # spliceai_pytorch & pangolin weights are vendored in oncosplice, torch-only).
    .pip_install("oncosplice[protein]", "openspliceai", "einops", "pandas", "huggingface_hub")
    # Overlay the LOCAL (edited) oncosplice source on top of the PyPI install so
    # in-repo library changes (e.g. the n_ensemble knob) actually reach the
    # container. PyPI provides the deps; --no-deps --force-reinstall swaps in local.
    .add_local_dir(
        str(Path(__file__).resolve().parent.parent), "/pkg/oncosplice_src", copy=True,
        ignore=["**/.git/**", "**/*.pt", "**/__pycache__/**", "**/build/**",
                "**/*.egg-info/**", "**/.pytest_cache/**"],
    )
    .run_commands("pip install --no-deps --force-reinstall /pkg/oncosplice_src")
    .env({
        "SEQMAT_DATA_DIR": "/seqmat",
        "TRITON_CACHE_DIR": "/tmp/.triton",
        "HF_HOME": "/hf_cache",
    })
)

seqmat_vol = modal.Volume.from_name("oncosplice-seqmat", create_if_missing=True)
hf_vol = modal.Volume.from_name("oncosplice-hf-cache", create_if_missing=True)

app = modal.App("oncosplice")


@app.cls(
    image=image,
    gpu="L4",  # Ada cc 8.9 → flash-attn works (needed by Spliceformer)
    volumes={"/seqmat": seqmat_vol, "/hf_cache": hf_vol},
    scaledown_window=300,   # stay warm 5 min after last call
    timeout=3600,
)
class Splicing:
    # Engine chosen per-call as a Modal parameter — each distinct value gets its
    # own container pool + independent scale-to-zero (same isolation as separate
    # apps, one deploy):  Cls.from_name("oncosplice","Splicing")(engine="pangolin")
    #   openspliceai (default) | spliceai_pytorch | pangolin | spliceformer
    engine: str = modal.parameter(default="openspliceai")
    # Ensemble size for SpliceAI/OpenSpliceAI: 0 = full 5-model ensemble (default,
    # most accurate); k = first k models (faster/cheaper screening, noisier).
    # Ignored by single-model engines (pangolin/spliceformer). Each (engine,
    # n_ensemble) combo is its own container pool.
    n_ensemble: int = modal.parameter(default=0)

    @modal.enter()
    def load(self):
        from pathlib import Path
        import torch
        from oncosplice import OncospliceEngine

        # 1. Bootstrap seqmat data + config on every cold start.
        # Data files (genes.db, hg38.fa) live in the /seqmat volume — persistent.
        # seqmat's config lives in user_config_dir (not the volume) — so we
        # persist it inside /seqmat/config/ and symlink each cold start.
        fa = Path("/seqmat/hg38/hg38.fa")
        db = Path("/seqmat/hg38/genes.db")
        vol_config_dir = Path("/seqmat/config")
        user_config_dir = Path("/root/.config/seqmat")
        vol_config_dir.mkdir(parents=True, exist_ok=True)
        user_config_dir.parent.mkdir(parents=True, exist_ok=True)

        # Symlink user config to volume so seqmat's saved config persists.
        if user_config_dir.exists() and not user_config_dir.is_symlink():
            import shutil
            shutil.rmtree(user_config_dir)
        if not user_config_dir.exists():
            user_config_dir.symlink_to(vol_config_dir)

        if not (fa.exists() and db.exists()):
            print("[bootstrap] setup_genomics_data → /seqmat/hg38 (first cold start)...", flush=True)
            from seqmat.data_setup import setup_genomics_data
            setup_genomics_data("/seqmat", organism="hg38", from_prebuilt=True, pickup=True)
            seqmat_vol.commit()
            print(f"[bootstrap] downloaded: fa={fa.stat().st_size/1e9:.1f}GB db={db.stat().st_size/1e6:.0f}MB", flush=True)
        else:
            # Data files present. Make sure config also lists hg38.
            import seqmat
            if "hg38" not in seqmat.config.get_available_organisms():
                print("[bootstrap] data present but hg38 not in config — reconfiguring...", flush=True)
                from seqmat.data_setup import setup_genomics_data
                setup_genomics_data("/seqmat", organism="hg38", from_prebuilt=True, pickup=True)
                seqmat_vol.commit()
            print(f"[bootstrap] seqmat cached: fa={fa.stat().st_size/1e9:.1f}GB", flush=True)

        # 2. Load oncosplice engine (self.engine is the parameter string;
        #    self._eng is the loaded OncospliceEngine object).
        assert self.engine in ENGINES, f"unknown engine {self.engine!r}, expected one of {ENGINES}"
        n_ens = self.n_ensemble or None      # 0 → None → full ensemble
        print(f"[load] engine={self.engine} n_ensemble={n_ens or 'full'} "
              f"cuda={torch.cuda.is_available()}", flush=True)
        t0 = time.time()
        self._eng = OncospliceEngine(
            splicing_engine=self.engine,
            organism="hg38",
            device="cuda" if torch.cuda.is_available() else "cpu",
            n_ensemble=n_ens,
        )
        try:
            self._eng.analyze_single("BRAF:7:140753336:A:T")
        except Exception as e:
            print(f"[warm] non-fatal: {e}", flush=True)
        print(f"[load] ready in {time.time()-t0:.1f}s", flush=True)

    @modal.method()
    def score_variants(self, mutation_ids: list[str]) -> list[dict]:
        """Score each variant independently.
        Returns one dict per input with oncosplice_score, max_delta_prob,
        max_delta_position, max_delta_site_type, n_annotated_sites, status.
        """
        out, t0 = [], time.time()
        for i, mid in enumerate(mutation_ids):
            try:
                # protein=False: skip the geney protein/mRNA pipeline — this path
                # only needs splicing residuals, and the protein step is expensive.
                r = self._eng.analyze_single(mid, protein=False)
                out.append(_summarize_single(mid, r, self.engine))
            except Exception as e:
                out.append({
                    "mutation_id": mid, "engine": self.engine,
                    "status": f"err:{type(e).__name__}:{str(e)[:120]}",
                })
            if (i + 1) % 50 == 0:
                print(f"[batch] {i+1}/{len(mutation_ids)}  {(i+1)/(time.time()-t0)*3600:.0f}/hr", flush=True)
        print(f"[batch] done: {len(mutation_ids)} in {time.time()-t0:.0f}s", flush=True)
        return out

    @modal.method()
    def score_epistasis(self, pairs: list[dict]) -> list[dict]:
        """Bulk-classify epistasis pairs via oncosplice.classify_dataframe.
        pairs: [{"mut1_id": str, "mut2_id": str}, ...]
        Returns per-pair: pair_classification, max_abs_residual,
                          max_abs_event_delta, n_del_syn, n_cryptic_syn, ...
        """
        import pandas as pd
        if not pairs:
            return []
        df = pd.DataFrame(pairs)
        if "mut1_id" not in df or "mut2_id" not in df:
            raise ValueError("each pair must have 'mut1_id' and 'mut2_id' keys")
        result = self._eng.classify_dataframe(
            df, mut1_col="mut1_id", mut2_col="mut2_id", progress=False,
        )
        return _df_to_records(result)

    @modal.method()
    def scan_constructs(self, constructs: list[list[str]], batch_size: int = 32) -> list[dict]:
        """Fast residual-only scan across many N-variant constructs.

        constructs: [[mut_id, mut_id, ...], ...]  (each construct = N mutations
                    scored together; e.g. a compound-heterozygote genotype).

        Oncosplice's scan() requires all constructs in a single call to share a
        gene. This method partitions by first-variant gene and runs one scan
        per gene, concatenating the results — so you can pass any list here.
        """
        if not constructs:
            return []
        # Group by gene (first token of the first mutation in each construct).
        by_gene: dict[str, list[list[str]]] = {}
        for c in constructs:
            if not c:
                continue
            gene = c[0].split(":", 1)[0]
            by_gene.setdefault(gene, []).append(c)

        import pandas as pd
        frames = []
        for gene, group in by_gene.items():
            try:
                res = self._eng.scan(group, progress=False, batch_size=batch_size)
                res["_gene"] = gene
                frames.append(res)
            except Exception as e:
                # Preserve error per construct so users see what failed.
                for c in group:
                    frames.append(pd.DataFrame([{
                        "_gene": gene,
                        "constructs": "|".join(c),
                        "error": f"err:{type(e).__name__}:{str(e)[:120]}",
                    }]))
        if not frames:
            return []
        return _df_to_records(pd.concat(frames, ignore_index=True))


def _summarize_single(mid: str, result, engine_name: str) -> dict:
    """Extract useful fields from oncosplice SingleVariantResult."""
    site_table = getattr(result, "site_table", None)
    onc = getattr(result, "oncosplice_score", None)

    max_delta, max_pos, max_site, n_sites = 0.0, None, None, 0
    if site_table is not None and len(site_table) > 0:
        try:
            import pandas as pd
            piv = site_table.pivot_table(
                index=["position", "site_type"], columns="context",
                values="prob", aggfunc="mean",
            ).reset_index()
            if "ref" in piv.columns and "event" in piv.columns:
                piv["delta"] = (piv["event"] - piv["ref"]).abs()
                if len(piv):
                    top = piv.loc[piv["delta"].idxmax()]
                    max_delta = float(top["delta"])
                    max_pos = int(top["position"])
                    max_site = str(top["site_type"])
            if "annotated" in site_table.columns:
                n_sites = int(site_table.loc[site_table["annotated"] == True, "position"].nunique())
        except Exception:
            pass

    return {
        "mutation_id": mid,
        "engine": engine_name,
        "oncosplice_score": float(onc) if onc is not None else None,
        "max_delta_prob": round(max_delta, 4),
        "max_delta_position": max_pos,
        "max_delta_site_type": max_site,
        "n_annotated_sites": n_sites,
        "status": "ok",
    }


def _df_to_records(df) -> list[dict]:
    import numpy as np
    records = df.to_dict(orient="records")
    for r in records:
        for k, v in list(r.items()):
            if isinstance(v, np.integer):
                r[k] = int(v)
            elif isinstance(v, np.floating):
                r[k] = float(v) if np.isfinite(v) else None
            elif isinstance(v, np.bool_):
                r[k] = bool(v)
    return records


@app.local_entrypoint()
def smoke():
    """Sanity check against the deployed service."""
    ids = [
        "BRAF:7:140753336:A:T",     # missense
        "COL11A2:6:33173698:C:G",   # splice_donor_region (RA candidate)
        "UBASH3A:21:42438956:A:G",  # splice_donor_region (RA candidate)
    ]
    engine = modal.Cls.from_name("oncosplice", "Splicing")(engine="openspliceai")
    print("=== score_variants ===")
    for r in engine.score_variants.remote(ids):
        print(f"  {r}")
    print("\n=== score_epistasis (COL11A2 × UBASH3A) ===")
    for r in engine.score_epistasis.remote([
        {"mut1_id": "COL11A2:6:33173698:C:G", "mut2_id": "UBASH3A:21:42438956:A:G"},
    ]):
        print(f"  {r}")
