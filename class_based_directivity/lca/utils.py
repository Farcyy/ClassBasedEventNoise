# ===========================================================
# utils.py  (Mplus LCA I/O utilities)
# -----------------------------------------------------------
# Purpose
#   One place for all Mplus LCA file discovery and parsing:
#     - Locate model directory, .out, and .dat
#     - Parse USEVARIABLES and "Order and format of variables"
#     - Load SAVEDATA .dat (subset: ID, CLASS, indicators, CPROB*)
#     - Provide a ready (df, colnames, indicators, cprobs) tuple
#     - Walk .out files and extract fit indices (AIC/BIC/saBIC/Entropy)
#       and VLMR/LMR p-values for model comparison
#
# Public API (import these in other modules):
#   - locate_model_documents(base_folder, model_number, class_number) -> (Path, Path, Path)
#   - parse_savedata_info(out_file_path) -> list[str]
#   - parse_dat_file(dat_file_path, var_names) -> pd.DataFrame
#   - get_lca_dataframe(base_folder, model_number, class_number)
#       -> (df, colnames, indicators, cprobs)
#   - find_out_files(base_dir) -> list[Path]
#   - infer_k_from_filename(path) -> int | None
#   - parse_fit_indices(txt) -> dict
#   - parse_lrt_pvalues(txt) -> dict
#   - parse_out_file(path) -> dict | None
# ===========================================================

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Optional

import re
import numpy as np
import pandas as pd

# -----------------------------------------------------------
# Constants
# -----------------------------------------------------------
FLT = r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"


# -----------------------------------------------------------
# File discovery
# -----------------------------------------------------------
def _candidate_model_dirs(base_folder: str, model_number: int) -> list[Path]:
    """
    Return dirs matching either:
      - 'LCA_*_model{m}_lca'
      - '*model{m}_lca' (fallback; stricter regex applied)
    """
    base = Path(base_folder)
    # 1) Exact prefix convention
    cand = list(base.glob(f"LCA_*_model{model_number}_lca"))
    # 2) Fallback wildcard (filter with regex)
    if not cand:
        wild = list(base.glob(f"*model{model_number}_lca"))
        rx = re.compile(rf"^LCA_[^/]+_model{model_number}_lca$")
        cand = [p for p in wild if p.is_dir() and rx.match(p.name)]
    return [p for p in cand if p.is_dir()]


def locate_model_documents(base_folder: str, model_number: int, class_number: int) -> tuple[Path, Path, Path]:
    """
    Locate the model directory, .out, and .dat for a given run.

    Rules:
      - Directory: 'LCA_*_model{m}_lca' (unique).
      - .out:  zero-padded class ok (e.g., '05_...'), pattern:
               '^0*{c}_LCA_.*_model{m}_lca\\.out$'
      - .dat:  '^LCA_.*_model{m}_lca_{c}\\.dat SAVE = CPROBABILITIES BCHWEIGHTS$'
      - Raise if any artifact not uniquely found.
    """
    dirs = _candidate_model_dirs(base_folder, model_number)
    if len(dirs) != 1:
        raise FileNotFoundError(f"Expected one model folder for model{model_number}_lca in {base_folder}, got {len(dirs)}")
    model_dir = dirs[0]

    # 1) .out
    out_rx = re.compile(rf"^0*{class_number}_LCA_.*_model{model_number}_lca\.out$")
    out_matches = [p for p in model_dir.iterdir() if p.is_file() and out_rx.match(p.name)]
    if len(out_matches) != 1:
        raise FileNotFoundError(f"No unique .out for class {class_number} in {model_dir}")
    out_path = out_matches[0]

    # 2) .dat (with literal 'SAVE = CPROBABILITIES BCHWEIGHTS' in name)
    dat_rx = re.compile(rf"^LCA_.*_model{model_number}_lca_{class_number}\.dat SAVE = CPROBABILITIES BCHWEIGHTS$")
    dat_matches = [p for p in model_dir.iterdir() if p.is_file() and dat_rx.match(p.name)]
    if len(dat_matches) != 1:
        raise FileNotFoundError(f"No unique .dat for class {class_number} in {model_dir}")
    dat_path = dat_matches[0]

    return model_dir, out_path, dat_path


# -----------------------------------------------------------
# .out parsing helpers
# -----------------------------------------------------------
def _read_out_text(out_file_path: str | Path) -> str:
    with open(out_file_path, "r", errors="ignore") as f:
        return f.read()


def _parse_usevariables_block(txt: str) -> list[str]:
    """
    Extract the USEVARIABLES list from Mplus .out (case-insensitive).
    """
    m = re.search(r"USEVARIABLES\s*=\s*(.*?);", txt, re.IGNORECASE | re.DOTALL)
    if not m:
        return []
    return re.findall(r"\b\w+\b", m.group(1))


def parse_savedata_info(out_file_path: str | Path) -> list[str]:
    """
    Parse variable names from the 'Order and format of variables' block.

    Behavior:
      - Case-insensitive search for header.
      - Take first token of each non-blank line until blank separator.
      - Raise ValueError if nothing found.
    """
    lines = _read_out_text(out_file_path).splitlines()
    # 1) Find header
    header_idx = next((i for i, ln in enumerate(lines) if "order and format of variables" in ln.lower()), None)
    if header_idx is None:
        raise ValueError(f"Could not find 'Order and format of variables' in {out_file_path}")

    # 2) Skip subsequent blank lines
    j = header_idx + 1
    while j < len(lines) and not lines[j].strip():
        j += 1

    # 3) Collect variable names
    names: list[str] = []
    while j < len(lines) and lines[j].strip():
        names.append(lines[j].strip().split()[0])
        j += 1
    if not names:
        raise ValueError(f"No variable names parsed after header in {out_file_path}")
    return names


# -----------------------------------------------------------
# SAVEDATA .dat reading
# -----------------------------------------------------------
def parse_dat_file(dat_file_path: str | Path, var_names: Sequence[str]) -> pd.DataFrame:
    """
    Read Mplus SAVEDATA .dat (whitespace-delimited) with provided names.

    Rules:
      - Load as raw; leave dtype coercion to callers.
    """
    return pd.read_csv(
        dat_file_path,
        delim_whitespace=True,
        header=None,
        names=list(var_names),
        na_values="*",
    )


# -----------------------------------------------------------
# High-level: get dataframe + metadata (for plots/tests)
# -----------------------------------------------------------
def get_lca_dataframe(base_folder: str, model_number: int, class_number: int):
    """
    Read .out/.dat and return:
      - df         : DataFrame with selected columns
      - colnames   : list of all retained column names (order of SAVEDATA)
      - indicators : list of indicator variable names (non-CPROB, non-ID/CLASS)
      - cprobs     : list of CPROB* column names

    Steps:
      1) Locate documents (.out, .dat).
      2) Parse USEVARIABLES and the 'Order and format' block.
      3) Build subset: USEVARIABLES UPPER + {'CLASS','ID'} + CPROB*.
      4) Read .dat with names=full_vars, usecols=subset.
      5) Cast CLASS to Int64 if present.
    """
    # 1) Locate
    _, out_path, dat_path = locate_model_documents(base_folder, model_number, class_number)

    # 2) Parse
    txt = _read_out_text(out_path)
    use_vars_up = {v.upper() for v in _parse_usevariables_block(txt)}
    full_vars = parse_savedata_info(out_path)

    # 3) Column selection
    colnames = [
        v for v in full_vars
        if (v.upper() in use_vars_up) or (v in ("CLASS", "ID")) or re.match(r"CPROB\d+", v)
    ]
    indicators = [c for c in colnames if c not in ("CLASS", "ID") and not re.match(r"CPROB\d+", c)]
    cprobs = [c for c in colnames if re.match(r"CPROB\d+", c)]

    # 4) Load .dat
    df = pd.read_csv(
        dat_path,
        delim_whitespace=True,
        header=None,
        names=full_vars,
        usecols=colnames,
        na_values="*",
    )
    if "CLASS" in df.columns:
        df["CLASS"] = pd.to_numeric(df["CLASS"], errors="coerce").astype("Int64")
    if "ID" in df.columns:
        df["ID"] = pd.to_numeric(df["ID"], errors="coerce").astype("Int64")

    return df, colnames, indicators, cprobs


# -----------------------------------------------------------
# Model-fit scanning (for compare_model_fit.py)
# -----------------------------------------------------------
def find_out_files(base_dir: str | Path) -> list[Path]:
    """
    Recursively list *.out under base_dir.
    """
    return sorted(Path(base_dir).rglob("*.out"))


def infer_k_from_filename(path: Path) -> Optional[int]:
    """
    Infer K from filename prefix like '05_LCA_...'.
    """
    m = re.match(r"^0*([1-9]\d*)_", path.name)
    return int(m.group(1)) if m else None


def parse_fit_indices(txt: str) -> dict:
    """
    Extract AIC, BIC, saBIC, Entropy, LogLik H0/H1 (if present).
    """
    res: dict[str, float] = {}
    m = re.search(r"Akaike\s*\(AIC\)\s*" + FLT, txt, re.IGNORECASE)
    if m: res["AIC"] = float(m.group(1))
    m = re.search(r"Bayesian\s*\(BIC\)\s*" + FLT, txt, re.IGNORECASE)
    if m: res["BIC"] = float(m.group(1))
    m = re.search(r"Sample-Size\s*Adjusted\s*BIC\s*" + FLT, txt, re.IGNORECASE)
    if m: res["saBIC"] = float(m.group(1))
    m = re.search(r"\bEntropy\s+" + FLT, txt, re.IGNORECASE)
    if m: res["Entropy"] = float(m.group(1))
    m = re.search(r"Loglikelihood\s*H0\s*Value\s*" + FLT, txt, re.IGNORECASE)
    if m: res["LogLik_H0"] = float(m.group(1))
    m = re.search(r"Loglikelihood\s*H1\s*Value\s*" + FLT, txt, re.IGNORECASE)
    if m: res["LogLik_H1"] = float(m.group(1))
    return res


def parse_lrt_pvalues(txt: str) -> dict:
    """
    Extract VLMR and Adjusted LMR p-values and compared K.
    """
    out: dict[str, float | int] = {}
    vlmr = re.search(
        r"VUONG-LO-MENDELL-RUBIN\s+LIKELIHOOD\s+RATIO\s+TEST\s+FOR\s+(\d+)\s*\(H0\)\s*VERSUS\s*(\d+)\s*CLASSES.*?P-Value\s+"
        + FLT,
        txt,
        re.IGNORECASE | re.DOTALL,
    )
    if vlmr:
        out["LRT_H0_classes"] = int(vlmr.group(1))
        out["LRT_alt_classes"] = int(vlmr.group(2))
        out["VLMR_p"] = float(vlmr.group(3))

    lmr = re.search(r"LO-MENDELL-RUBIN\s+ADJUSTED\s+LRT\s+TEST.*?P-Value\s+" + FLT, txt, re.IGNORECASE | re.DOTALL)
    if lmr:
        out["LMR_adj_p"] = float(lmr.group(1))
    return out


def _parse_classes_from_text(txt: str, fallback: Optional[int]) -> Optional[int]:
    """
    Try multiple ways to find K in text; otherwise use fallback.
    """
    pats = [
        r"CLASSES\s*=\s*class\s*\(\s*(\d+)\s*\)",
        r"Number of classes\s*=\s*(\d+)",
        r"Latent Class Analysis.*?\b(\d+)\s*class(?:es)?",
    ]
    for p in pats:
        m = re.search(p, txt, re.IGNORECASE | re.DOTALL)
        if m:
            return int(m.group(1))
    return fallback


def parse_out_file(path: Path) -> Optional[dict]:
    """
    Parse one .out into a flat metrics dict.
    Returns None if K cannot be determined.
    """
    txt = _read_out_text(path)
    k_from_name = infer_k_from_filename(path)
    k = _parse_classes_from_text(txt, fallback=k_from_name)
    if k is None:
        return None

    fit = parse_fit_indices(txt)
    lrt = parse_lrt_pvalues(txt)

    # Skip rows that carry no usable metrics (prevents empty duplicates downstream)
    if not fit and not lrt:
        return None

    # Assign p-values to the row for the larger K (usual convention)
    k_for_row = int(lrt.get("LRT_alt_classes", k))
    rec = {
        "file": str(path),
        "model": path.parent.name,
        "classes": k_for_row,
        "VLMR_p": lrt.get("VLMR_p", np.nan),
        "LMR_adj_p": lrt.get("LMR_adj_p", np.nan),
    }
    rec.update(fit)
    return rec


__all__ = [
    "locate_model_documents",
    "parse_savedata_info",
    "parse_dat_file",
    "get_lca_dataframe",
    "find_out_files",
    "infer_k_from_filename",
    "parse_fit_indices",
    "parse_lrt_pvalues",
    "parse_out_file",
]