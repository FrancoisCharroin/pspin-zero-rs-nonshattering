#!/usr/bin/env python3
"""
Automated Scientific Verification Suite for:
  Unconditional Zero-RS Non-Shattering for All Pure Spherical p-Spin Models
  (p >= 4) and Quantitative Contiguity Past beta_d.

Performs strictly read-only verification of:
  1. JSON integrity, finiteness (zero NaN/Inf), and outward-rounding invariants
     on data/zero_rs_cert_results.json (verifying every certified lower bound <=
     exact/interval lower bound, every certified upper bound < 0, mpmath.iv
     bridge certificates, 4x4 dual-Hessian Sylvester PD checks, and global (d,h)
     resolvent bounds including |h| = 2).
  2. Exhaustive positional column-by-column numerical cross-check of EVERY
     \\begin{tabular} environment in paper/pspin_zero_rs_nonshattering.tex
     against data/zero_rs_cert_results.json to exact printed precision.
  3. Exhaustive cross-check of headline theorem, abstract, and prose constants,
     plus exact JSON byte-size and SHA-256 digest verification.
  4. Relative figure path checks, disk existence, and raw + zlib-decompressed
     PDF stream scans confirming zero /Type3 bitmap fonts across all 3 figure
     PDFs and any compiled manuscript PDF (plus PDF metadata & page count).
  5. Complete BibTeX (and .bbl when present) citation bijection, brace balance,
     duplicate-key checks, \\ref/\\eqref label bijection, and pure 7-bit ASCII
     checks on paper/refs.bib, paper/pspin_zero_rs_nonshattering.tex, and .bbl.
  6. Scientific honesty checks (q_CSW single-band barrier, Subag conditional
     second-moment caveat, shattering-notion distinction, zero prose `!`, and
     zero local filesystem path leaks).
  7. Optional LaTeX .log and BibTeX .blg audit whenever build logs are present.

Portable across workspace root and standalone export directories: resolves all
paths relative to Path(__file__).resolve().parent.parent, writes zero files,
and runs cleanly under `python -B -W error scripts/verify_tables.py`.
"""

import sys
sys.dont_write_bytecode = True

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, ROUND_HALF_UP
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import zlib

import mpmath as mp


ROOT = Path(__file__).resolve().parent.parent
DATA_JSON = ROOT / "data" / "zero_rs_cert_results.json"
PAPER_DIR = ROOT / "paper"
TEX_PATH = PAPER_DIR / "pspin_zero_rs_nonshattering.tex"
BBL_PATH = PAPER_DIR / "pspin_zero_rs_nonshattering.bbl"
BIB_PATH = PAPER_DIR / "refs.bib"
LOG_PATH = PAPER_DIR / "pspin_zero_rs_nonshattering.log"
BLG_PATH = PAPER_DIR / "pspin_zero_rs_nonshattering.blg"
FIG_DIR = PAPER_DIR / "figures"

EXPECTED_FIGURES: Tuple[str, ...] = (
    "fig1_universal_floors_all_p.pdf",
    "fig2_p4_regime2_and_large_p.pdf",
    "fig3_contiguity_past_betad.pdf",
)

LOCAL_PATH_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
    ("win_users_backslash", re.compile(r"C:\\+Users\\", re.IGNORECASE)),
    ("win_users_slash", re.compile(r"C:/Users/", re.IGNORECASE)),
    ("mac_users", re.compile(r"(?<![A-Za-z0-9_])/Users/", re.IGNORECASE)),
    ("appdata_path", re.compile(r"[\\/]AppData[\\/]", re.IGNORECASE)),
)


# =============================================================================
# 1. Report Container & Exact Printed-Rounding Numeric Utilities
# =============================================================================


@dataclass
class VerificationReport:
    errors: List[str] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)

    def fail(self, category: str, msg: str) -> None:
        self.errors.append(f"[{category}] {msg}")


def _quantize_match(ref: Decimal, target: Decimal, decimals: int, *, allow_outward: bool = True) -> bool:
    quantum = Decimal("1") if decimals <= 0 else Decimal("1e-" + str(decimals))
    cands = {
        ref.quantize(quantum, rounding=ROUND_HALF_UP),
        ref.quantize(quantum, rounding=ROUND_HALF_EVEN),
    }
    if allow_outward:
        cands.add(ref.quantize(quantum, rounding=ROUND_FLOOR))
        cands.add(ref.quantize(quantum, rounding=ROUND_CEILING))
    return target in cands


def parse_printed_number(raw: str) -> Optional[Tuple[Decimal, int, int, str]]:
    """
    Parse a printed numerical literal from LaTeX or plain text.
    Returns (mantissa_decimal, mantissa_decimals, exp10, normalized_str) or None.
    """
    s = raw.strip()
    s = s.replace("$", "").replace("\\,", "").replace("\\!", "").replace("~", "")
    s = re.sub(r"\\(?:textbf|mathbf|mathrm|mathit|num|text)\{([^{}]*)\}", r"\1", s)
    s = s.replace("{,}", "")
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = s.replace("\\%", "").replace("%", "").strip()
    s = s.replace("\u2212", "-")

    sci_tex = re.fullmatch(
        r"([+-]?\d+(?:\.\d+)?)\s*(?:\\times|\\cdot)\s*10\^\{?\s*([+-]?\d+)\s*\}?",
        s,
    )
    if sci_tex:
        mant_str, exp_str = sci_tex.group(1), sci_tex.group(2)
        try:
            mant = Decimal(mant_str)
            exp10 = int(exp_str)
        except (InvalidOperation, ValueError):
            return None
        decs = len(mant_str.split(".")[1]) if "." in mant_str else 0
        return mant, decs, exp10, f"{mant_str}e{exp10}"

    sci_e = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)[eE]([+-]?\d+)", s)
    if sci_e:
        mant_str, exp_str = sci_e.group(1), sci_e.group(2)
        try:
            mant = Decimal(mant_str)
            exp10 = int(exp_str)
        except (InvalidOperation, ValueError):
            return None
        decs = len(mant_str.split(".")[1]) if "." in mant_str else 0
        return mant, decs, exp10, f"{mant_str}e{exp10}"

    plain = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)", s)
    if plain:
        mant_str = plain.group(1)
        try:
            mant = Decimal(mant_str)
        except InvalidOperation:
            return None
        decs = len(mant_str.split(".")[1]) if "." in mant_str else 0
        return mant, decs, 0, mant_str

    return None


def matches_exact_rounding(printed: str, reference: float, *, check_abs: bool = False) -> bool:
    parsed = parse_printed_number(printed)
    if parsed is None:
        return False
    mant, decs, exp10, _ = parsed
    ref_val = abs(reference) if check_abs else reference
    ref_dec = Decimal(str(ref_val))
    if check_abs:
        mant = abs(mant)
    if exp10 != 0:
        scaled_ref = ref_dec.scaleb(-exp10)
        return _quantize_match(scaled_ref, mant, decs, allow_outward=True)
    return _quantize_match(ref_dec, mant, decs, allow_outward=True)


def format_exact_strings(reference: float, decimals: int) -> List[str]:
    ref_dec = Decimal(str(reference))
    quantum = Decimal("1") if decimals <= 0 else Decimal("1e-" + str(decimals))
    out: List[str] = []
    for mode in (ROUND_HALF_UP, ROUND_HALF_EVEN, ROUND_FLOOR, ROUND_CEILING):
        s = str(ref_dec.quantize(quantum, rounding=mode))
        if s not in out:
            out.append(s)
    return out


# =============================================================================
# 2. TeX Comment & Math Stripping Utilities (Line-Preserving)
# =============================================================================


def _blank_preserving_newlines(match: re.Match) -> str:
    return re.sub(r"[^\n]", " ", match.group(0))


def strip_tex_comments(text: str) -> str:
    out_lines: List[str] = []
    for line in text.splitlines(keepends=True):
        i = 0
        n = len(line)
        cut = n
        while i < n:
            ch = line[i]
            if ch == "\\":
                i += 2
                continue
            if ch == "%":
                cut = i
                break
            i += 1
        if cut < n:
            ending = "\r\n" if line.endswith("\r\n") else ("\n" if line.endswith("\n") else "")
            out_lines.append(line[:cut] + ending)
        else:
            out_lines.append(line)
    return "".join(out_lines)


MATH_ENV_NAMES = (
    "equation",
    "equation*",
    "align",
    "align*",
    "alignat",
    "alignat*",
    "gather",
    "gather*",
    "multline",
    "multline*",
    "flalign",
    "flalign*",
    "eqnarray",
    "eqnarray*",
    "displaymath",
    "math",
)


def strip_tex_math(text: str) -> str:
    s = text
    for env in MATH_ENV_NAMES:
        esc = re.escape(env)
        s = re.sub(
            rf"\\begin\{{{esc}\}}.*?\\end\{{{esc}\}}",
            _blank_preserving_newlines,
            s,
            flags=re.DOTALL,
        )
    s = re.sub(r"\\\[.*?\\\]", _blank_preserving_newlines, s, flags=re.DOTALL)
    s = re.sub(r"\\\(.*?\\\)", _blank_preserving_newlines, s, flags=re.DOTALL)
    s = re.sub(r"(?<!\\)\$\$.*?(?<!\\)\$\$", _blank_preserving_newlines, s, flags=re.DOTALL)

    chars = list(s)
    in_math = False
    i = 0
    n = len(chars)
    while i < n:
        if chars[i] == "\\":
            if in_math:
                if chars[i] != "\n":
                    chars[i] = " "
                if i + 1 < n and chars[i + 1] != "\n":
                    chars[i + 1] = " "
            i += 2
            continue
        if chars[i] == "$":
            in_math = not in_math
            chars[i] = " "
            i += 1
            continue
        if in_math and chars[i] != "\n":
            chars[i] = " "
        i += 1
    return "".join(chars)


def strip_nonprose_tex_exclamation_syntax(prose_tex: str) -> str:
    s = prose_tex
    s = re.sub(r"\\resizebox\{[^{}]*\}\{!\}", _blank_preserving_newlines, s)
    s = re.sub(
        r"(\\begin\{(?:figure|table)\*?\}\[)([htbpH!]+)(\])",
        lambda m: m.group(1) + m.group(2).replace("!", " ") + m.group(3),
        s,
    )
    s = re.sub(
        r"\\(?:definecolor|colorlet|rowcolor|cellcolor|color)\b(?:\[[^\]]*\])?(?:\{[^{}]*\}){1,3}",
        _blank_preserving_newlines,
        s,
    )
    s = re.sub(
        r"\\(?:usepackage\[[^\]]*\]\{hyperref\}|hypersetup\{[^{}]*\})",
        _blank_preserving_newlines,
        s,
        flags=re.DOTALL,
    )
    return s


def line_number_at(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


# =============================================================================
# 3. JSON Loader, Outward-Rounding Invariants & Structured Lookup Builder
# =============================================================================


def check_json_finiteness(obj: Any, path: str, report: VerificationReport) -> int:
    count = 0
    if isinstance(obj, dict):
        for k, v in obj.items():
            count += check_json_finiteness(v, f"{path}.{k}" if path else str(k), report)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            count += check_json_finiteness(item, f"{path}[{idx}]", report)
    elif isinstance(obj, float):
        count += 1
        if not math.isfinite(obj):
            report.fail("JSON", f"Non-finite float {obj!r} at {path}")
    return count


@dataclass
class CertLookup:
    raw: Dict[str, Any]
    json_size_bytes: int
    json_sha256: str
    hp: Dict[str, Any]
    t1_floors_by_p: Dict[str, Dict[str, Any]]
    t1_exact_p4_p5: Dict[str, Dict[str, Any]]
    t1_closure_by_p: Dict[int, Dict[str, Any]]
    t1_lemmas: Dict[str, Any]
    t1_hdual: Dict[str, Any]
    t2_resolvent_by_p: Dict[int, Dict[str, Any]]
    t2_p4_p5: Dict[str, Any]
    t2_regime2: Dict[str, Any]
    t2_barrier: Dict[str, Any]
    t2_contact_by_p: Dict[str, Dict[str, Any]]
    t2_global_dh: List[Dict[str, Any]]
    t3_thresh_by_p: Dict[int, Dict[str, Any]]
    t3_exponents_by_p: Dict[int, Dict[str, Any]]
    t3_parity_by_p: Dict[int, Dict[str, Any]]
    t3_analytic_p10: Dict[str, Any]
    p0_bridge: Dict[str, Any]


def verify_outward_rounding_invariants(cert: CertLookup, report: VerificationReport) -> None:
    """
    Independently verify every outward-rounding invariant in the certification JSON:
      - All certified lower bounds <= exact/interval lower bound.
      - All certified upper bounds on negative quantities are strictly < 0.
      - All mpmath.iv bridges (1, 2, 3), 4x4 H_dual Sylvester checks, and global (d,h)
        resolvent bounds (incl. |h| = 2) strictly pass.
    """
    checks = 0

    # 1. Analytic Theorem 3(1) p >= 10 bound in 50-digit mpmath
    with mp.workdps(50):
        b10_sq_exact = 4 * (mp.cosh(mp.mpf("0.4")) ** 2) / mp.mpf("1.6")
        b10_exact = mp.sqrt(b10_sq_exact)
        a10 = cert.t3_analytic_p10
        lb6 = mp.mpf(str(a10["energy_only_beta_lower_bound_all_p_ge_10_6dec"]))
        lb8 = mp.mpf(str(a10["energy_only_beta_lower_bound_all_p_ge_10_8dec"]))
        sq8 = mp.mpf(str(a10["energy_only_beta_sq_lower_bound_all_p_ge_10"]))
        checks += 3
        if not (lb6 <= b10_exact and lb8 <= b10_exact and sq8 <= b10_sq_exact):
            report.fail("OUTWARD", f"Analytic p>=10 lower bound exceeds exact value: lb6={lb6}, lb8={lb8}, exact={b10_exact}")
        if not (lb6 > mp.sqrt(mp.e) and sq8 > mp.e):
            report.fail("OUTWARD", "Analytic p>=10 lower bound fails to exceed sqrt(e)")

        # Lemma A.2(3) upper bound
        la23_exact = (mp.mpf(30) / 53) * 27 * mp.exp(-3) / (1 - 4 * mp.exp(-3))
        p0a = cert.p0_bridge["asymptotic_p_ge_300_certificate"]
        la23_ub = mp.mpf(str(p0a["lemma_a2_3_p_theta_mid_ub_4dec"]))
        checks += 1
        if not (la23_ub >= la23_exact and la23_ub < mp.mpf("1.30")):
            report.fail("OUTWARD", f"Lemma A.2(3) UB {la23_ub} not >= exact {la23_exact}")

    # 2. Bridges 1 & 2 (mpmath.iv)
    p0 = cert.p0_bridge
    p0a = p0["asymptotic_p_ge_300_certificate"]
    checks += 5
    if not (p0.get("bridge2_full_window_zero_skipped_collars") and p0.get("bridge2_total_iv_boxes_certified", 0) > 0):
        report.fail("OUTWARD", "Bridge 2 missing full-window mpmath.iv certification metadata")
    for key in ("max_psi_p4_to_p300_iv_ub", "max_psi_p300_tight_iv_ub", "max_psi_p4_to_p100_iv_ub"):
        if float(p0[key]) >= 0.0:
            report.fail("OUTWARD", f"Bridge 2 {key} = {p0[key]} is not strictly < 0")
    for key in (
        "sup_f_inf_boundary_layer_iv_ub",
        "net_upper_bound_boundary_layer_all_p_ge_300",
        "sup_f_inf_intermediate_bulk_iv_ub",
        "net_upper_bound_intermediate_bulk_all_p_ge_300",
    ):
        if float(p0a[key]) >= 0.0:
            report.fail("OUTWARD", f"Bridge 1 {key} = {p0a[key]} is not strictly < 0")

    # 3. Theorem 1 floors & closed intervals outward rounding
    for p_key, row in cert.t1_floors_by_p.items():
        if "energy_only_exact_root" in row:
            checks += 1
            if float(row["energy_only_floor"]) > float(row["energy_only_exact_root"]):
                report.fail("OUTWARD", f"Thm 1 p={p_key} E floor {row['energy_only_floor']} > exact {row['energy_only_exact_root']}")
        if "energy_gradient_exact_root" in row:
            checks += 1
            if float(row["energy_gradient_floor"]) > float(row["energy_gradient_exact_root"]):
                report.fail("OUTWARD", f"Thm 1 p={p_key} EG floor {row['energy_gradient_floor']} > exact {row['energy_gradient_exact_root']}")
    for p_str in ("4", "5"):
        ep = cert.t1_exact_p4_p5[p_str]["closed_interval_endpoint_certs"]
        for k, v in ep.items():
            checks += 1
            if float(v) >= 0.0:
                report.fail("OUTWARD", f"Thm 1 p={p_str} closed endpoint {k} = {v} not strictly < 0")

    # 4. 4x4 fixed-tilt dual-Hessian Sylvester PD closure
    hd = cert.t1_hdual
    checks += 3
    if hd["n_failed"] != 0 or hd["n_with_y_gt_1"] <= 0 or float(hd["iv_min_eig_lb"]) <= 0.0:
        report.fail("OUTWARD", f"4x4 dual-Hessian Sylvester check failed: {hd}")

    # 5. Theorem 2 resolvent floors (incl. separate p=5 R_LP vs R_KL2), x > 2.2 tails & global (d,h)
    r5 = cert.t2_resolvent_by_p[5]
    checks += 1
    if not (float(r5["resolvent_r_kl2_floor"]) > float(r5["resolvent_r_lp_floor"])):
        report.fail("OUTWARD", f"p=5 R_KL2 floor ({r5['resolvent_r_kl2_floor']}) must strictly exceed R_LP ({r5['resolvent_r_lp_floor']})")
    for p_int, rrow in cert.t2_resolvent_by_p.items():
        checks += 1
        if float(rrow["resolvent_r_lp_floor"]) > float(rrow["resolvent_r_lp_exact_root"]):
            report.fail("OUTWARD", f"Thm 2 p={p_int} R_LP floor exceeds exact root")
        if "resolvent_r_kl2_floor" in rrow and "resolvent_r_kl2_exact_root" in rrow:
            checks += 1
            if float(rrow["resolvent_r_kl2_floor"]) > float(rrow["resolvent_r_kl2_exact_root"]):
                report.fail("OUTWARD", f"Thm 2 p={p_int} R_KL2 floor exceeds exact root")
        if "tail_x_gt_2p2_lp_max_psi" in rrow:
            checks += 1
            if float(rrow["tail_x_gt_2p2_lp_max_psi"]) >= 0.0:
                report.fail("OUTWARD", f"Thm 2 p={p_int} x>2.2 LP tail not < 0")
        if "tail_x_gt_2p2_kl2_max_psi" in rrow:
            checks += 1
            if float(rrow["tail_x_gt_2p2_kl2_max_psi"]) >= 0.0:
                report.fail("OUTWARD", f"Thm 2 p={p_int} x>2.2 KL2 tail not < 0")

    for dh_c in cert.t2_global_dh:
        checks += 1
        if not (dh_c["passed"] and dh_c["includes_abs_h_eq_2_edge"] and float(dh_c["global_dh_iv_ub"]) < float(dh_c["target_ub"])):
            report.fail("OUTWARD", f"Global (d,h) resolvent iv cert failed: {dh_c}")

    for p_o, lift in cert.t2_p4_p5["old_corner_full_u_lifts"].items():
        checks += 2
        if float(lift["full_u_lift_beta"]) > float(lift["full_u_lift_exact_root"]):
            report.fail("OUTWARD", f"Old-corner lift p={p_o} exceeds exact root")
        if float(lift["full_u_sup_min_psi_at_lift"]) >= 0.0:
            report.fail("OUTWARD", f"Old-corner lift p={p_o} full-u sup min Psi not < 0")

    # 6. Theorem 3 Bridge 3 (p=3..9 incl. (0.999, 1-eta_q) strip for p=7,8,9) & beta_eg outward rounding
    b3_certs = cert.t3_analytic_p10["bridge3_p3_to_9_iv_certs"]
    for p_b3 in range(3, 10):
        c_b3 = b3_certs[str(p_b3)]
        checks += 1
        if float(c_b3["iv_psi_eg_ub_at_beta_d"]) >= 0.0:
            report.fail("OUTWARD", f"Bridge 3 p={p_b3} iv UB not < 0")
        if p_b3 in (7, 8, 9) and not c_b3["closes_0p999_to_1_minus_eta_q_strip"]:
            report.fail("OUTWARD", f"Bridge 3 p={p_b3} failed to cover (0.999, 1 - eta_q) strip")
    for p_int, trow in cert.t3_thresh_by_p.items():
        checks += 1
        if float(trow["beta_eg"]) > float(trow["beta_eg_exact"]):
            report.fail("OUTWARD", f"Thm 3 p={p_int} beta_eg {trow['beta_eg']} > exact {trow['beta_eg_exact']}")

    report.stats["outward_rounding_invariants_checked"] = checks


def load_cert_lookup(report: VerificationReport) -> Optional[CertLookup]:
    if not DATA_JSON.is_file():
        report.fail("JSON", f"Missing certification JSON: {DATA_JSON.relative_to(ROOT)}")
        return None
    raw_bytes = DATA_JSON.read_bytes()
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest().upper()
    data = json.loads(raw_bytes.decode("utf-8"))
    n_floats = check_json_finiteness(data, "", report)
    report.stats["json_floats_checked"] = n_floats
    report.stats["json_bytes"] = len(raw_bytes)
    report.stats["json_sha256"] = sha256_hex

    t1 = data["theorem_1_zero_rs_non_shattering"]
    t2 = data["theorem_2_full_hessian_resolvent_and_barrier"]
    t3 = data["theorem_3_and_corollary_3b_contiguity"]

    t1_floors: Dict[str, Dict[str, Any]] = {}
    for row in t1["all_integers_p4_to_p300_floors"]:
        t1_floors[str(row["p"])] = dict(row)
    for key, row in t1["key_p_and_asymptotic_anchors"].items():
        merged = dict(t1_floors.get(str(key), {}))
        merged.update(row)
        t1_floors[str(key)] = merged

    t1_closure: Dict[int, Dict[str, Any]] = {
        int(row["p"]): row for row in t1["open_window_closure_at_beta_d"]["curve"]
    }
    t2_res: Dict[int, Dict[str, Any]] = {
        int(row["p"]): row for row in t2["resolvent_floors_across_p4_to_p300"]
    }
    t3_thresh: Dict[int, Dict[str, Any]] = {
        int(row["p"]): row for row in t3["thresholds_p3_to_p20_and_large_p"]
    }
    t3_exp: Dict[int, Dict[str, Any]] = {
        int(row["p"]): row for row in t3["negative_moments_and_contiguity_exponents"]
    }
    t3_par: Dict[int, Dict[str, Any]] = {
        int(k): v for k, v in t3["variance_parity_law"].items()
    }

    cert = CertLookup(
        raw=data,
        json_size_bytes=len(raw_bytes),
        json_sha256=sha256_hex,
        hp=data["high_precision_constants"],
        t1_floors_by_p=t1_floors,
        t1_exact_p4_p5={str(k): v for k, v in t1["exact_m2_p4_p5"].items()},
        t1_closure_by_p=t1_closure,
        t1_lemmas=t1["lemma_checks_1_1_to_1_7"],
        t1_hdual=t1["m2_4d_fixed_tilt_dual_hessian_iv_cert"],
        t2_resolvent_by_p=t2_res,
        t2_p4_p5=t2["p4_p5_certified_floors"],
        t2_regime2=t2["p4_harmonized_regime_ii_curve"],
        t2_barrier=t2["single_band_regime_ii_barrier"],
        t2_contact_by_p={str(k): v for k, v in t2["contact_tangency"].items()},
        t2_global_dh=t2["global_dh_resolvent_iv_certs"],
        t3_thresh_by_p=t3_thresh,
        t3_exponents_by_p=t3_exp,
        t3_parity_by_p=t3_par,
        t3_analytic_p10=t3["analytic_all_p_ge_10_clearance"],
        p0_bridge=t1["finite_p0_300_bridge_certificate"],
    )
    verify_outward_rounding_invariants(cert, report)
    return cert


# =============================================================================
# 4. LaTeX Tabular Parser & Strict Positional Cross-Check for All 8 Tables
# =============================================================================


@dataclass
class ParsedTable:
    index: int
    start_line: int
    env_name: str
    label: str
    caption: str
    header_rows: List[List[str]]
    data_rows: List[Tuple[int, List[str]]]


def _split_top_level(text: str, sep: str) -> List[str]:
    parts: List[str] = []
    buf: List[str] = []
    depth = 0
    i = 0
    n = len(text)
    sep_len = len(sep)
    while i < n:
        ch = text[i]
        if ch == "\\" and sep != "\\\\":
            if i + 1 < n:
                buf.append(text[i : i + 2])
                i += 2
                continue
        if depth == 0 and text.startswith(sep, i):
            if sep_len == 1 and i > 0 and text[i - 1] == "\\":
                buf.append(ch)
                i += 1
                continue
            parts.append("".join(buf))
            buf = []
            i += sep_len
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return parts


def _strip_table_rules(row: str) -> str:
    s = row
    s = re.sub(
        r"\\(?:toprule|midrule|bottomrule|hline|endfirsthead|endhead|endfoot|endlastfoot)\b",
        "",
        s,
    )
    s = re.sub(r"\\(?:cline|cmidrule)(?:\([^)]*\))?\{[^{}]*\}", "", s)
    s = re.sub(r"\\addlinespace(?:\[[^\]]*\])?", "", s)
    s = re.sub(r"\\rowcolor(?:\[[^\]]*\])?\{[^{}]*\}", "", s)
    s = re.sub(r"^\s*\[[^\]]*\]", "", s)
    return s.strip()


def _extract_brace_arg(text: str, start_idx: int) -> Tuple[str, int]:
    n = len(text)
    i = start_idx
    while i < n and text[i].isspace():
        i += 1
    if i >= n or text[i] != "{":
        return "", start_idx
    depth = 0
    begin = i + 1
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[begin:i], i + 1
        i += 1
    return text[begin:], n


def extract_latex_tables(clean_tex: str) -> List[ParsedTable]:
    tables: List[ParsedTable] = []
    float_spans: List[Tuple[int, int, str, str]] = []
    for fm in re.finditer(r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", clean_tex, flags=re.DOTALL):
        body = fm.group(1)
        cap = ""
        cap_m = re.search(r"\\caption(?:\[[^\]]*\])?", body)
        if cap_m:
            cap, _ = _extract_brace_arg(body, cap_m.end())
        lbl_m = re.search(r"\\label\{([^{}]+)\}", body)
        lbl = lbl_m.group(1).strip() if lbl_m else ""
        float_spans.append((fm.start(), fm.end(), lbl, cap.strip()))

    pat = re.compile(r"\\begin\{(tabular\*?|longtable)\}")
    pos = 0
    idx = 0
    while True:
        m = pat.search(clean_tex, pos)
        if not m:
            break
        env = m.group(1)
        end_tag = f"\\end{{{env}}}"
        end_idx = clean_tex.find(end_tag, m.end())
        if end_idx == -1:
            break
        pos = end_idx + len(end_tag)
        idx += 1

        cursor = m.end()
        if env == "tabular*":
            _, cursor = _extract_brace_arg(clean_tex, cursor)
        while cursor < end_idx and clean_tex[cursor].isspace():
            cursor += 1
        if cursor < end_idx and clean_tex[cursor] == "[":
            close_br = clean_tex.find("]", cursor)
            if close_br != -1 and close_br < end_idx:
                cursor = close_br + 1
        _, cursor = _extract_brace_arg(clean_tex, cursor)
        body = clean_tex[cursor:end_idx]

        label = ""
        caption = ""
        for fs, fe, flbl, fcap in float_spans:
            if fs <= m.start() and end_idx <= fe:
                label, caption = flbl, fcap
                break
        if env == "longtable":
            cap_m = re.search(r"\\caption(?:\[[^\]]*\])?", body)
            if cap_m:
                caption, _ = _extract_brace_arg(body, cap_m.end())
            lbl_m = re.search(r"\\label\{([^{}]+)\}", body)
            if lbl_m:
                label = lbl_m.group(1).strip()

        raw_rows = _split_top_level(body, "\\\\")
        header_rows: List[List[str]] = []
        data_rows: List[Tuple[int, List[str]]] = []
        seen_midrule = False
        running_offset = cursor
        for r_raw in raw_rows:
            row_start_line = line_number_at(clean_tex, running_offset)
            running_offset += len(r_raw) + 2
            has_midrule = "\\midrule" in r_raw or "\\hline" in r_raw
            cleaned = _strip_table_rules(r_raw)
            if not cleaned or cleaned.startswith("\\caption") or cleaned.startswith("\\label"):
                if has_midrule:
                    seen_midrule = True
                continue
            cells = [c.strip() for c in _split_top_level(cleaned, "&")]
            if not seen_midrule and not header_rows:
                header_rows.append(cells)
                if has_midrule:
                    seen_midrule = True
            else:
                data_rows.append((row_start_line, cells))
                if has_midrule:
                    seen_midrule = True

        tables.append(
            ParsedTable(
                index=idx,
                start_line=line_number_at(clean_tex, m.start()),
                env_name=env,
                label=label,
                caption=caption,
                header_rows=header_rows,
                data_rows=data_rows,
            )
        )
    return tables


NUMERIC_TOKEN_RE = re.compile(
    r"(?:[+-]?\d+(?:\.\d+)?\s*(?:\\times|\\cdot)\s*10\^\{?\s*[+-]?\d+\s*\}?)"
    r"|(?:[+-]?\d+(?:\.\d+)?[eE][+-]?\d+)"
    r"|(?:[+-]?\d+\.\d+)"
    r"|(?:(?<![A-Za-z_\\])\b\d{1,3}(?:\{,\}\d{3})+\b)"
    r"|(?:(?<![A-Za-z_\\])\b\d+\b)"
)


def extract_numeric_tokens(cell: str, *, strip_nonvalue_refs: bool = True) -> List[str]:
    s = cell
    if strip_nonvalue_refs:
        s = re.sub(r"\\(?:ref|eqref|cite\w*)\s*(?:\[[^\]]*\])?\{[^{}]*\}", "", s)
        s = re.sub(r"\\sqrt\{\\log\s*2\}", "", s)
        s = re.sub(r"\\sqrt\{\\frac\{1\}\{2\}\\log\s*p\}", "", s)
        s = re.sub(r"\\sqrt\{2/3\}", "", s)
        s = re.sub(r"\\sqrt\{3/4\}", "", s)
        s = re.sub(r"\\sqrt\{3\}", "", s)
        s = re.sub(r"\\sqrt\{1\s*-\s*400/p\}", "400", s)
        s = re.sub(r"2\^\{-1/2\}", "", s)
        s = re.sub(r"O\(1/p\)", "", s)
        s = re.sub(r"\\mathcal\{R\}_\{\\KL,2\}", "", s)
        s = re.sub(r"\\mathcal\{R\}_\{\\LP\}", "", s)
        s = re.sub(r"\\Sigma_4", "", s)
        s = re.sub(r"R_\{\\CSW\}\(1/3\)", "", s)
        s = re.sub(r"\\beta_d\(4\)", "", s)
        s = re.sub(r"\\beta_\{\\mathrm\{2nd\}\}", "", s)
        s = re.sub(r"2\\log\s*2\s*-\s*1", "", s)
        s = re.sub(r"4\\log\s*2\s*-\s*2", "", s)
        s = re.sub(r"\\log\s*2", "", s)
        s = re.sub(r"q\s*\\to\s*1\^-", "", s)
        s = re.sub(r"q\s*\\in\s*\(0,\s*1\)", "", s)
        s = re.sub(r"1\s*-\s*35/300", "", s)
        s = re.sub(r"4\\cosh\^2\(0\.4\)/1\.6", "", s)
        s = re.sub(r"4\s*\\times\s*4", "", s)
        s = re.sub(r"H_\{\\mathrm\{dual\}\}", "", s)
        s = re.sub(r"y_k\s*>\s*1", "", s)
        s = re.sub(r"\\abs\{h\}\s*=\s*2", "", s)
        s = re.sub(r"Lock~[12]", "", s)
        s = re.sub(r"2nd\s+moment", "", s)
        s = re.sub(r"\\!\(p\s*=\s*300\)", "300", s)
    s = re.sub(r"\\multicolumn\{\d+\}\{[^{}]*\}\{(.*)\}", r"\1", s, flags=re.DOTALL)
    s = re.sub(r"\\(?:textbf|mathbf|mathrm|mathit|text|emph|num)\{([^{}]*)\}", r"\1", s)
    return [m.group(0).strip() for m in NUMERIC_TOKEN_RE.finditer(s)]


def parse_p_key(cell: str) -> Optional[str]:
    s = cell.strip()
    s = re.sub(r"\\(?:textbf|mathbf|mathrm|text)\{([^{}]*)\}", r"\1", s)
    if "\\infty" in s or "inf" in s.lower():
        return "inf"
    if re.search(r"(?:\\ge|\\geq|>=)\s*10\b", s):
        return "ge10"
    m = re.search(r"\b(\d+)\b", s)
    if m:
        return m.group(1)
    return None


def classify_table(tbl: ParsedTable) -> str:
    header_text = " ".join(" ".join(r) for r in tbl.header_rows).lower()
    if "prior benchmark" in header_text or "problem / metric" in header_text:
        return "summary_comparison"
    if "quantity / diagnostic" in header_text or "certified value" in header_text:
        return "appendix_constants"
    if "x_{\\mathrm{crit}}" in header_text or "q_{\\mathrm{upper}}" in header_text:
        return "appendix_largep_closure"
    if "exact coeff" in header_text or "emp." in header_text:
        return "appendix_variance_parity"
    if "\\beta_{\\mathrm{2nd}}" in header_text and "\\beta_{\\eg}" in header_text:
        return "appendix_extended_t3"
    if "resolvent" in header_text or "\\delta\\beta" in header_text or "\\kl,2" in header_text:
        return "theorem2_resolvent"
    if "parity" in header_text or "contiguity" in header_text or "neg." in header_text:
        return "theorem3_thresholds"
    if "energy-only" in header_text or "energy+grad" in header_text or "closed at" in header_text:
        return "theorem1_floors"
    return "unknown"


def _assert_token_matches(
    tok: str,
    expected: Sequence[Tuple[str, float]],
    ctx: str,
    report: VerificationReport,
    *,
    check_abs: bool = False,
) -> None:
    if not any(matches_exact_rounding(tok, val, check_abs=check_abs) for _, val in expected):
        exp_desc = ", ".join(f"{name}={val}" for name, val in expected)
        report.fail(
            "TABLES",
            f"{ctx}: printed value {tok!r} does not match expected JSON ({exp_desc}) to exact printed precision",
        )


def _assert_cell_exact_sequence(
    cell: str,
    expected_seq: Sequence[Tuple[str, float]],
    ctx: str,
    report: VerificationReport,
    *,
    check_abs: bool = False,
) -> int:
    tokens = extract_numeric_tokens(cell)
    if len(tokens) != len(expected_seq):
        report.fail(
            "TABLES",
            f"{ctx}: expected {len(expected_seq)} numeric token(s) {[n for n, _ in expected_seq]}, "
            f"found {len(tokens)} ({tokens}) in cell {cell!r}",
        )
        return len(tokens)
    for tok, (name, ref_val) in zip(tokens, expected_seq):
        if not matches_exact_rounding(tok, ref_val, check_abs=check_abs):
            report.fail(
                "TABLES",
                f"{ctx}: token {tok!r} failed exact rounding check against {name}={ref_val} in cell {cell!r}",
            )
    return len(tokens)


def _verify_table_summary_comparison(tbl: ParsedTable, cert: CertLookup, report: VerificationReport) -> Tuple[int, int, int]:
    hp = cert.hp
    t1_p4 = cert.t1_exact_p4_p5["4"]
    t1_p5 = cert.t1_exact_p4_p5["5"]
    t1_inf = cert.t1_floors_by_p["inf"]
    t2_p45 = cert.t2_p4_p5
    t2_r2 = cert.t2_regime2
    t2_b2 = cert.t2_barrier["lock2_unconditional_packing_barrier"]
    t3_p3 = cert.t3_thresh_by_p[3]
    t3_a10 = cert.t3_analytic_p10

    row_specs: List[Tuple[str, List[Tuple[str, float]]]] = [
        (
            "universal floor",
            [
                ("p_min", 4.0),
                ("kim_floor", float(hp["kim_universal_floor_sqrt_log2"])),
                ("kim_peak", float(hp["kim_global_peak_beta_kl"])),
                ("p0", float(cert.p0_bridge["p0_explicit"])),
                ("inf_eg_floor", float(t1_inf["energy_gradient_floor"])),
                ("p4_res_floor", float(t2_p45["p4_floor_resolvent_r_lp"])),
                ("p4_res_gap", float(t2_p45["p4_gap_closed_pct"])),
                ("p5", 5.0),
                ("p5_res_lp_floor", float(t2_p45["p5_floor_resolvent_r_lp"])),
                ("p5_res_lp_gap", float(t2_p45["p5_gap_closed_pct_r_lp"])),
                ("p5_res_kl2_floor", float(t2_p45["p5_floor_resolvent_r_kl2"])),
                ("p5_res_kl2_gap", float(t2_p45["p5_gap_closed_pct_r_kl2"])),
            ],
        ),
        (
            "open $q$-window closure",
            [
                ("p4", 4.0),
                ("p5", 5.0),
                ("prior_0", 0.0),
                ("p4_closed_pct", float(t1_p4["energy_gradient_closed_at_beta_d_pct"])),
                ("p4_closed_upper", float(t1_p4["energy_gradient_closed_interval"][1])),
                ("p5_closed_pct", float(t1_p5["energy_gradient_closed_at_beta_d_pct"])),
                ("p5_closed_lo", float(t1_p5["energy_gradient_closed_interval"][0])),
                ("p5_closed_hi", float(t1_p5["energy_gradient_closed_interval"][1])),
                ("p4_peak_shave_neg", -float(t2_r2["peak_reduction_pct"])),
            ],
        ),
        (
            "large-$p$ window closure",
            [
                ("prior_0", 0.0),
                ("asym_100", 100.0),
                ("c0_400", 400.0),
                ("p_ge_801", 801.0),
                ("p500_closed_pct", float(cert.t1_closure_by_p[500]["closed_pct"])),
                ("p500", 500.0),
                ("p1000_closed_pct", float(cert.t1_closure_by_p[1000]["closed_pct"])),
                ("p1000", 1000.0),
            ],
        ),
        (
            "regime-ii barrier",
            [
                ("p4", 4.0),
                ("q_csw", float(t2_b2["q_csw_exact_crossing"])),
                ("contact_gap", float(t2_b2["contact_gap_r_csw_minus_sigma4"])),
            ],
        ),
        (
            "truncated 2nd moment",
            [
                ("p3", 3.0),
                ("p27", 27.0),
                ("p28", 28.0),
                ("beta_eg_3", float(t3_p3["beta_eg"])),
                ("beta_lb_p10_6", float(t3_a10["energy_only_beta_lower_bound_all_p_ge_10_6dec"])),
                ("beta_lb_p10_8", float(t3_a10["energy_only_beta_lower_bound_all_p_ge_10_8dec"])),
                ("p10", 10.0),
            ],
        ),
        (
            "negative moments",
            [
                ("one", 1.0),
                ("two", 2.0),
                ("four", 4.0),
            ],
        ),
        (
            "quantitative contiguity",
            [
                ("one", 1.0),
                ("five", 5.0),
                ("two", 2.0),
                ("p3", 3.0),
                ("p4", 4.0),
                ("p10", 10.0),
                ("ratio_p3", float(cert.t3_exponents_by_p[3]["contiguity_exponent_ratio_vs_benchmark"])),
                ("ratio_p4", float(cert.t3_exponents_by_p[4]["contiguity_exponent_ratio_vs_benchmark"])),
                ("ratio_p10", float(cert.t3_exponents_by_p[10]["contiguity_exponent_ratio_vs_benchmark"])),
            ],
        ),
    ]

    rows, cells, nums = 0, 0, 0
    for row_line, rcells in tbl.data_rows:
        rows += 1
        cells += len(rcells)
        key_low = rcells[0].lower()
        spec = None
        for substr, cands in row_specs:
            if substr in key_low:
                spec = cands
                break
        if spec is None:
            report.fail("TABLES", f"Table #{tbl.index} line {row_line}: unrecognized comparison row {rcells[0]!r}")
            continue
        for c_idx, cell in enumerate(rcells):
            toks = extract_numeric_tokens(cell)
            for tok in toks:
                nums += 1
                _assert_token_matches(
                    tok,
                    spec,
                    f"Table #{tbl.index} (summary_comparison) line {row_line} col {c_idx + 1}",
                    report,
                )
    return rows, cells, nums


def _verify_table_t1_floors(tbl: ParsedTable, cert: CertLookup, report: VerificationReport) -> Tuple[int, int, int]:
    rows, cells, nums = 0, 0, 0
    kim_floor = float(cert.hp["kim_universal_floor_sqrt_log2"])

    for row_line, rcells in tbl.data_rows:
        rows += 1
        cells += len(rcells)
        if len(rcells) != 6:
            report.fail("TABLES", f"Table #{tbl.index} line {row_line}: expected 6 columns, got {len(rcells)}")
            continue
        p_key = parse_p_key(rcells[0])
        if p_key is None or p_key not in cert.t1_floors_by_p:
            report.fail("TABLES", f"Table #{tbl.index} line {row_line}: unknown p row {rcells[0]!r}")
            continue
        frow = cert.t1_floors_by_p[p_key]
        ctx = f"Table #{tbl.index} (theorem1_floors, p={p_key}) line {row_line}"

        if p_key.isdigit():
            nums += _assert_cell_exact_sequence(rcells[0], [("p", float(p_key))], f"{ctx} col 1", report)
        nums += _assert_cell_exact_sequence(rcells[1], [("beta_d", float(frow["beta_d"]))], f"{ctx} col 2", report)
        nums += _assert_cell_exact_sequence(rcells[2], [("kim_floor", kim_floor)], f"{ctx} col 3", report)
        q_or_x_e = float(frow["energy_only_worst_x"] if p_key == "inf" else frow["energy_only_worst_q"])
        nums += _assert_cell_exact_sequence(
            rcells[3],
            [
                ("energy_only_floor", float(frow["energy_only_floor"])),
                ("energy_only_gap_pct", float(frow["energy_only_gap_pct"])),
                ("energy_only_worst", q_or_x_e),
            ],
            f"{ctx} col 4",
            report,
        )
        q_or_x_eg = float(frow["energy_gradient_worst_x"] if p_key == "inf" else frow["energy_gradient_worst_q"])
        nums += _assert_cell_exact_sequence(
            rcells[4],
            [
                ("energy_gradient_floor", float(frow["energy_gradient_floor"])),
                ("energy_gradient_gap_pct", float(frow["energy_gradient_gap_pct"])),
                ("energy_gradient_worst", q_or_x_eg),
            ],
            f"{ctx} col 5",
            report,
        )
        col6 = rcells[5]
        if col6.strip() in ("---", "--", "-"):
            continue
        if p_key in ("4", "5"):
            ex = cert.t1_exact_p4_p5[p_key]
            nums += _assert_cell_exact_sequence(
                col6,
                [
                    ("closed_pct", float(ex["energy_gradient_closed_at_beta_d_pct"])),
                    ("q_lo", float(ex["energy_gradient_closed_interval"][0])),
                    ("q_hi", float(ex["energy_gradient_closed_interval"][1])),
                ],
                f"{ctx} col 6",
                report,
            )
        elif p_key == "inf":
            nums += _assert_cell_exact_sequence(
                col6,
                [("asym_100", 100.0), ("p_ge_801", 801.0)],
                f"{ctx} col 6",
                report,
            )
        else:
            p_int = int(p_key)
            crow = cert.t1_closure_by_p.get(p_int)
            if crow is None:
                report.fail("TABLES", f"{ctx} col 6: no closure entry in JSON for p={p_int}")
                continue
            exp6: List[Tuple[str, float]] = [("closed_pct", float(crow["closed_pct"]))]
            if crow.get("q_upper_closed") is not None:
                exp6.append(("q_upper_closed", float(crow["q_upper_closed"])))
            nums += _assert_cell_exact_sequence(col6, exp6, f"{ctx} col 6", report)
    return rows, cells, nums


def _verify_table_t2_resolvent(tbl: ParsedTable, cert: CertLookup, report: VerificationReport) -> Tuple[int, int, int]:
    rows, cells, nums = 0, 0, 0
    for row_line, rcells in tbl.data_rows:
        rows += 1
        cells += len(rcells)
        if len(rcells) != 6:
            report.fail("TABLES", f"Table #{tbl.index} line {row_line}: expected 6 columns, got {len(rcells)}")
            continue
        p_key = parse_p_key(rcells[0])
        if p_key is None or not p_key.isdigit() or int(p_key) not in cert.t2_resolvent_by_p:
            report.fail("TABLES", f"Table #{tbl.index} line {row_line}: unknown resolvent p row {rcells[0]!r}")
            continue
        p_int = int(p_key)
        rrow = cert.t2_resolvent_by_p[p_int]
        frow = cert.t1_floors_by_p[p_key]
        ctx = f"Table #{tbl.index} (theorem2_resolvent, p={p_int}) line {row_line}"

        nums += _assert_cell_exact_sequence(rcells[0], [("p", float(p_int))], f"{ctx} col 1", report)
        nums += _assert_cell_exact_sequence(rcells[1], [("beta_d", float(rrow["beta_d"]))], f"{ctx} col 2", report)
        nums += _assert_cell_exact_sequence(
            rcells[2],
            [
                ("eg_floor", float(frow["energy_gradient_floor"])),
                ("eg_gap_pct", float(frow["energy_gradient_gap_pct"])),
            ],
            f"{ctx} col 3",
            report,
        )
        nums += _assert_cell_exact_sequence(
            rcells[3],
            [
                ("res_lp_floor", float(rrow["resolvent_r_lp_floor"])),
                ("res_lp_gap_pct", float(rrow["resolvent_r_lp_gap_pct"])),
                ("res_lp_worst_q", float(rrow["resolvent_r_lp_worst_q"])),
            ],
            f"{ctx} col 4",
            report,
        )
        nums += _assert_cell_exact_sequence(
            rcells[4],
            [("gain_over_eg", float(rrow["gain_over_energy_gradient"]))],
            f"{ctx} col 5",
            report,
        )
        col6 = rcells[5].strip()
        if col6 not in ("---", "--", "-"):
            if "resolvent_r_kl2_floor" not in rrow:
                report.fail("TABLES", f"{ctx} col 6: JSON has no KL2 floor for p={p_int}")
            else:
                nums += _assert_cell_exact_sequence(
                    col6,
                    [
                        ("res_kl2_floor", float(rrow["resolvent_r_kl2_floor"])),
                        ("res_kl2_gap_pct", float(rrow["resolvent_r_kl2_gap_pct"])),
                    ],
                    f"{ctx} col 6",
                    report,
                )
    return rows, cells, nums


def _verify_table_t3_thresholds(tbl: ParsedTable, cert: CertLookup, report: VerificationReport) -> Tuple[int, int, int]:
    rows, cells, nums = 0, 0, 0
    for row_line, rcells in tbl.data_rows:
        rows += 1
        cells += len(rcells)
        if len(rcells) != 8:
            report.fail("TABLES", f"Table #{tbl.index} line {row_line}: expected 8 columns, got {len(rcells)}")
            continue
        p_key = parse_p_key(rcells[0])
        ctx = f"Table #{tbl.index} (theorem3_thresholds, p={p_key}) line {row_line}"

        if p_key == "ge10":
            a10 = cert.t3_analytic_p10
            lb6 = float(a10["energy_only_beta_lower_bound_all_p_ge_10_6dec"])
            m4 = float(a10["margin_beta_over_sqrt_e_lb_4dec"])
            nums += _assert_cell_exact_sequence(rcells[0], [("p_ge_10", 10.0)], f"{ctx} col 1", report)
            nums += _assert_cell_exact_sequence(rcells[2], [("beta_lb_p10_6dec", lb6)], f"{ctx} col 3", report)
            nums += _assert_cell_exact_sequence(rcells[3], [("margin_lb_p10_4dec", m4)], f"{ctx} col 4", report)
            if "p-2" not in rcells[5].replace(" ", ""):
                report.fail("TABLES", f"{ctx} col 6: missing parity formula in {rcells[5]!r}")
            if not re.search(r"\(p-2\)/4", rcells[6].replace(" ", "")):
                report.fail("TABLES", f"{ctx} col 7: missing (p-2)/4 formula in {rcells[6]!r}")
            if not re.search(r"\(p-2\)/2", rcells[7].replace(" ", "")):
                report.fail("TABLES", f"{ctx} col 8: missing (p-2)/2 formula in {rcells[7]!r}")
            continue

        if p_key is None or not p_key.isdigit() or int(p_key) not in cert.t3_thresh_by_p:
            report.fail("TABLES", f"Table #{tbl.index} line {row_line}: unknown p row {rcells[0]!r}")
            continue
        p_int = int(p_key)
        trow = cert.t3_thresh_by_p[p_int]
        erow = cert.t3_exponents_by_p[p_int]

        nums += _assert_cell_exact_sequence(rcells[0], [("p", float(p_int))], f"{ctx} col 1", report)
        expected_parity = str(erow["parity"]).lower()
        if expected_parity not in rcells[0].lower():
            report.fail("TABLES", f"{ctx} col 1: expected parity {expected_parity!r} in {rcells[0]!r}")
        nums += _assert_cell_exact_sequence(rcells[1], [("beta_d", float(trow["beta_d"]))], f"{ctx} col 2", report)
        nums += _assert_cell_exact_sequence(rcells[2], [("beta_eg", float(trow["beta_eg"]))], f"{ctx} col 3", report)
        nums += _assert_cell_exact_sequence(
            rcells[3], [("margin_eg_over_beta_d", float(trow["margin_eg_over_beta_d"]))], f"{ctx} col 4", report
        )
        nums += _assert_cell_exact_sequence(rcells[4], [("beta_c", float(trow["beta_c"]))], f"{ctx} col 5", report)
        rp_cell = re.sub(r"\(\s*\$?\s*\(p\s*-\s*2\)/2\s*\$?\s*\)|\(\s*\$?\s*p\s*-\s*2\s*\$?\s*\)", "", rcells[5])
        nums += _assert_cell_exact_sequence(
            rp_cell, [("r_p", float(erow["variance_parity_exponent_r_p"]))], f"{ctx} col 6", report
        )
        pm2 = p_int - 2
        g4 = math.gcd(pm2, 4)
        num4, den4 = pm2 // g4, 4 // g4
        c7_m = re.search(r"N\^\{\s*-(\d+)(?:/(\d+))?\s*\}", rcells[6])
        if not c7_m:
            report.fail("TABLES", f"{ctx} col 7: expected N^{{-a/b}}, got {rcells[6]!r}")
        else:
            got_num4 = int(c7_m.group(1))
            got_den4 = int(c7_m.group(2)) if c7_m.group(2) else 1
            nums += 1 if got_den4 == 1 else 2
            if got_num4 != num4 or got_den4 != den4:
                report.fail("TABLES", f"{ctx} col 7: expected -{num4}/{den4}, got -{got_num4}/{got_den4}")
        g2 = math.gcd(pm2, 2)
        num2, den2 = pm2 // g2, 2 // g2
        if num2 == 1 and den2 == 1:
            if not re.search(r"e\^\{-c\s*N\}", rcells[7]):
                report.fail("TABLES", f"{ctx} col 8: expected e^{{-c N}}, got {rcells[7]!r}")
        else:
            c8_m = re.search(r"e\^\{-c\s*N\^\{?(\d+)(?:/(\d+))?\}?\}", rcells[7])
            if not c8_m:
                report.fail("TABLES", f"{ctx} col 8: expected e^{{-c N^{{a/b}}}}, got {rcells[7]!r}")
            else:
                got_num2 = int(c8_m.group(1))
                got_den2 = int(c8_m.group(2)) if c8_m.group(2) else 1
                nums += 1 if got_den2 == 1 else 2
                if got_num2 != num2 or got_den2 != den2:
                    report.fail("TABLES", f"{ctx} col 8: expected {num2}/{den2}, got {got_num2}/{got_den2}")
    return rows, cells, nums


def _verify_table_appendix_constants(tbl: ParsedTable, cert: CertLookup, report: VerificationReport) -> Tuple[int, int, int]:
    hp = cert.hp
    p0 = cert.p0_bridge
    p0a = p0["asymptotic_p_ge_300_certificate"]
    l14 = cert.t1_lemmas["lemma_1_4_spectral_entropy_stress"]
    l15 = cert.t1_lemmas["lemma_1_5_spanning_forest_stress"]
    hd = cert.t1_hdual
    c_fl = cert.t2_p4_p5["full_window_cert_at_floor"]
    a10 = cert.t3_analytic_p10

    row_matchers: List[Tuple[str, List[Tuple[str, float]], List[Tuple[str, float]]]] = [
        ("kim universal floor", [], [("sqrt_log2", float(hp["kim_universal_floor_sqrt_log2"]))]),
        (
            "kim global pointwise peak",
            [("peak_q", float(hp["kim_global_peak_q"]))],
            [("peak_beta", float(hp["kim_global_peak_beta_kl"]))],
        ),
        ("q \\to 1", [], [("q_to_1_limit", float(hp["kim_q_to_1_limit"]))]),
        ("asymptotic packing constant", [], [("c_lp_inf", float(hp["c_lp_inf"]))]),
        ("dynamical asymptote", [], [("sqrt_e", float(hp["beta_d_inf_sqrt_e"]))]),
        (
            "alternating series error",
            [("working_digits", float(hp["working_decimal_digits"]))],
            [("alt_err", float(hp["alternating_series_err_at_35_over_300"]))],
        ),
        (
            "finite-$p$ sweep",
            [
                ("p0", float(p0["p0_explicit"])),
                ("p_min", float(p0["p_range_swept"][0])),
                ("p_max", float(p0["p_range_swept"][1])),
                ("beta_sweep", float(p0["beta_sweep_finite_p"])),
            ],
            [
                ("max_psi_iv", float(p0["max_psi_p4_to_p300_iv_ub"])),
                ("max_psi_tight", float(p0["max_psi_p300_tight_iv_ub"])),
                ("max_psi_point", float(p0["max_psi_p300_cont_r_point"])),
                ("boxes", float(p0["bridge2_total_iv_boxes_certified"])),
                ("worst_p", float(p0["worst_p_4_to_300"])),
            ],
        ),
        (
            "bridge region",
            [("p0", float(p0["p0_explicit"])), ("beta_ref", float(p0a["beta_ref"]))],
            [
                ("net_reg1", float(p0a["net_upper_bound_boundary_layer_all_p_ge_300"])),
                ("net_reg2", float(p0a["net_upper_bound_intermediate_bulk_all_p_ge_300"])),
                ("r1_boxes", float(p0a["region_i_boxes_certified"])),
                ("r2_boxes", float(p0a["region_ii_boxes_certified"])),
            ],
        ),
        (
            "dual-hessian",
            [
                ("n_saddles", float(hd["n_saddles_certified"])),
                ("n_y_gt_1", float(hd["n_with_y_gt_1"])),
            ],
            [
                ("n_failed", float(hd["n_failed"])),
                ("n_passed", float(hd["n_passed"])),
                ("min_eig_lb", float(hd["iv_min_eig_lb"])),
            ],
        ),
        (
            "global $(d,h)$",
            [
                ("n_certs", float(len(cert.t2_global_dh))),
                ("p4", 4.0),
                ("p5", 5.0),
            ],
            [
                ("n_certs", float(len(cert.t2_global_dh))),
                ("max_boxes", float(max(c["iv_boxes_certified"] for c in cert.t2_global_dh))),
                ("min_boxes", float(min(c["iv_boxes_certified"] for c in cert.t2_global_dh))),
                ("total_boxes", float(sum(c["iv_boxes_certified"] for c in cert.t2_global_dh))),
            ],
        ),
        (
            "spectral-entropy",
            [("total_trials", float(l14["total_trials"]))],
            [("violations", float(l14["total_ent_violations"] + l14["total_quad_violations"]))],
        ),
        (
            "spanning-forest",
            [("total_trials", float(l15["total_trials"]))],
            [("violations", float(l15["total_det_violations"] + l15["total_quad_violations"]))],
        ),
        (
            "$p = 4$ resolvent",
            [
                ("p4", 4.0),
                ("n_pts", float(c_fl["p4_r_lp"]["n_points"])),
                ("cert_beta", float(c_fl["p4_r_lp"]["cert_beta"])),
            ],
            [("max_psi", float(c_fl["p4_r_lp"]["max_psi_at_floor"]))],
        ),
        (
            "$p = 5$ resolvent",
            [
                ("p5", 5.0),
                ("n_pts_lp", float(c_fl["p5_r_lp"]["n_points"])),
                ("cert_beta_lp", float(c_fl["p5_r_lp"]["cert_beta"])),
                ("cert_beta_kl2", float(c_fl["p5_r_kl2"]["cert_beta"])),
            ],
            [
                ("max_psi_lp", float(c_fl["p5_r_lp"]["max_psi_at_floor"])),
                ("max_psi_kl2", float(c_fl["p5_r_kl2"]["max_psi_at_floor"])),
            ],
        ),
        (
            "threshold complexity",
            [("p4", 4.0)],
            [("sigma4_eth", float(hp["sigma_4_at_e_th"]))],
        ),
        (
            "crossing $q_{\\csw}$",
            [("csw_err", float(hp["csw_crossing_err"]))],
            [("q_csw", float(hp["q_csw_exact"]))],
        ),
        (
            "contact packing rate",
            [],
            [
                ("r_csw_contact", float(hp["r_csw_at_p4_contact"])),
                ("contact_gap", float(hp["csw_contact_gap"])),
            ],
        ),
        (
            "bridge 3",
            [("p3", 3.0), ("p9", 9.0)],
            [("max_psi_b3", float(a10["bridge3_p3_to_9_max_psi_iv_ub_at_beta_d"]))],
        ),
        (
            "analytic $p \\ge 10$",
            [
                ("p10", 10.0),
                ("beta_lb_p10_8", float(a10["energy_only_beta_lower_bound_all_p_ge_10_8dec"])),
                ("beta_lb_p10_6", float(a10["energy_only_beta_lower_bound_all_p_ge_10_6dec"])),
            ],
            [("beta_sq_lb_p10", float(a10["energy_only_beta_sq_lower_bound_all_p_ge_10"]))],
        ),
    ]

    rows, cells, nums = 0, 0, 0
    for row_line, rcells in tbl.data_rows:
        rows += 1
        cells += len(rcells)
        if len(rcells) != 3:
            report.fail("TABLES", f"Table #{tbl.index} line {row_line}: expected 3 columns, got {len(rcells)}")
            continue
        klow = rcells[0].lower()
        matched_spec = None
        for substr, exp_c1, exp_c3 in row_matchers:
            if substr in klow:
                matched_spec = (exp_c1, exp_c3)
                break
        if matched_spec is None:
            report.fail("TABLES", f"Table #{tbl.index} line {row_line}: unrecognized diagnostic row {rcells[0]!r}")
            continue
        exp_c1, exp_c3 = matched_spec
        ctx = f"Table #{tbl.index} (appendix_constants) line {row_line}"
        for tok in extract_numeric_tokens(rcells[0]):
            nums += 1
            _assert_token_matches(tok, exp_c1, f"{ctx} col 1", report)
        for tok in extract_numeric_tokens(rcells[2]):
            nums += 1
            _assert_token_matches(tok, exp_c3, f"{ctx} col 3", report)
    return rows, cells, nums


def _verify_table_largep_closure(tbl: ParsedTable, cert: CertLookup, report: VerificationReport) -> Tuple[int, int, int]:
    rows, cells, nums = 0, 0, 0
    for row_line, rcells in tbl.data_rows:
        rows += 1
        cells += len(rcells)
        if len(rcells) != 5:
            report.fail("TABLES", f"Table #{tbl.index} line {row_line}: expected 5 columns, got {len(rcells)}")
            continue
        p_key = parse_p_key(rcells[0])
        if p_key is None or not p_key.isdigit() or int(p_key) not in cert.t1_closure_by_p:
            report.fail("TABLES", f"Table #{tbl.index} line {row_line}: unknown closure p row {rcells[0]!r}")
            continue
        p_int = int(p_key)
        crow = cert.t1_closure_by_p[p_int]
        ctx = f"Table #{tbl.index} (appendix_largep_closure, p={p_int}) line {row_line}"

        nums += _assert_cell_exact_sequence(rcells[0], [("p", float(p_int))], f"{ctx} col 1", report)
        nums += _assert_cell_exact_sequence(rcells[1], [("closed_pct", float(crow["closed_pct"]))], f"{ctx} col 2", report)
        nums += _assert_cell_exact_sequence(rcells[2], [("q_upper_closed", float(crow["q_upper_closed"]))], f"{ctx} col 3", report)
        nums += _assert_cell_exact_sequence(rcells[3], [("x_crit", float(crow["x_crit"]))], f"{ctx} col 4", report)
        col5 = rcells[4].strip()
        if col5 in ("---", "--", "-"):
            if crow.get("c0_400_certified_lb_pct") is not None:
                report.fail("TABLES", f"{ctx} col 5: missing non-null C0=400 LB {crow['c0_400_certified_lb_pct']}")
        else:
            nums += _assert_cell_exact_sequence(col5, [("c0_400_lb_pct", float(crow["c0_400_certified_lb_pct"]))], f"{ctx} col 5", report)
    return rows, cells, nums


def _verify_table_extended_t3(tbl: ParsedTable, cert: CertLookup, report: VerificationReport) -> Tuple[int, int, int]:
    rows, cells, nums = 0, 0, 0
    for row_line, rcells in tbl.data_rows:
        rows += 1
        cells += len(rcells)
        if len(rcells) != 5:
            report.fail("TABLES", f"Table #{tbl.index} line {row_line}: expected 5 columns, got {len(rcells)}")
            continue
        p_key = parse_p_key(rcells[0])
        if p_key is None or not p_key.isdigit() or int(p_key) not in cert.t3_thresh_by_p:
            report.fail("TABLES", f"Table #{tbl.index} line {row_line}: unknown extended T3 p row {rcells[0]!r}")
            continue
        p_int = int(p_key)
        trow = cert.t3_thresh_by_p[p_int]
        ctx = f"Table #{tbl.index} (appendix_extended_t3, p={p_int}) line {row_line}"

        nums += _assert_cell_exact_sequence(rcells[0], [("p", float(p_int))], f"{ctx} col 1", report)
        nums += _assert_cell_exact_sequence(rcells[1], [("beta_d", float(trow["beta_d"]))], f"{ctx} col 2", report)
        nums += _assert_cell_exact_sequence(rcells[2], [("beta_second_moment", float(trow["beta_second_moment"]))], f"{ctx} col 3", report)
        nums += _assert_cell_exact_sequence(rcells[3], [("beta_eg", float(trow["beta_eg"]))], f"{ctx} col 4", report)
        nums += _assert_cell_exact_sequence(rcells[4], [("beta_c", float(trow["beta_c"]))], f"{ctx} col 5", report)
    return rows, cells, nums


def _verify_table_variance_parity(tbl: ParsedTable, cert: CertLookup, report: VerificationReport) -> Tuple[int, int, int]:
    rows, cells, nums = 0, 0, 0
    for row_line, rcells in tbl.data_rows:
        rows += 1
        cells += len(rcells)
        if len(rcells) != 4:
            report.fail("TABLES", f"Table #{tbl.index} line {row_line}: expected 4 columns, got {len(rcells)}")
            continue
        p_key = parse_p_key(rcells[0])
        if p_key is None or not p_key.isdigit() or int(p_key) not in cert.t3_parity_by_p:
            report.fail("TABLES", f"Table #{tbl.index} line {row_line}: unknown parity p row {rcells[0]!r}")
            continue
        p_int = int(p_key)
        prow = cert.t3_parity_by_p[p_int]
        ctx = f"Table #{tbl.index} (appendix_variance_parity, p={p_int}) line {row_line}"

        nums += _assert_cell_exact_sequence(rcells[0], [("p", float(p_int)), ("r_p_exact", float(prow["r_p_exact"]))], f"{ctx} col 1", report)
        nums += _assert_cell_exact_sequence(rcells[1], [("asymptotic_lead_coeff_exact", float(prow["asymptotic_lead_coeff_exact"]))], f"{ctx} col 2", report)
        nums += _assert_cell_exact_sequence(rcells[2], [("asymptotic_lead_rel_err", float(prow["asymptotic_lead_rel_err"]))], f"{ctx} col 3", report)
        nums += _assert_cell_exact_sequence(rcells[3], [("emp_slope_256k_1024k", float(prow["emp_slope_256k_1024k"]))], f"{ctx} col 4", report)
    return rows, cells, nums


def verify_tables(clean_tex: str, cert: CertLookup, report: VerificationReport) -> None:
    tables = extract_latex_tables(clean_tex)
    report.stats["tables_found"] = len(tables)
    if not tables:
        report.fail("TABLES", "No \\begin{tabular} environments found in manuscript .tex")
        return

    dispatch = {
        "summary_comparison": _verify_table_summary_comparison,
        "theorem1_floors": _verify_table_t1_floors,
        "theorem2_resolvent": _verify_table_t2_resolvent,
        "theorem3_thresholds": _verify_table_t3_thresholds,
        "appendix_constants": _verify_table_appendix_constants,
        "appendix_largep_closure": _verify_table_largep_closure,
        "appendix_extended_t3": _verify_table_extended_t3,
        "appendix_variance_parity": _verify_table_variance_parity,
    }

    total_rows, total_cells, total_numbers = 0, 0, 0
    kinds_seen: List[str] = []
    for tbl in tables:
        kind = classify_table(tbl)
        kinds_seen.append(kind)
        verifier = dispatch.get(kind)
        if verifier is None:
            report.fail("TABLES", f"Table #{tbl.index} (line {tbl.start_line}, label={tbl.label!r}) could not be classified")
            continue
        r, c, n = verifier(tbl, cert, report)
        total_rows += r
        total_cells += c
        total_numbers += n

    report.stats["table_kinds"] = ",".join(kinds_seen)
    report.stats["table_rows_checked"] = total_rows
    report.stats["table_cells_checked"] = total_cells
    report.stats["table_numbers_checked"] = total_numbers


# =============================================================================
# 5. Headline Theorem / Abstract / Prose Constant & Digest Cross-Check
# =============================================================================


@dataclass
class HeadlineCheck:
    name: str
    json_value: Optional[float] = None
    allowed_decimals: Tuple[int, ...] = ()
    regex_override: Optional[str] = None


def verify_headline_constants(clean_tex: str, cert: CertLookup, report: VerificationReport) -> None:
    hp = cert.hp
    t1_p4 = cert.t1_exact_p4_p5["4"]
    t1_p5 = cert.t1_exact_p4_p5["5"]
    t1_inf = cert.t1_floors_by_p["inf"]
    t1_c300 = cert.t1_closure_by_p[300]
    t1_c500 = cert.t1_closure_by_p[500]
    t1_c1000 = cert.t1_closure_by_p[1000]
    p0_asym = cert.p0_bridge["asymptotic_p_ge_300_certificate"]
    t2_p45 = cert.t2_p4_p5
    t2_r2 = cert.t2_regime2
    t2_b2 = cert.t2_barrier["lock2_unconditional_packing_barrier"]
    t3_p3 = cert.t3_thresh_by_p[3]
    t3_a10 = cert.t3_analytic_p10
    old_4 = t2_p45["old_corner_full_u_lifts"]["4"]
    old_5 = t2_p45["old_corner_full_u_lifts"]["5"]

    checks: List[HeadlineCheck] = [
        HeadlineCheck("kim_global_peak_0.911300", float(hp["kim_global_peak_beta_kl"]), (6, 8)),
        HeadlineCheck("kim_universal_floor_sqrt_log2_sym", regex_override=r"\\sqrt\{\\log\s*2\}"),
        HeadlineCheck("kim_universal_floor_0.832555", float(hp["kim_universal_floor_sqrt_log2"]), (6, 8)),
        HeadlineCheck("asymptotic_eg_floor", float(t1_inf["energy_gradient_floor"]), (6,)),
        HeadlineCheck("asymptotic_e_floor", float(t1_inf["energy_only_floor"]), (6,)),
        HeadlineCheck("bridge_p0_300", regex_override=r"p_0\s*=\s*300"),
        HeadlineCheck("p4_beta_d", float(t1_p4["beta_d"]), (8, 6)),
        HeadlineCheck("p4_t1_eg_floor", float(t1_p4["energy_gradient_floor"]), (6,)),
        HeadlineCheck("p4_t1_eg_gap_pct", float(t1_p4["energy_gradient_gap_closed_pct"]), (2,)),
        HeadlineCheck("p4_t1_e_floor", float(t1_p4["energy_only_floor"]), (6,)),
        HeadlineCheck("p4_t1_window_closed_pct", float(t1_p4["energy_gradient_closed_at_beta_d_pct"]), (2,)),
        HeadlineCheck("p4_t1_window_unclosed_pct", float(t1_p4["energy_gradient_unclosed_at_beta_d_pct"]), (2,)),
        HeadlineCheck("p4_t1_right_endpoint", float(t1_p4["energy_gradient_closed_interval"][1]), (6,)),
        HeadlineCheck("p5_beta_d", float(t1_p5["beta_d"]), (8, 6)),
        HeadlineCheck("p5_t1_eg_floor", float(t1_p5["energy_gradient_floor"]), (6,)),
        HeadlineCheck("p5_t1_eg_gap_pct", float(t1_p5["energy_gradient_gap_closed_pct"]), (2,)),
        HeadlineCheck("p5_t1_e_floor", float(t1_p5["energy_only_floor"]), (6,)),
        HeadlineCheck("p5_t1_window_closed_pct", float(t1_p5["energy_gradient_closed_at_beta_d_pct"]), (2,)),
        HeadlineCheck("p5_t1_left_endpoint", float(t1_p5["energy_gradient_closed_interval"][0]), (6,)),
        HeadlineCheck("p5_t1_right_endpoint", float(t1_p5["energy_gradient_closed_interval"][1]), (6,)),
        HeadlineCheck("p300_closure", float(t1_c300["closed_pct"]), (2,)),
        HeadlineCheck("p500_closure", float(t1_c500["closed_pct"]), (2,)),
        HeadlineCheck("p1000_closure", float(t1_c1000["closed_pct"]), (2,)),
        HeadlineCheck("nonasymptotic_C0_400", regex_override=r"C_0\s*=\s*400"),
        HeadlineCheck("nonasymptotic_p_ge_801", regex_override=r"p\s*(?:\\ge|\\geq|>=)\s*801"),
        HeadlineCheck("p0_bridge_net_bound", float(p0_asym["net_upper_bound_boundary_layer_all_p_ge_300"]), (6,)),
        HeadlineCheck("p0_bridge_m2_ub", float(p0_asym["m2_exact_ub_4dec"]), (4,)),
        HeadlineCheck("lemma_a23_ub_0.9502", float(p0_asym["lemma_a2_3_p_theta_mid_ub_4dec"]), (4,)),
        HeadlineCheck("t2_p4_resolvent_floor", float(t2_p45["p4_floor_resolvent_r_lp"]), (6,)),
        HeadlineCheck("t2_p4_resolvent_gap", float(t2_p45["p4_gap_closed_pct"]), (2,)),
        HeadlineCheck("t2_p4_old_corner_lift", float(old_4["full_u_lift_beta"]), (6,)),
        HeadlineCheck("t2_p5_resolvent_r_lp_floor", float(t2_p45["p5_floor_resolvent_r_lp"]), (6,)),
        HeadlineCheck("t2_p5_resolvent_r_kl2_floor", float(t2_p45["p5_floor_resolvent_r_kl2"]), (6,)),
        HeadlineCheck("t2_p5_old_corner_lift", float(old_5["full_u_lift_beta"]), (6,)),
        HeadlineCheck("t2_p4_regime2_peak_before", float(t2_r2["peak_energy_gradient_val"]), (7,)),
        HeadlineCheck("t2_p4_regime2_peak_after", float(t2_r2["peak_resolvent_val"]), (7,)),
        HeadlineCheck("t2_p4_regime2_reduction", float(t2_r2["peak_reduction_pct"]), (2,)),
        HeadlineCheck("barrier_q_csw", float(t2_b2["q_csw_exact_crossing"]), (8,)),
        HeadlineCheck("barrier_contact_gap", float(t2_b2["contact_gap_r_csw_minus_sigma4"]), (8,)),
        HeadlineCheck("barrier_sigma4_eth", float(t2_b2["sigma_4_at_e_th"]), (8,)),
        HeadlineCheck("barrier_r_csw_contact", float(t2_b2["r_csw_at_contact"]), (8,)),
        HeadlineCheck("t3_beta_eg_3", float(t3_p3["beta_eg"]), (8, 6)),
        HeadlineCheck("t3_beta_d_3", float(t3_p3["beta_d"]), (8, 6)),
        HeadlineCheck("t3_p3_hump_q", float(t3_a10["p3_off_zero_local_max_at_beta_d3"]["q_star"]), (6,)),
        HeadlineCheck("t3_analytic_p10_sq", float(t3_a10["energy_only_beta_sq_lower_bound_all_p_ge_10"]), (8, 6)),
        HeadlineCheck("t3_analytic_p10_beta_6dec", float(t3_a10["energy_only_beta_lower_bound_all_p_ge_10_6dec"]), (6,)),
        HeadlineCheck("t3_analytic_p10_beta_8dec", float(t3_a10["energy_only_beta_lower_bound_all_p_ge_10_8dec"]), (8,)),
        HeadlineCheck("t3_parity_exponents", regex_override=r"(?:\\(?:t)?frac\{p\s*-\s*2\}\{2\}|\(p\s*-\s*2\)/2)"),
        HeadlineCheck("t3_negative_moment_rate", regex_override=r"(?:\\(?:t)?frac\{p\s*-\s*2\}\{4\}|\(p\s*-\s*2\)/4)"),
        HeadlineCheck("t3_contiguity_vs_one_fifth", regex_override=r"N\^\{?(?:1/5|\\frac\{1\}\{5\})\}?"),
        HeadlineCheck("json_sha256_digest", regex_override=re.escape(cert.json_sha256)),
        HeadlineCheck(
            "json_byte_size",
            regex_override=re.escape(f"{cert.json_size_bytes:,}").replace(",", r"(?:,|\{,\})"),
        ),
    ]

    passed = 0
    for chk in checks:
        if chk.regex_override is not None:
            ok = re.search(chk.regex_override, clean_tex) is not None
            if not ok:
                report.fail("HEADLINE", f"Missing required constant/formula '{chk.name}' matching /{chk.regex_override}/")
            else:
                passed += 1
        else:
            assert chk.json_value is not None and chk.allowed_decimals
            found = False
            expected_strs: List[str] = []
            for decs in chk.allowed_decimals:
                for cand_s in format_exact_strings(chk.json_value, decs):
                    if cand_s not in expected_strs:
                        expected_strs.append(cand_s)
                    escaped = re.escape(cand_s.lstrip("-"))
                    pat = rf"(?<!\d)-\s*{escaped}(?!\d)" if cand_s.startswith("-") else rf"(?<!\d)\+?{escaped}(?!\d)"
                    if re.search(pat, clean_tex):
                        found = True
                        break
                if found:
                    break
            if not found and chk.json_value != 0.0 and abs(chk.json_value) < 0.01:
                # Also accept matching scientific notation (e.g. -7.77 \times 10^{-4})
                exp10 = math.floor(math.log10(abs(chk.json_value)))
                mant = abs(chk.json_value) * (10.0 ** (-exp10))
                for m_decs in (2, 3, 4):
                    for m_str in format_exact_strings(mant, m_decs):
                        sign_p = r"-\s*" if chk.json_value < 0 else r"\+?"
                        sci_pat = rf"{sign_p}{re.escape(m_str)}\s*(?:\\times|\\cdot)\s*10\^\{{?\s*{exp10}\s*\}}?"
                        if re.search(sci_pat, clean_tex):
                            found = True
                            break
                    if found:
                        break
            if not found:
                report.fail(
                    "HEADLINE",
                    f"Missing JSON-certified headline constant '{chk.name}': expected one of {expected_strs} (JSON={chk.json_value})",
                )
            else:
                passed += 1

    # Confirm violated non-outward-rounded values do NOT reappear in .tex
    violated_non_outward: Tuple[str, ...] = (
        "1.709326",
        "1.70932551",
        "0.926893",
        "0.927126",
        "0.922620",
        "1.149161",
        "1.093638",
        "1.144071",
        "0.763803",
        "0.756764",
        "0.747731",
        "0.783637",
    )
    for bad_val in violated_non_outward:
        m = re.search(rf"(?<!\d){re.escape(bad_val)}(?!\d)", clean_tex)
        if m:
            ln = line_number_at(clean_tex, m.start())
            report.fail("OUTWARD", f"Non-outward-rounded violated constant {bad_val!r} found in .tex line {ln}")

    report.stats["headline_constants_checked"] = len(checks)
    report.stats["headline_constants_passed"] = passed


# =============================================================================
# 6. Figures & Vector PDF Font Integrity (/Type3 == 0) + Metadata + Page Count
# =============================================================================


def inspect_pdf_binary(pdf_path: Path) -> Tuple[int, int, List[str], Optional[int], bool]:
    raw = pdf_path.read_bytes()
    raw_type3 = len(re.findall(rb"/Type3\b", raw))
    stream_type3 = 0
    path_hits: List[str] = []
    decompressed_chunks: List[bytes] = [raw]

    def _scan_text_chunk(chunk_bytes: bytes, where: str) -> None:
        text = chunk_bytes.decode("latin-1", errors="ignore")
        for label, pat in LOCAL_PATH_PATTERNS:
            if pat.search(text):
                path_hits.append(f"{pdf_path.name} ({where}): {label}")

    _scan_text_chunk(raw, "raw")
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, flags=re.DOTALL):
        chunk = match.group(1)
        try:
            decoded = zlib.decompress(chunk)
        except zlib.error:
            continue
        decompressed_chunks.append(decoded)
        stream_type3 += len(re.findall(rb"/Type3\b", decoded))
        _scan_text_chunk(decoded, "stream")

    combined = b"\n".join(decompressed_chunks)
    has_author = (
        b"Charroin" in combined
        or "Charroin".encode("utf-16-be") in combined
    )
    page_objs = len(re.findall(rb"/Type\s*/Page\b(?!s)", combined))
    counts = [
        int(m.group(1))
        for m in re.finditer(rb"/Type\s*/Pages\b[^<>]{0,200}?/Count\s+(\d+)", combined, flags=re.DOTALL)
    ]
    counts += [
        int(m.group(1))
        for m in re.finditer(rb"/Count\s+(\d+)[^<>]{0,200}?/Type\s*/Pages\b", combined, flags=re.DOTALL)
    ]
    page_count = max(counts) if counts else (page_objs if page_objs > 0 else None)
    return raw_type3, stream_type3, path_hits, page_count, has_author


def verify_figures_and_pdfs(clean_tex: Optional[str], report: VerificationReport) -> None:
    cited_figs: List[str] = []
    if clean_tex is not None:
        for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^{}]+)\}", clean_tex):
            arg = m.group(1).strip()
            ln = line_number_at(clean_tex, m.start())
            cited_figs.append(arg)
            if not arg.startswith("figures/") or ".." in arg or ":" in arg or "\\" in arg:
                report.fail("FIGURES", f"Line {ln}: invalid \\includegraphics path {arg!r} (must be relative 'figures/...')")
            else:
                fig_disk = PAPER_DIR / arg
                if not fig_disk.is_file() and not (PAPER_DIR / (arg + ".pdf")).is_file():
                    report.fail("FIGURES", f"Line {ln}: cited figure missing on disk: {arg!r}")

        cited_basenames = {Path(p).name if p.endswith(".pdf") else Path(p).name + ".pdf" for p in cited_figs}
        for exp in EXPECTED_FIGURES:
            if exp not in cited_basenames:
                report.fail("FIGURES", f"Expected figure not referenced via \\includegraphics in .tex: {exp}")

    report.stats["figures_cited"] = len(cited_figs)

    total_type3 = 0
    pdfs_scanned = 0
    for exp in EXPECTED_FIGURES:
        fpath = FIG_DIR / exp
        if not fpath.is_file():
            report.fail("FIGURES", f"Expected figure PDF missing on disk: paper/figures/{exp}")
            continue
        raw_t3, str_t3, path_hits, _, has_author = inspect_pdf_binary(fpath)
        pdfs_scanned += 1
        total_type3 += raw_t3 + str_t3
        if raw_t3 or str_t3:
            report.fail("FIGURES", f"{exp}: detected /Type3 bitmap fonts (raw={raw_t3}, streams={str_t3})")
        if not has_author:
            report.fail("METADATA", f"{exp}: missing author metadata in figure PDF")
        for hit in path_hits:
            report.fail("PATHS", f"Local path leak in PDF: {hit}")

    manuscript_pages: Optional[int] = None
    for candidate in (
        PAPER_DIR / "pspin_zero_rs_nonshattering.pdf",
        PAPER_DIR / "paper.pdf",
        ROOT / "paper.pdf",
    ):
        if candidate.is_file():
            raw_t3, str_t3, path_hits, pcount, has_author = inspect_pdf_binary(candidate)
            pdfs_scanned += 1
            total_type3 += raw_t3 + str_t3
            if manuscript_pages is None and pcount is not None:
                manuscript_pages = pcount
            if raw_t3 or str_t3:
                report.fail("FIGURES", f"{candidate.relative_to(ROOT)}: detected /Type3 bitmap fonts (raw={raw_t3}, streams={str_t3})")
            if not has_author:
                report.fail("METADATA", f"{candidate.relative_to(ROOT)}: missing author metadata in manuscript PDF")
            for hit in path_hits:
                report.fail("PATHS", f"Local path leak in manuscript PDF: {hit}")

    report.stats["pdfs_scanned"] = pdfs_scanned
    report.stats["type3_fonts_total"] = total_type3
    report.stats["manuscript_pages"] = manuscript_pages


# =============================================================================
# 7. BibTeX, Optional .bbl & Cross-Reference Integrity
# =============================================================================


def parse_bib_keys(bib_path: Path, report: VerificationReport) -> Set[str]:
    if not bib_path.is_file():
        report.fail("BIB", f"Missing bibliography file: {bib_path.relative_to(ROOT)}")
        return set()

    raw = bib_path.read_bytes()
    non_ascii = [(idx, b) for idx, b in enumerate(raw) if b >= 128]
    report.stats["bib_bytes"] = len(raw)
    report.stats["bib_non_ascii_bytes"] = len(non_ascii)
    if non_ascii:
        report.fail("BIB", f"paper/refs.bib contains {len(non_ascii)} non-ASCII byte(s) (first at offset {non_ascii[0][0]})")

    text = raw.decode("ascii", errors="replace")
    depth = 0
    min_depth = 0
    for line in text.splitlines():
        if line.lstrip().startswith("%"):
            continue
        for ch in line:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth < min_depth:
                    min_depth = depth
    if depth != 0 or min_depth < 0:
        report.fail("BIB", f"paper/refs.bib brace imbalance: final_depth={depth}, min_depth={min_depth}")

    keys: Set[str] = set()
    dups: List[str] = []
    for m in re.finditer(r"^\s*@([A-Za-z]+)\s*\{\s*([^,\s]+)\s*,", text, flags=re.MULTILINE):
        etype = m.group(1).lower()
        if etype in ("comment", "preamble", "string"):
            continue
        key = m.group(2).strip()
        if key in keys:
            dups.append(key)
        keys.add(key)
    if dups:
        report.fail("BIB", f"Duplicate keys in paper/refs.bib: {dups}")

    report.stats["bib_entries"] = len(keys)
    return keys


def parse_bbl_keys(bbl_path: Path, report: VerificationReport) -> Optional[Set[str]]:
    if not bbl_path.is_file():
        report.stats["bbl_status"] = "not_present"
        return None
    raw = bbl_path.read_bytes()
    non_ascii = [i for i, b in enumerate(raw) if b >= 128]
    report.stats["bbl_non_ascii_bytes"] = len(non_ascii)
    if non_ascii:
        report.fail("BBL", f"{bbl_path.name} contains {len(non_ascii)} non-ASCII byte(s)")
    text = strip_tex_comments(raw.decode("utf-8", errors="replace"))
    keys: Set[str] = set()
    dups: List[str] = []
    i = 0
    n = len(text)
    marker = "\\bibitem"
    while True:
        idx = text.find(marker, i)
        if idx == -1:
            break
        cur = idx + len(marker)
        while cur < n and text[cur].isspace():
            cur += 1
        if cur < n and text[cur] == "[":
            bdepth = 0
            cdepth = 0
            while cur < n:
                ch = text[cur]
                if ch == "\\":
                    cur += 2
                    continue
                if ch == "{":
                    cdepth += 1
                elif ch == "}":
                    cdepth = max(0, cdepth - 1)
                elif ch == "[" and cdepth == 0:
                    bdepth += 1
                elif ch == "]" and cdepth == 0:
                    bdepth -= 1
                    if bdepth == 0:
                        cur += 1
                        break
                cur += 1
        key, cur = _extract_brace_arg(text, cur)
        key = key.strip()
        if key:
            if key in keys:
                dups.append(key)
            keys.add(key)
        i = max(cur, idx + len(marker))

    if dups:
        report.fail("BBL", f"Duplicate \\bibitem keys in .bbl: {dups}")
    report.stats["bbl_status"] = "checked"
    report.stats["bbl_entries"] = len(keys)
    return keys


def extract_tex_citations(clean_tex: str) -> Tuple[Set[str], int]:
    cite_re = re.compile(
        r"\\cite(?:p|t|alt|alp|author|year|yearpar|num|text|s)?\*?"
        r"(?:\s*\[[^\]]*\]){0,2}\s*\{([^{}]+)\}"
    )
    keys: Set[str] = set()
    occurrences = 0
    for m in cite_re.finditer(clean_tex):
        for part in m.group(1).split(","):
            k = part.strip()
            if k:
                keys.add(k)
                occurrences += 1
    return keys, occurrences


def verify_citations_and_refs(clean_tex: Optional[str], report: VerificationReport) -> None:
    bib_keys = parse_bib_keys(BIB_PATH, report)
    if clean_tex is None:
        return
    cited_keys, cite_count = extract_tex_citations(clean_tex)
    bbl_keys = parse_bbl_keys(BBL_PATH, report)

    report.stats["cited_unique_keys"] = len(cited_keys)
    report.stats["citation_occurrences"] = cite_count
    if not cited_keys:
        report.fail("CITE", "Zero \\cite commands extracted from manuscript .tex")
    else:
        missing_in_bib = sorted(cited_keys - bib_keys)
        if missing_in_bib:
            report.fail("CITE", f"Cited key(s) missing from paper/refs.bib: {missing_in_bib}")
        if bbl_keys is not None:
            missing_in_bbl = sorted(cited_keys - bbl_keys)
            bbl_missing_in_bib = sorted(bbl_keys - bib_keys)
            if missing_in_bbl:
                report.fail("CITE", f"Cited key(s) missing as \\bibitem in .bbl: {missing_in_bbl}")
            if bbl_missing_in_bib:
                report.fail("CITE", f".bbl \\bibitem key(s) missing from paper/refs.bib: {bbl_missing_in_bib}")

    labels = set(re.findall(r"\\label\{([^{}]+)\}", clean_tex))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^{}]+)\}", clean_tex))
    missing_labels = sorted(refs - labels)
    report.stats["tex_labels"] = len(labels)
    report.stats["tex_refs_unique"] = len(refs)
    if missing_labels:
        report.fail("REFS", f"Undefined \\ref/\\eqref target(s) in .tex: {missing_labels}")


# =============================================================================
# 8. Scientific Honesty, Prose Punctuation, ASCII & Local Path Checks
# =============================================================================


def check_prose_exclamations_tex(clean_tex: str, report: VerificationReport) -> int:
    prose = strip_nonprose_tex_exclamation_syntax(strip_tex_math(clean_tex))
    hits = 0
    for m in re.finditer(r"!", prose):
        ln = line_number_at(prose, m.start())
        ctx = prose[max(0, m.start() - 25) : min(len(prose), m.end() + 25)].replace("\n", " ")
        report.fail("PROSE", f"paper/pspin_zero_rs_nonshattering.tex:{ln}: prose exclamation mark: {ctx!r}")
        hits += 1
    return hits


def check_prose_exclamations_bib(bib_text: str, report: VerificationReport) -> int:
    clean = strip_tex_math(strip_tex_comments(bib_text))
    hits = 0
    for m in re.finditer(r"!", clean):
        ln = line_number_at(clean, m.start())
        ctx = clean[max(0, m.start() - 25) : min(len(clean), m.end() + 25)].replace("\n", " ")
        report.fail("PROSE", f"paper/refs.bib:{ln}: exclamation mark in BibTeX: {ctx!r}")
        hits += 1
    return hits


def check_prose_exclamations_readme(readme_text: str, report: VerificationReport) -> int:
    s = re.sub(r"```.*?```", _blank_preserving_newlines, readme_text, flags=re.DOTALL)
    s = re.sub(r"`[^`\n]+`", _blank_preserving_newlines, s)
    s = strip_tex_math(s)
    s = re.sub(r"!\[", " [", s)
    s = re.sub(r"\[!(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]", _blank_preserving_newlines, s)
    hits = 0
    for m in re.finditer(r"!", s):
        ln = line_number_at(s, m.start())
        ctx = s[max(0, m.start() - 25) : min(len(s), m.end() + 25)].replace("\n", " ")
        report.fail("PROSE", f"README.md:{ln}: prose exclamation mark: {ctx!r}")
        hits += 1
    return hits


def check_scientific_honesty_tex(clean_tex: str, report: VerificationReport) -> None:
    has_qcsw = (
        re.search(r"0\.80822056", clean_tex) is not None
        and re.search(r"0\.00958537", clean_tex) is not None
        and re.search(r"Chabauty|CSW", clean_tex, re.IGNORECASE) is not None
    )
    if not has_qcsw:
        report.fail("HONESTY", "Manuscript .tex must state the q_CSW single-band barrier (0.80822056 and gap 0.00958537)")

    has_subag_caveat = (
        re.search(r"Subag", clean_tex) is not None
        and re.search(r"conditional\s+second[\-\s]+moment", clean_tex, re.IGNORECASE) is not None
        and re.search(r"caveat|relies\s+on|open\s+in\s+full\s+generality|remains\s+open", clean_tex, re.IGNORECASE) is not None
    )
    if not has_subag_caveat:
        report.fail("HONESTY", "Manuscript .tex must state the Subag conditional second-moment caveat on Lock 1")

    has_scope_distinction = (
        re.search(r"ElAlaouiMontanariSellke2025|El\s+Alaoui", clean_tex) is not None
        and re.search(r"general[\-\s]+cluster|distinct\s+from", clean_tex, re.IGNORECASE) is not None
    )
    if not has_scope_distinction:
        report.fail("HONESTY", "Manuscript .tex must distinguish critical-point-band shattering from general-cluster shattering")

    sentences = re.split(r"(?<=[.!?])\s+|\n\s*\n", clean_tex)
    overclaim_re = re.compile(
        r"(?:100\s*\\%|complete(?:ly)?\s+clos\w+|fully\s+clos\w+|entire\s+(?:open\s+)?(?:q-)?window)",
        re.IGNORECASE,
    )
    p4_re = re.compile(r"\bp\s*=\s*4\b")
    negation_re = re.compile(
        r"\b(?:not|no|cannot|fails?\s+to|prevent\w*|obstruct\w*|barrier|caveat|remains?\s+open|residual|sliver)\b",
        re.IGNORECASE,
    )
    for sent in sentences:
        if p4_re.search(sent) and overclaim_re.search(sent) and not negation_re.search(sent):
            if re.search(r"100\s*\\%\s*(?:-|\u2013|\u2014|\\minus)\s*O\s*\(", sent):
                continue
            compact = " ".join(sent.split())[:160]
            report.fail("HONESTY", f"Potential p=4 full-closure overclaim: {compact!r}")


def verify_scientific_hygiene(clean_tex: Optional[str], report: VerificationReport) -> None:
    if TEX_PATH.is_file():
        raw_tex_bytes = TEX_PATH.read_bytes()
        non_ascii_tex = [i for i, b in enumerate(raw_tex_bytes) if b >= 128]
        report.stats["tex_non_ascii_bytes"] = len(non_ascii_tex)
        if non_ascii_tex:
            report.fail("ASCII", f"paper/pspin_zero_rs_nonshattering.tex contains {len(non_ascii_tex)} non-ASCII byte(s)")

    text_targets: List[Path] = [
        TEX_PATH,
        BBL_PATH,
        BIB_PATH,
        ROOT / "scripts" / "certify_zero_rs.py",
        ROOT / "scripts" / "generate_figures.py",
        DATA_JSON,
        ROOT / "scripts" / "verify_tables.py",
        ROOT / "README.md",
    ]
    scanned_files = 0
    path_leaks = 0
    for fpath in text_targets:
        if not fpath.is_file():
            continue
        rel = str(fpath.relative_to(ROOT)).replace("\\", "/")
        raw_text = fpath.read_text(encoding="utf-8", errors="replace")
        scanned_files += 1
        # Avoid flagging our own regex pattern definitions inside verify_tables.py
        if fpath.name != "verify_tables.py":
            for label, pat in LOCAL_PATH_PATTERNS:
                for m in pat.finditer(raw_text):
                    ln = line_number_at(raw_text, m.start())
                    report.fail("PATHS", f"{rel}:{ln}: local filesystem path leak ({label}): {m.group(0)!r}")
                    path_leaks += 1
        if fpath == BIB_PATH:
            check_prose_exclamations_bib(raw_text, report)
        elif fpath.name == "README.md":
            check_prose_exclamations_readme(raw_text, report)

    if clean_tex is not None:
        check_prose_exclamations_tex(clean_tex, report)
        check_scientific_honesty_tex(clean_tex, report)

    report.stats["files_scanned"] = scanned_files
    report.stats["local_path_leaks"] = path_leaks


# =============================================================================
# 9. Optional LaTeX & BibTeX Compile Log Audit
# =============================================================================


def verify_build_logs(report: VerificationReport) -> None:
    if not LOG_PATH.is_file():
        report.stats["latex_log_status"] = "not_present"
    else:
        log_text = LOG_PATH.read_text(encoding="utf-8", errors="replace")
        err_lines = re.findall(r"^!.*$", log_text, flags=re.MULTILINE)
        warn_lines = re.findall(
            r"^(?:LaTeX|Package\s+\S+|Class\s+\S+|natbib|hyperref)\s+Warning:.*$",
            log_text,
            flags=re.MULTILINE,
        )
        bad_boxes = re.findall(r"^(?:Overfull|Underfull)\s+\\[hv]box.*$", log_text, flags=re.MULTILINE)
        undef_refs = re.findall(
            r"(?:There were undefined references|Label\(s\) may have changed|Citation `[^']+' on page \d+ undefined|Missing character:)",
            log_text,
        )
        report.stats["latex_log_status"] = "checked"
        report.stats["latex_log_errors"] = len(err_lines)
        report.stats["latex_log_warnings"] = len(warn_lines) + len(undef_refs)
        report.stats["latex_log_bad_boxes"] = len(bad_boxes)
        for line in err_lines[:10]:
            report.fail("LATEX_LOG", f"TeX error: {line.strip()}")
        for line in warn_lines[:10]:
            report.fail("LATEX_LOG", f"LaTeX warning: {line.strip()}")
        for line in undef_refs[:10]:
            report.fail("LATEX_LOG", f"Unresolved reference/citation/glyph: {line.strip()}")
        for line in bad_boxes[:10]:
            report.fail("LATEX_LOG", f"Bad box: {line.strip()}")

    if not BLG_PATH.is_file():
        report.stats["bibtex_log_status"] = "not_present"
    else:
        blg_text = BLG_PATH.read_text(encoding="utf-8", errors="replace")
        m_warn = re.search(r"warning\$\s*--\s*(\d+)", blg_text)
        blg_warns = int(m_warn.group(1)) if m_warn else 0
        blg_errs = len(re.findall(r"(?:I found no|I couldn't open|error message)", blg_text, re.IGNORECASE))
        report.stats["bibtex_log_status"] = "checked"
        report.stats["bibtex_log_warnings"] = blg_warns
        report.stats["bibtex_log_errors"] = blg_errs
        if blg_warns > 0:
            report.fail("BIBTEX_LOG", f"BibTeX reported {blg_warns} warning(s) in {BLG_PATH.name}")
        if blg_errs > 0:
            report.fail("BIBTEX_LOG", f"BibTeX reported {blg_errs} error(s) in {BLG_PATH.name}")


# =============================================================================
# 10. Entrypoint
# =============================================================================


def run_all_checks() -> VerificationReport:
    report = VerificationReport()
    cert = load_cert_lookup(report)

    clean_tex: Optional[str] = None
    if not TEX_PATH.is_file():
        report.fail("TEX", f"Missing manuscript source: {TEX_PATH.relative_to(ROOT)}")
    else:
        raw_tex = TEX_PATH.read_text(encoding="utf-8")
        clean_tex = strip_tex_comments(raw_tex)

    if cert is not None and clean_tex is not None:
        verify_tables(clean_tex, cert, report)
        verify_headline_constants(clean_tex, cert, report)

    verify_figures_and_pdfs(clean_tex, report)
    verify_citations_and_refs(clean_tex, report)
    verify_scientific_hygiene(clean_tex, report)
    verify_build_logs(report)
    return report


def main() -> int:
    report = run_all_checks()

    print("=== Automated Scientific Manuscript & Certification Verification ===")
    for k in sorted(report.stats):
        print(f"  {k}: {report.stats[k]}")

    if report.errors:
        print(f"\nFAILED with {len(report.errors)} issue(s):")
        for err in report.errors:
            print(f"  - {err}")
        return 1

    print("\nALL CHECKS PASSED (0 mismatches, 0 warnings, 0 Type3, 0 outward-rounding violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
