# Unconditional Zero-RS Non-Shattering for All Pure Spherical p-Spin Models (p >= 4) and Quantitative Contiguity Past beta_d

Manuscript, deterministic numerical certification suite, vector figure generator, and automated table-verification code for:

> **Unconditional Zero-RS Non-Shattering for All Pure Spherical $p$-Spin Models ($p \ge 4$) and Quantitative Contiguity Past $\beta_d$**
>
> **Author:** François Charroin

The compiled 39-page manuscript is provided directly at [`paper.pdf`](paper.pdf), with complete LaTeX source, bibliography, pre-compiled `.bbl`, and vector PDF figures in [`paper/`](paper/).

---

## Model Normalization

All theorems, proofs, and numerical certificates use the canonical pure spherical $p$-spin normalization on $S_N = \{\sigma \in \mathbb{R}^N : \|\sigma\|_2 = \sqrt{N}\}$ with normalized Haar measure $\mu_0$:

- Centered Gaussian Hamiltonian $H_N(\sigma)$ with covariance $\mathbb{E}[H_N(\sigma)H_N(\sigma')] = N R(\sigma,\sigma')^p$, where $R(\sigma,\sigma') = N^{-1}\langle \sigma, \sigma' \rangle$.
- Dynamical threshold $\beta_d(p) = \sqrt{(p-1)^{p-1} / (p(p-2)^{p-2})} < \sqrt{e} = 1.64872127\ldots$ and static condensation threshold $\beta_c(p) > \beta_d(p)$.
- Benchmark thresholds implied by Kim (`arXiv:2608.14369v2`, eqs. (1.4) and (3.10)): universal floor $\inf_{q > 2^{-1/2}} \beta_{\mathrm{KL}}(q) = \sqrt{\log 2} = 0.83255461$, global pointwise peak $\max_{q > 2^{-1/2}} \beta_{\mathrm{KL}}(q) = 0.91129997$ at $q = 0.85265193$, and $q \to 1^-$ limit $\sqrt{4\log 2 - 2} = 0.87897026$.

---

## Summary of Main Results

Every scalar below is verified directly against `data/zero_rs_cert_results.json` (master seed `20261221`). All proof-critical finite-$p$ bridges, reference constants ($50$-digit precision), $4\times 4$ fixed-tilt dual-Hessian positive-definiteness checks, and global $(d,h)$ resolvent box checks are certified using outward-rounded `mpmath.iv` interval arithmetic (every lower bound and closed right endpoint floored downward; every upper bound and closed left endpoint ceiled upward), while secondary plotting sweeps and Richardson parity-law diagnostics use IEEE 754 `float64` arithmetic.

### Theorem 1: All-$p \ge 4$ Unconditional Zero-RS Non-Shattering

Combining bordered-block GOE cofactor bounds, an exact spectral-entropy inequality on the open correlation elliptope, a spanning-forest Cholesky decomposition, and an explicit finite-$p_0 = 300$ perturbation bridge certified in outward-rounded `mpmath.iv` interval arithmetic, we establish unconditional (zero replica-symmetry) fixed-$q$ and energy-unrestricted critical-point-band non-shattering inside Kim's open overlap window $q \in (2^{-1/2}, \sqrt{(p-2)/(p-1)}]$ for every integer $p \ge 4$:

- **All integers $p \ge 4$:** The universal non-shattering floor $\beta_{\mathrm{floor}}^{\mathrm{uncond}}(p)$ strictly exceeds both Kim's universal floor $\sqrt{\log 2} = 0.832555$ and the global pointwise peak $\max_q \beta_{\mathrm{KL}}(q) = 0.911300$ implied by Kim eqs. (1.4) and (3.10) for every integer $p \ge 4$, with $\liminf_{p\to\infty} \beta_{\mathrm{floor}}^{\mathrm{uncond}}(p) \ge 0.927125$ (energy-only: $\ge 0.922619$). Representative floors: $1.053352$ at $p=6$ ($37.18\%$ of $[\sqrt{\log 2}, \beta_d(6)]$), $0.994796$ at $p=10$ ($23.61\%$), and $0.929076$ at $p=300$ ($11.88\%$).
- **$p = 4$ ($\beta_d(4) = 3\sqrt{3}/4 = 1.29903811$):** Universal non-shattering across all $q \in (0,1)$ holds for every $\beta < 1.144070$ ($66.77\%$ of $[\sqrt{\log 2}, \beta_d(4)]$; energy-only: $1.141763$, $66.28\%$). At $\beta = \beta_d(4)$, $51.82\%$ of Kim's open $q$-window, $q \in (0.707107, 0.763802]$, is closed (energy-only: $45.39\%$, $q \in (0.707107, 0.756763]$).
- **$p = 5$ ($\beta_d(5) = 16/(3\sqrt{15}) = 1.37706075$):** Universal non-shattering holds for every $\beta < 1.088114$ ($46.93\%$ of the gap; energy-only: $1.084901$, $46.34\%$). At $\beta = \beta_d(5)$, $22.59\%$ of Kim's open $q$-window, $q \in [0.747732, 0.783636]$, is closed.
- **Non-asymptotic $100\% - O(1/p)$ closure at $\beta_d(p)$:** For every integer $p \ge 801$ and every $q \in (2^{-1/2}, \sqrt{1 - 400/p}]$, $\Psi_{\mathrm{uncond}}(q, \beta_d(p)) < -0.20 < 0$ (certified closures at $\beta_d(p)$: $34.91\%$ at $p=300$, $62.62\%$ at $p=500$, $81.23\%$ at $p=1000$, and $96.18\%$ at $p=5000$).

### Theorem 2: Full-Hessian Resolvent Upgrade and Double-Locked Single-Band Barrier

- **Part (A) -- Resolvent Gibbs-shell upgrades (zero RS):** Incorporating the full Riemannian Hessian at a typical Gibbs sample via an elementary five-line Gaussian Herbst and Cauchy-interlacing determinant bound strictly raises universal floors across all $p \ge 4$:
  - $p = 4$: $\beta < 1.149159$ ($67.87\%$ of $[\sqrt{\log 2}, \beta_d(4)]$, under both $\mathcal{R}_{\mathrm{LP}}$ and $\mathcal{R}_{\mathrm{KL},2}$, lifting the old bottleneck overlap $q = 0.810001$ to $1.196413$ across all energies). At $\beta = \beta_d(4)$, the harmonized continuous-$(q,u,r)$ Regime-II peak excess on the residual sliver $(0.763802, \sqrt{2/3}]$ is reduced by $22.70\%$, from $+0.0039526$ (at $q_* = 0.780808$) to $+0.0030552$ (at $q_* = 0.776194$).
  - $p = 5$: pairing $f_1^{\mathrm{res}}$ with $\mathcal{R}_{\mathrm{LP}}$ yields $\beta < 1.093637$ ($47.94\%$ of the gap), while pairing with the second Kabatiansky--Levenshtein bound $\mathcal{R}_{\mathrm{KL},2}$ on $q > q_0 = 0.852652$ strictly improves the floor to $\beta < 1.093641$ ($47.94\%$ of the gap, lifting the old bottleneck overlap $q = 0.857841$ to $1.167280$ across all energies).
  - All $p \ge 6$: strict lifts under both $\mathcal{R}_{\mathrm{LP}}$ and $\mathcal{R}_{\mathrm{KL},2}$ (for example, $1.059816 / 1.062124$ at $p=6$, $0.999574 / 1.014765$ at $p=10$, and $0.931001 / 0.971409$ at $p=300$).
- **Part (B) -- Explicit single-band barrier and scientific scope:**
  - **Unconditional `q_CSW` packing-capacity barrier (Lock 2):** At $p = 4$, $\beta = \beta_d(4)$, threshold complexity $\Sigma_4(\sqrt{3}) = \frac{1}{2}\log(3/e) = 0.04930614$ crosses the Chabauty--Shannon--Wyner spherical-code lower bound $R_{\mathrm{CSW}}(2q^2-1) = -\frac{1}{2}\log(1-(2q^2-1)^2)$ at $q_{\mathrm{CSW}} = \sqrt{(1+\sqrt{1-e/3})/2} = 0.80822056$, with contact packing rate $R_{\mathrm{CSW}}(1/3) = 0.05889152$ and strictly positive contact gap $R_{\mathrm{CSW}}(1/3) - \Sigma_4(\sqrt{3}) = \frac{1}{2}\log(3e/8) = +0.00958537$. Consequently, for all $q \in (q_{\mathrm{CSW}}, \sqrt{2/3}]$ and all $u$ with $\Sigma_4(u) \le R_{\mathrm{CSW}}(2q^2-1)$, no moment $m \ge 1$ and no valid packing upper bound can improve upon the single-band first-moment exponent $f_1^{\mathcal{T}}$. Accordingly, no claim is made of closing the residual $48.18\%$ $p = 4$ sliver $(0.763802, \sqrt{2/3}]$ at $\beta_d(4)$.
  - **Planted-multiplicity witness and Subag conditional second-moment caveat (Lock 1):** Around a marginal TAP center $x_{\mathrm{TAP}} \in \mathcal{C}_N(\sqrt{3})$, the explicit fixed-Hessian annealed conditional critical-point complexity at overlap $\rho = q/\sqrt{2/3}$ remains strictly positive across the residual sliver at certified witness overlaps $q \in \{0.764, 0.780, 0.800, 0.810\}$ even conditioned on the entire typical GOE Hessian. Upgrading this annealed witness to a stand-alone quenched lower bound requires conditional second-moment concentration of critical-point counts at high overlap $\rho \in (0.93, 1)$ around a conditioned marginal critical point---whereas Subag proves unconditional second-moment concentration for deep critical points (dominated by orthogonal pairs, Theorem 1 and Corollary 8) and unconditional exponential second-moment matching across all energies (Theorem 3), leaving conditional second-moment concentration at $\rho \in (0.93, 1)$ near marginal threshold energy $E_{\mathrm{th}}(4) = \sqrt{3}$ open.
  - **Shattering notion distinction:** Theorems 1 and 2 address fixed-$q$ and energy-unrestricted critical-point-band shattering (Ben Arous--Jagannath, Kim), which is distinct from general-cluster shattering (El Alaoui--Montanari--Sellke).

### Theorem 3 and Corollary 3B: All-$\alpha$ Negative Moments and Quantitative Contiguity Past $\beta_d(p)$

Using a two-sided energy-and-gradient truncated second moment paired with global convexity of $\log Z_N$ and Borell's Gaussian isoperimetric inequality, we prove for every integer $p \ge 3$ (odd or even):

- **Strict clearance past $\beta_d(p)$ for every $p \ge 3$:** $\beta_{\mathrm{EG}}(p) > \beta_d(p)$ for all $p \ge 3$, including $\beta_{\mathrm{EG}}(3) = 1.16134303 > 1.15470054 = \beta_d(3)$, $\beta_{\mathrm{EG}}(4) = 1.36467194 > 1.29903811$, $\beta_{\mathrm{EG}}(5) = 1.49572894 > 1.37706075$, $\beta_{\mathrm{EG}}(10) = 1.81827349 > 1.51960721$, and the analytic uniform lower bound $\beta_{\mathrm{EG}}(p) > 1.709325 > \sqrt{e} > \beta_d(p)$ for all $p \ge 10$ (from $4\cosh^2(0.4)/1.6 = 2.92179368 > e$, giving $\beta_{\mathrm{EG}}(p) > 1.70932550$).
- **Exact variance parity law:** For all $\beta \in (0, \beta_{\mathrm{EG}}(p))$, $\mathrm{Var}(Z_N^{\mathrm{EG}})/(\mathbb{E} Z_N^{\mathrm{EG}})^2 \asymp N^{-r_p}$ with $r_p = (p-2)/2$ for even $p \ge 4$ and $r_p = p-2$ for odd $p \ge 3$.
- **Sharp all-$\alpha$ negative moments:** For every $\beta \in (0, \beta_{\mathrm{EG}}(p))$ and every fixed $\alpha > 0$, $\mathbb{E}[(Z_N(\beta)/\mathbb{E}[Z_N(\beta)])^{-\alpha}] = 1 + O_{\alpha,p,\beta}(N^{-(p-2)/4}) \to 1$.
- **Quantitative planted-to-null contiguity:** For pure $p$-spin throughout $\beta < \beta_{\mathrm{EG}}(p)$, planted-to-null contiguity holds down to events of planted probability $p_N \ge e^{-c N^{(p-2)/2}}$, strictly improving on $\beta < \beta_{\mathrm{EG}}(p)$ the $e^{-c N^{1/5}}$ contiguity floor of Huang--Mohanty--Rajaraman--Wu (`arXiv:2411.09075v2`, Proposition 7.16, valid for general mixed spherical models across all $\beta < \beta_c(p)$) for every $p \ge 3$ ($2.5\times$ exponent at $p=3$, $5\times$ at $p=4$, $20\times$ at $p=10$).
- **Corollary 3B (full replica-symmetric regime):** For every integer $p \ge 3$, every $\beta \in (0, \beta_c(p))$, and every fixed $\alpha > 0$, $\mathbb{E}[(Z_N(\beta)/\mathbb{E}[Z_N(\beta)])^{-\alpha}] \le C_{\alpha,p,\beta} = O_{\alpha,p,\beta}(1)$.

---

## Repository Layout

```text
.
|-- paper.pdf                                      # Compiled 39-page manuscript (Type 0/1 vector fonts only)
|-- paper/
|   |-- pspin_zero_rs_nonshattering.tex            # Full LaTeX manuscript source
|   |-- refs.bib                                   # 45-entry BibTeX database (pure 7-bit ASCII)
|   |-- pspin_zero_rs_nonshattering.bbl            # Pre-compiled amsalpha bibliography (arXiv-ready)
|   `-- figures/
|       |-- fig1_universal_floors_all_p.pdf        # Figure 1: Theorem 1 & 2 universal floors (all p >= 4)
|       |-- fig2_p4_regime2_and_large_p.pdf        # Figure 2: p=4 Regime-II barrier & large-p closure
|       `-- fig3_contiguity_past_betad.pdf         # Figure 3: Theorem 3 thresholds & variance parity
|-- scripts/
|   |-- certify_zero_rs.py                         # Deterministic numerical & mpmath.iv certification suite
|   |-- generate_figures.py                        # Vector PDF figure generator (Type 42 fonts, 0 Type 3)
|   `-- verify_tables.py                           # End-to-end table, citation, font, and hygiene verifier
|-- data/
|   `-- zero_rs_cert_results.json                  # Certified numerical dataset (214,716 bytes)
|-- README.md
|-- LICENSE
`-- .gitignore
```

---

## Reproducing Numerical Certificates, Figures, and Verification

### Environment

The scripts use standard scientific Python (tested on Python 3.12 with `numpy`, `scipy`, `mpmath`, and `matplotlib`). All paths are resolved relative to the repository root, and `-B -W error` ensures zero bytecode side effects and zero runtime warnings.

### 1. Regenerate Certified Numerical Data

```bash
python -B -W error scripts/certify_zero_rs.py
```

This deterministically regenerates `data/zero_rs_cert_results.json` (`214,716` bytes, `4,433` finite floating-point entries, zero `NaN`/`Inf`, zero assertion violations) with bit-exact SHA-256 digest:

```text
EFFC6C884D74FDA5C63F25E13891E55D1F6CAFCE8F2866332E09CCA9F22636D5
```

### 2. Regenerate Publication Vector Figures

```bash
python -B -W error scripts/generate_figures.py
```

This regenerates all three vector PDF figures under `paper/figures/` using TrueType (Type 42) font embedding and deterministic PDF metadata (`CreationDate: None`, `Author: François Charroin`), checking both raw PDF bytes and every zlib-decompressed stream for zero `/Type3` bitmap fonts.

### 3. Run the End-to-End Verification Suite

```bash
python -B -W error scripts/verify_tables.py
```

This performs a strictly read-only audit verifying all `8` LaTeX tables (`83` rows, `411` cells, `551` numbers) to exact printed rounding precision against `data/zero_rs_cert_results.json`, all `52` headline constants, all `151` outward-rounding invariants, the `45/45` BibTeX/`.bbl` citation bijection, all `103` unique cross-references (`140` labels), zero `/Type3` bitmap fonts across all PDFs, and zero non-ASCII bytes across `.tex`, `.bib`, and `.bbl`.

---

## Compiling the LaTeX Manuscript

A standard TeX Live installation (`pdflatex` and `bibtex`, with `lmodern`, `amsmath`, `amssymb`, `amsthm`, `mathtools`, `bm`, `booktabs`, `array`, `graphicx`, `enumitem`, `microtype`, `xcolor`, and `hyperref`) compiles the manuscript cleanly with zero errors, zero warnings, and zero overfull or underfull boxes.

### Full Build (from `refs.bib`)

```bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error pspin_zero_rs_nonshattering.tex
bibtex pspin_zero_rs_nonshattering
pdflatex -interaction=nonstopmode -halt-on-error pspin_zero_rs_nonshattering.tex
pdflatex -interaction=nonstopmode -halt-on-error pspin_zero_rs_nonshattering.tex
```

### Standalone `pdflatex`-Only Build (Using Pre-Compiled `.bbl`)

```bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error pspin_zero_rs_nonshattering.tex
pdflatex -interaction=nonstopmode -halt-on-error pspin_zero_rs_nonshattering.tex
pdflatex -interaction=nonstopmode -halt-on-error pspin_zero_rs_nonshattering.tex
```

---

## License

This repository is released under the MIT License; see [`LICENSE`](LICENSE) for full terms.
