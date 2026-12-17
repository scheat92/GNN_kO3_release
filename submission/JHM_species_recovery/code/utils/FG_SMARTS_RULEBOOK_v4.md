# Functional Group SMARTS Rulebook

Version: `v0.5 (rulebook_v4)`
Single source of truth: [`utils/fg_profiler.py`](./fg_profiler.py)
Scope: Shared FG profiler used by all v4 benchmarks:
  - `Benchmark/GINE/ImplicitH_{Kekule,delocalized}/{Single,Multi}/v4/`
  - `Benchmark/GNN/ImplicitH_delocalized/{Single,Multi}/v4/`
  - `Benchmark/GAT/ImplicitH_delocalized/{Single,Multi}/v4/`

Supersedes: [`utils/FG_SMARTS_RULEBOOK_v3.md`](./FG_SMARTS_RULEBOOK_v3.md)
(rulebook_v3 / v0.4 — kept for historical reference; do not modify).

> **Cohort-scheme scope note (rulebook_v4).** The FG **detection** dictionary
> (Section 4 — incl. FG30 and the FG14 rename) lives in the shared
> `utils/fg_profiler.py` and is active for **all** benchmarks. The **cohort
> classification** scheme in Section 5 (the `Heteroaromatic` / `Others`
> definitions below) is currently implemented in the **Kekule v4** benchmark
> code (`get_fg_class` in `Benchmark/GINE/ImplicitH_Kekule/{Multi,Single}/v4/
> shap_ig_*.py`). The `ImplicitH_delocalized` benchmark `get_fg_class` copies
> still use the rulebook_v3 cohort scheme; their migration is pending
> (Section 11).

---

## 1. Purpose

This document defines the **deterministic, reproducible** procedure used by
`utils/fg_profiler.py` to:
1. Detect functional groups (FGs) in each molecule by SMARTS matching.
2. Assign each FG type to an ozone-reactivity tier (A–E).
3. Provide a downstream FG cohort labelling (Section 5) used by SHAP/SME
   heatmap analyses to group compounds by their dominant reactive motif.

Design goals:
- **Comprehensive coverage** — all major motifs are captured, including
  non-reactive Tier D groups (they carry structural context).
- **Transparent reactivity classification** — tiers grounded in published
  second-order rate constants with engineering-relevant thresholds.
- **Deterministic** — identical SMILES → identical FG profile and cohort.
- **Auditable** — every rule is chemistry-readable without inspecting code.

---

## 2. Core Principles

1. **Comprehensive detection.** All major FG classes are matched, including
   Tier D (non-reactive). Tier D FGs carry information about
   electron-withdrawing contexts and structural scaffolds.

2. **Reactivity tier classification.** Each FG *type* is assigned a fixed
   tier (A–E) based on literature k_O3. Tiers are type-level properties,
   not instance-level.

3. **Two operating modes.**

   **Detection mode** (default; used by `profile_smiles`):
   - Run each SMARTS independently on the molecule.
   - Record presence (0/1) and raw match count per FG type.
   - Overlapping matches across FG types are allowed.

   **Claiming mode** (non-overlapping instance counts):
   - Apply global priority ordering and atom-claiming rule (Section 6).
   - Each atom is assigned to exactly one FG instance.

4. **Deterministic ordering.** In claiming mode, sort rules (priority, then
   match length, then atom-index tuple) are fixed and version-controlled.

---

## 3. Reactivity Tier Definitions

| Tier | Label | k_O3 (M⁻¹s⁻¹) | Interpretation |
|---|---|---|---|
| A | Extremely reactive  | > 10⁷       | Dominant direct ozone reaction pathway under typical ozonation |
| B | Highly reactive     | 10⁴ – 10⁷   | Significant direct ozone consumption |
| C | Moderately reactive | 10² – 10⁴   | Meaningful transformation at engineering O₃ doses |
| D | Non-reactive        | < 10²       | Negligible direct ozone reaction; structural context only |
| E | Unclassifiable      | structure-dependent | k_O3 varies with substituents, tautomeric state, or protonation |

**Engineering basis for thresholds**: At typical ozone doses (1–10 mg/L,
~2–20 μM) and minutes of contact time, compounds with k < 10² M⁻¹s⁻¹ undergo
negligible direct transformation.

**pH note for Tier B alkylamines (FG05, FG06)**: Unprotonated aliphatic
amines react at k ~10⁶–10⁸ M⁻¹s⁻¹. At environmental pH (~7–8) most are
substantially protonated (pKa ~9–11), giving effective k_obs in the 10⁴–10⁵
range. Tier B assignment assumes neutral-pH conditions; effective reactivity
is pH-sensitive and pKa-dependent.

---

## 4. FG SMARTS Dictionary

**Naming convention (from rulebook_v2 onward):**
FG names follow the abbreviated form used by `utils/fg_profiler.py`:
- `Arylamine_PriSec`  (was `Arylamine_Primary/Secondary`)
- `Arylamine_Tert`    (was `Arylamine_Tertiary`)
- `Alkylamine_PriSec` (was `Alkylamine_Primary/Secondary`)
- `Alkylamine_Tert`   (was `Alkylamine_Tertiary`)

The table below is listed in priority order, matching the dict order in
`utils/fg_profiler.py` (priority is informational; detection mode ignores it).

| FG_ID | FG_Name | SMARTS | Priority | Tier | Notes |
|---|---|---|---:|---|---|
| FG01 | Phenol                           | `[c][OX2H]`                                                                  |  1 | A | Electron-rich aromatic OH; dominant ozone target |
| FG28 | Nitro                            | `[N+](=O)[O-]`                                                               |  2 | D | Placed before arylamines: nitro N has degree 3, 0 H, bonded to arene — overlaps atom-level conditions of FG04 |
| FG02 | Phenoxide                        | `[c][O-]`                                                                    |  3 | A | Deprotonated phenol; more reactive than neutral form |
| FG03 | Arylamine_PriSec                 | `[c][NX3;H1,H2;!$(N-C=O)]`                                                   |  4 | A | Aromatic primary and secondary amines |
| FG04 | Arylamine_Tert                   | `[c][NX3;H0;!$(N-C=O);!$([N+])]`                                             |  5 | A | `!$([N+])` excludes nitro N |
| FG05 | Alkylamine_PriSec                | `[NX3;H1,H2;!$(N-C=O);!$([N]-[a])]`                                          |  6 | B* | *pH-sensitive (Section 3) |
| FG06 | Alkylamine_Tert                  | `[NX3;H0;!$(N-C=O);!$([N]-[a]);!$([N+])]`                                    |  7 | B* | `!$([N+])` excludes nitro-like N; pH-sensitive |
| FG23 | Indole_like                      | `[n;r5]1ccc2ccccc12`                                                         |  8 | A | Pyrrole-type N in 5MR fused to benzene; covers NH-indole and N-substituted |
| FG13 | Thiol                            | `[#16X2H]`                                                                   |  9 | A | Priority moved before FG12 (v0.2 had thiol claimed as thioether) |
| FG12 | Thioether_Sulfide                | `[#16X2;!a;!$([#16](=O)=O)]`                                                 | 10 | B | Aliphatic sulfide; electron donor. `!a` excludes aromatic ring S (thiophene-type → FG08); excludes sulfone |
| FG15 | Alkene                           | `[CX3]=[CX3]`                                                                | 11 | B | Classical ozone electrophilic addition target |
| FG24 | Furan_like                       | `o1cccc1`                                                                    | 12 | B | Furan ring; highly ozone-reactive among heteroaromatics |
| FG30 | Pyrrole_like                     | `[nH;r5;+0]`                                                                 | 13 | B | **New in rulebook_v4 (in profiler since v0.4).** Neutral pyrrole-type NH in a 5MR; catches pyrrole rings not captured by FG24 (furan) or FG23 (indole) |
| FG25 | Aryl_Alkoxy                      | `[c][OD2][#6;!$(C=O)]`                                                       | 14 | B | Anisole / aryl ether type; alkoxy EDG moderately activates ring |
| FG27 | Amide                            | `[CX3](=[OX1])[NX3]`                                                         | 15 | D | Amide N excluded from amine FGs by `!$(N-C=O)` in FG03–FG07 |
| FG29 | Carboxylic_Acid_Neutral          | `[CX3](=O)[OX2H1]`                                                           | 16 | D | Must precede FG17 (Carbonyl_Generic) |
| FG18 | Carboxylate                      | `[CX3](=O)[O-]`                                                              | 17 | D | Anionic carboxyl |
| FG17 | Carbonyl_Generic                 | `[CX3]=[OX1]`                                                                | 18 | D | Ketone/aldehyde fallback not matched by FG27, FG29, FG18 |
| FG19 | Alcohol_Aliphatic                | `[CX4][OX2H]`                                                                | 19 | D | Aliphatic OH; non-reactive |
| FG20 | Ether                            | `[OD2]([#6])[#6]`                                                            | 20 | D | Aliphatic ether; aryl ethers claimed by FG25 |
| FG21 | Halogenated_C                    | `[#6][F,Cl,Br,I]`                                                            | 21 | D | Halogen substituent; ring-deactivation context |
| FG11 | Electrodeficient_HetAryl_N       | `[nH0;+0;$([n]1cccc1),$([n]1ccccc1),$([n]1ncccc1),$([n]1ccncc1)]`            | 22 | D | Pyridine/diazine-like N; π-deficient, low intrinsic ozone reactivity |
| FG08 | 5MR_Thiazole_like                | `[c,n,s;!$([#6]=[OX1])]1[n,s,o,c;!$([#6]=[OX1])][c,n,s,o;!$([#6]=[OX1])][c,n,s,o;!$([#6]=[OX1])][s,n,o,c;!$([#6]=[OX1])]1` | 23 | E | Broad 5MR heteroaromatic fallback (thiazole, thiophene, oxazole, pyrazole, triazole, …). v0.5: each position excludes a **ring carbonyl** so oxo-5MR (cyclic carbonate/lactone, e.g. vinylene carbonate) → `Others`; exocyclic carbonyls (carboxamide) unaffected |
| FG09 | 5MR_Imidazole_like               | `n1c[nH0]cc1`                                                                | 24 | E | 5MR with N–C–N motif (imidazole, benzimidazole, purine imidazole) |
| FG10 | 5MR_Oxazole_like                 | `o1cncc1`                                                                    | 25 | E | Oxazole topology (O at 1, N at 3); isoxazole would be `o1nccc1` |
| FG07 | Aniline_like_fallback            | `[NX3;!$(N-C=O);!$([N+])]`                                                   | 26 | E | Safety net for unusual-connectivity N |
| FG14 | HetAryl_N_fallback               | `[n;!$(n~[#6]=[OX1])]`                                                       | 27 | E | **Renamed in v0.4; charge/H-agnostic + lactam-excluded in v0.5.** Any aromatic ring N regardless of protonation/charge (pyridine, pyridinium `[nH+]`, N-anion `[n-]`, pyrrole NH) **but excluding lactam N** bonded to a ring C=O (uracil/thymine/pyridone → `Others`). Aliphatic N unaffected |
| FG31 | 6MR_Pyranone_like                | `[#8,#16;a;r6;!$([#8,#16]~[#6]=[OX1])]`                                      | 28 | E | **New in rulebook_v4.** 6-membered aromatic O/S ring **not bonded to a ring carbonyl**: keeps pyrylium/thiopyrylium and γ-pyrones (chromone, flavone); excludes α-pyrone/coumarin lactones (→ `Others`). FG24 covers only 5-membered O |
| FG26 | Polycyclic_Aromatic              | `c1ccc2ccccc2c1`                                                             | 29 | C | Fused 6-6 aromatic (naphthalene core or larger). Carbocyclic — **not** a heteroaromatic |
| FG16 | Aromatic_C_fallback              | `[c]`                                                                        | 30 | D | Generic aromatic C; bare benzene is not "activated" |
| FG22 | OTHER                            | (rule-assigned)                                                              | 999 | — | Atoms unclaimed after all SMARTS (claiming mode only; not in `FG_DICT`) |

### 4.1 Special Handling Notes

**Nitro vs. arylamine conflict (FG28 vs. FG04/FG06).**
Nitro N (degree 3, 0 H, bonded to arene) satisfies the atom-level conditions
of FG04. FG28 is placed at priority 2 so nitro atoms are claimed before FG04
fires. As a defensive guard, `!$([N+])` is also present in FG04, FG06, FG07.

**Thiol/Thioether priority inversion.**
`[#16X2H]` (thiol) is a subset of `[#16X2;!$([#16](=O)=O)]` (thioether),
so FG13 (Thiol) is given priority 9 — earlier than FG12 (Thioether) at
priority 10.

**FG30 Pyrrole_like (new).**
`[nH;r5;+0]` matches a neutral pyrrole-type NH in any 5-membered ring.
This covers bare pyrrole (and pyrrole-containing rings) that are not caught
by FG23 (fused indole) or FG24 (furan). Tier B. Note FG08 (broad 5MR) also
matches most of these rings in detection mode; both fire independently.

**FG14 rename (was ElectronRich_HetAryl_N_fallback).**
`[nH0;+0]` is a catch-all for any neutral non-H aromatic nitrogen not picked
up by a more specific entry. It matches **both** electron-rich and
electron-deficient aromatic N (e.g. fused pyridine/pyrimidine N from
quinoline, quinazoline, purine). The "ElectronRich" qualifier was removed
because it mischaracterised the electron-deficient members.

**FG09 / FG10 SMARTS verification.**
- FG09 `n1c[nH0]cc1` matches the N–C–N–C–C ring; `n` matches N1 (including
  NH-form), `[nH0]` matches the imine-type N3.
- FG10 `o1cncc1` reads O–C–N–C–C (oxazole, 1,3-positions). Isoxazole
  (1,2-positions) would be `o1nccc1`.

**FG26 (Polycyclic_Aromatic) in claiming mode.**
The 10-atom naphthalene SMARTS is rejected if any ring atom is already
claimed (e.g., by an FG01 phenol on naphthalen-1-ol). **Detection mode is
recommended for polycyclic flagging** — it correctly fires independently
of substitution.

**FG11 / FG14 coverage.**
FG11 covers pyridine and three diazine patterns explicitly; fused heteroaryl
N (quinoline, isoquinoline, quinazoline, purine pyrimidine ring) falls to
FG14 (Tier E). Both are aromatic heterocycles and (rulebook_v4) members of
the `Heteroaromatic` cohort (Section 5).

---

## 5. Cohort Classification (for SHAP / SME analyses)

Beyond per-FG counts, downstream interpretability scripts (e.g.,
`fg_aromatic_composition_*.py`, `shap_heatmap_FG_*.py`) assign each
compound to **one** ozone-reactivity cohort using priority-based exclusive
classification. A compound belongs to the highest-priority cohort whose
member-FG it contains.

> **rulebook_v4 cohort changes (vs rulebook_v3):**
> 1. `Electron-rich Heteroaromatic` → renamed **`Heteroaromatic`**. The
>    members are electronically heterogeneous (π-excessive furan/pyrrole,
>    π-deficient pyridine-type N), so the "electron-rich" qualifier was
>    dropped.
> 2. Membership = **all aromatic heterocycle FGs** `{8, 9, 10, 11, 14, 24,
>    30, 31}` — adds S/O-containing 5MR rings (FG08 thiazole/thiophene-like,
>    FG10 oxazole-like), pyridine-type N (FG11), and 6MR aromatic O/S rings
>    (FG31 pyranone/pyrylium-like) that previously fell to `Others`.
>    **Non-aromatic** heterocycles are excluded automatically: all member
>    SMARTS use lowercase aromatic atoms.
> 3. **FG12 Thioether_Sulfide gained `!a`** so aromatic ring sulfur
>    (thiophene/thiazole/…) is no longer captured as an aliphatic sulfide.
>    Such S-heteroaromatics were being diverted to the `Aliphatic S` cohort;
>    they now reach `Heteroaromatic` via FG08.
> 4. **FG26 (Polycyclic_Aromatic)** removed from the cohort — it is a
>    carbocyclic PAH, not a heteroaromatic — and now lands in `Others`.
> 5. `Non-reactive` → renamed **`Others`**.

### 5.1 Cohort priority and member FGs

| Priority | Cohort Label                  | Member FG_IDs           | Notes |
|---:|---|---|---|
| 1 | `Phenol + Arylamine`            | {1 or 2} ∩ {3, 4, 23}   | Mixed-motif edge case; n=1 in dataset2_v3 → excluded from heatmap |
| 2 | `Phenol/Phenoxide`              | {1, 2}                  | Tier A; dominant ozone target |
| 3 | `Arylamine`                     | {3, 4, 23}              | Tier A; includes indole-like |
| 4 | `Alkylamine`                    | {5, 6}                  | Tier B (pH-sensitive) |
| 5 | `Aryl Ether`                    | {25}                    | Tier B; alkoxy EDG-activated aromatic |
| 6 | `Aliphatic S`                   | {12, 13}                | Tier A (Thiol) and Tier B (Thioether) |
| 7 | `Alkene`                        | {15}                    | Tier B; classical [3+2] cycloaddition target |
| 8 | `Heteroaromatic`                | {8, 9, 10, 11, 14, 24, 30, 31} | **Genuine aromatic heterocycles**: 5MR (furan, pyrrole, thiophene/thiazole, oxazole, azoles), 6MR N (pyridine/diazine/triazine, fused hetaryl N; any protonation state), 6MR O/S (pyrylium, γ-pyrones; FG31). **Excludes** non-aromatic heterocycles and oxo-pseudoaromatic cyclic diamides/lactones (uracil/thymine/pyridone/coumarin → `Others`) — see FG14/FG31 notes. Heteroaromatics that also bear a ring C=O but have another genuine aromatic ring stay here (caffeine, flumequine) |
| 9 | `Others`                        | none of the above       | Carbonyl, halogenated, deactivated aromatic, **polycyclic aromatic (FG26)**, and all Tier D/E-only compounds |

### 5.2 Assignment rule

```text
for cohort in priority order (1 → 8):
    if any member FG of `cohort` is detected (count ≥ 1) in the molecule:
        assign compound to `cohort`
        break
else:
    assign compound to "Others"
```

Implementation note: in `get_fg_class`, the `Heteroaromatic` test
(`has_eh`) requires a member FG in `all_det` **and** the absence of any
higher-priority reactive FG (`HIGHER_THAN_EH = {1,2,3,4,5,6,12,13,23,25}`),
so a phenol-bearing thiazole is still classified as `Phenol/Phenoxide`.

### 5.3 Sanity checks (enforced in `fg_aromatic_composition_*.py`)

After cohort assignment, the fraction of aromatic-containing molecules
(`atom.IsAromatic() == True` for ≥ 1 heavy atom) must satisfy:

| Cohort                          | Expected `Frac_Aromatic` |
|---|---|
| Phenol/Phenoxide                | ≈ 1.0  (phenols are aromatic by definition) |
| Arylamine                       | 1.0    (arylamines bear an aromatic ring) |
| Heteroaromatic                  | 1.0    (members are aromatic heterocycles by construction) |

Any deviation raises an error during composition analysis.

---

## 6. Priority and Overlap Resolution (Claiming Mode Only)

### 6.1 Matching phase
- Run `GetSubstructMatches` for all FG SMARTS except FG22 (OTHER).
- Collect all raw matches as atom-index tuples.

### 6.2 Deterministic sort order
Sort all candidate matches by:
1. `Priority` ascending  (lower number = higher priority)
2. `len(match_atoms)` descending
3. `match_atoms` tuple lexicographically ascending

### 6.3 Claiming rule
For each sorted candidate match:
- If **none** of its atoms are already claimed → accept; claim all atoms.
- If **any** atom is already claimed → reject (no partial assignment).

### 6.4 OTHER assignment
After all SMARTS are processed, collect all unclaimed atoms into one OTHER
record (FG22).

---

## 7. Output Records

Each detected FG instance is stored as:

| Field         | Description |
|---|---|
| `fg_id`       | Integer key in `FG_DICT` (e.g., `1` for Phenol) |
| `fg_name`     | e.g., `Phenol`, `Arylamine_PriSec` |
| `tier`        | `A`, `B`, `C`, `D`, or `E` |
| `n_instances` | Raw match count (detection mode) or non-overlapping count (claiming mode) |
| `atom_indices`| Sorted tuple of matched atom indices per instance |

**Molecule-level profile fields** (returned by `profile_smiles`):

| Field            | Description |
|---|---|
| `fg_counts`      | `{fg_id: int}` raw match count per FG type |
| `detected_fg_ids`| Sorted list of FG_IDs with count ≥ 1 |
| `reactive_fg_ids`| Subset of `detected_fg_ids` with Tier A, B, or C |
| `tier_counts`    | `{"A": int, ..., "E": int}` summed match counts per tier |
| `error`          | Present only if RDKit could not parse the SMILES |

The helper `build_fg_wide_df` emits a per-compound wide table with one
column per FG (named `FG{id:02d}_{name}`) plus tier-count columns.

---

## 8. Cross-References to v4 Model Features

The rulebook governs FG detection only. Two adjacent feature families used
by v4 models depend on overlapping SMARTS classification logic and are
listed here for reference; their definitions live in
`Benchmark/.../mol_features_*_v4.py`.

### 8.1 Tabular features (Multi-modal v4 only, `TAB_DIM = 9`)

`TABULAR_FEATURE_NAMES_V23` in v4 mol_features:

| # | Name | Source |
|---:|---|---|
| 0 | `TPSA`                    | OpenBabel `pmol.calcdesc("TPSA")` |
| 1 | `n_aliphatic_CC`          | non-aromatic C=C bond count (OpenBabel) |
| 2 | `n_aromatic_rings`        | SSSR aromatic ring count (OpenBabel) |
| 3 | `n_nitrogen`              | Σ N atoms (OpenBabel) |
| 4 | `HOMO_eV`                 | pre-computed QM (pkl) |
| 5 | `net_hammett_sigma`       | Σ σ_para over all aromatic substituents (RDKit, `_classify_substituent`) |
| 6 | `global_max_fukui`        | max Fukui f⁻ over heavy atoms (pkl) |
| 7 | `reactive_site_sigma_op`  | Σ σ_para at ortho+para of most reactive ring atom |
| 8 | `most_neg_charge`         | min Gasteiger partial charge among heavy atoms |

The Hammett-σ-based tabular features (5, 7) share the substituent
classifier `_classify_substituent` and the `_SIGMA_PARA` / `_SIGMA_META`
tables with the OMP node features below.

### 8.2 OMP Hammett-σ node features (v4_29+, `NODE_DIM = 19`)

The last three columns of the atom feature matrix:

| Index | Name          | Definition |
|---:|---|---|
| 16 | `ortho_sigma` | Σ σ_para over substituents at ring positions ortho to the atom (sum of i±1 ring positions, summed across all 6-membered aromatic rings containing the atom) |
| 17 | `meta_sigma`  | Σ σ_meta over substituents at meta positions (i±2) |
| 18 | `para_sigma`  | Σ σ_para over the substituent at para (i+3) |

Non-aromatic-ring atoms get `[0, 0, 0]`. Reference: Hansch, Leo & Taft,
*Chem. Rev.* 1991, 91, 165. v4_30 corrects literature σ_para values
relative to v4_23.

### 8.3 Single vs. Multi v4 architecture summary

| Property                      | Single v4 | Multi v4 |
|---|---|---|
| Tabular descriptors           | none      | 9 (Section 8.1) |
| OMP node features (indices 16–18) | ✓     | ✓ |
| Model `fc1` input             | `2 × conv2_dim`         | `2 × conv2_dim + 9` |
| Artifacts                     | `fold_models/`, `fold_norms/`, `fold_meta/` | + `fold_scalers/` for tabular |
| Compatible architectures      | GINE, GNN (EdgeConv), GAT (GATv2) | same |

FG profiling, cohort classification, and SHAP/SME pipelines operate on the
graph identically for both — only the model head and feature pipeline
differ.

---

## 9. Quality Control Checklist

For each dataset build, report:

- **FG coverage**: % molecules with ≥ 1 Tier A/B/C FG detected.
- **FG type distribution**: instance count per FG_ID across the dataset.
- **Reactivity cohort histogram** (Section 5): distribution of compounds
  across the 8 cohorts (plus `Others`).
- **Tier E fraction**: % of FG instances assigned to Tier E.
- **Top-10 FG co-occurrence pairs**.
- **OTHER fraction** (claiming mode only): % atoms assigned to FG22.

Sanity checks (claiming mode only):
- No atom belongs to more than 1 accepted FG instance.
- Every atom belongs to exactly 1 FG or to OTHER.
- FG assignment is deterministic: same SMILES input → same output hash.

---

## 10. Known Limitations (v0.5)

- **FG08 breadth** — `5MR_Thiazole_like` is a broad 5MR fallback (Tier E),
  not a specific class; adding it to the `Heteroaromatic` cohort pulls in
  all 5MR aromatic heterocycles (thiophene, pyrazole, triazole, …), which
  is intentional for the cohort but blunt for per-class analysis.
- **Mixed reactivity within `Heteroaromatic`** — the cohort is a structural
  grouping, not a reactivity tier: it spans Tier B (furan, pyrrole),
  Tier D (pyridine, FG11) and Tier E (FG08/09/10/14). Interpret cohort-level
  SHAP accordingly.
- **FG26 in claiming mode** — polycyclic aromatic match is rejected if any
  ring atom is pre-claimed. Use detection mode.
- **Alkylamine pH-sensitivity** — Tier B for FG05/FG06 assumes neutral pH.
- **Enol ethers / enamines** — not explicitly captured; alkenic C may be
  claimed by FG15 but the O/N activation is not encoded.
- **Sulfonamide, sulfoxide, sulfone, guanidinium** — not in dictionary.
- **Additive ring activation** — dimethylbenzene is ~2–5× more activated
  than methylbenzene, but discrete FG counts cannot distinguish this.
  Partially captured by tabular feature `net_hammett_sigma`.
- **Cohort `Phenol + Arylamine`** — n = 1 in dataset2_v3, excluded from
  heatmap to avoid singleton column.
- **Delocalized cohort migration pending** — see Section 11.

---

## 11. Planned Revisions (v0.6 candidates)

- **Propagate the rulebook_v4 cohort scheme** (`Heteroaromatic` membership +
  `Others` rename) to the `ImplicitH_delocalized` and GNN/GAT benchmark
  `get_fg_class` copies; bump `RULEBOOK_VERSION` in `fg_profiler.py` to
  `v0.5-rulebook_v4` once unified, and regenerate SHAP xlsx + figures.
- Add explicit fused heteroaryl N entries: quinoline, isoquinoline,
  quinazoline, purine (currently fall to FG14).
- Add `Enol_Ether` and `Enamine` (Tier A/B).
- Add `Sulfonamide`, `Sulfoxide`, `Sulfone` (Tier D).
- Split FG08 into specific 5MR subtypes (thiazole, thiophene, oxadiazole,
  triazole, tetrazole).
- Add pH-adjusted effective tier annotation for FG05/FG06 using pKa.
- Promote `_SIGMA_PARA` / `_SIGMA_META` / `_classify_substituent` from
  per-model `mol_features_*_v4.py` into a shared module so the rulebook
  governs both FG SMARTS and σ tables.

---

## 12. Changelog

| Version | Label | Key Changes |
|---|---|---|
| v0.1 | —             | Initial draft. |
| v0.2 | rulebook_v1   | Heterocyclic handling (FG08–FG11); node/edge feature spec; model-integration spec. |
| v0.3 | rulebook_v2   | Scope shifted to FG counting and reactivity profiling. New FGs: FG23 Indole_like, FG24 Furan_like, FG25 Aryl_Alkoxy, FG26 Polycyclic_Aromatic, FG27 Amide, FG28 Nitro, FG29 Carboxylic_Acid_Neutral. Bug fixes: thiol/thioether priority inversion (FG13 9, FG12 10); `!$([N+])` added to FG04/FG06/FG07; FG16 renamed `Activated_Aromatic_C` → `Aromatic_C_fallback`. Added tier system A–E and pH note. |
| v0.4 | rulebook_v3   | **Owner moved** from `Multimodal/v4_13_multi_graph/` to `utils/`. **Scope broadened** to all v4 benchmarks. **FG names synced** to profiler abbreviations. **New Section 5** (Cohort Classification). **New Section 8** (Cross-References). Profiler additionally introduced **FG30 Pyrrole_like** (Tier B) and **renamed FG14** `ElectronRich_HetAryl_N_fallback` → `HetAryl_N_fallback` (documented here in v0.5). |
| v0.5 | rulebook_v4   | **Cohort scheme overhaul + S/O-heteroaromatic coverage fix.** `Electron-rich Heteroaromatic` → **`Heteroaromatic`**; membership expanded to all aromatic heterocycles `{8, 9, 10, 11, 14, 24, 30, 31}` (adds FG08/FG10/FG11, FG30, FG31; non-aromatic heterocycles excluded by construction). **FG26 Polycyclic_Aromatic removed** → reassigned to `Others`. `Non-reactive` → **`Others`**. **Detection SMARTS changes** (`utils/fg_profiler.py`, `RULEBOOK_VERSION = v0.5-rulebook_v4`): (a) **FG12 Thioether_Sulfide** gained `!a` so aromatic ring S (thiophene/thiazole/benzothiophene) is no longer mis-detected as aliphatic sulfide — these now reach `Heteroaromatic` instead of `Aliphatic S`; (b) **FG31 6MR_Pyranone_like** (`[#8,#16;a;r6]`, Tier E) added for 6-membered aromatic O/S rings (pyranone/chromone/coumarin/flavone/pyrylium) that previously had no FG; (c) **FG14 HetAryl_N_fallback** relaxed `[nH0;+0]` → `[n;!$(n~[#6]=[OX1])]` (charge/H-agnostic but lactam-N excluded): charged aromatic N (pyridinium, N-anions) is now `Heteroaromatic` consistently across protonation states, while oxo-pseudoaromatic cyclic diamides (uracil/thymine/pyridone) are kept in `Others` (contested aromaticity; C=C-driven ozone reactivity). FG31 and FG08 given the analogous ring-carbonyl exclusion (FG31 keeps pyrylium/γ-pyrones, drops α-pyrone/coumarin; FG08 drops oxo-5MR such as vinylene carbonate). Genuine heteroaromatics bearing a ring C=O are retained via their other rings (caffeine via imidazole, flumequine via quinolone N); exocyclic carbonyls (carboxamide etc.) are unaffected. Section 4 also reflects **FG30** and the **FG14 rename**. **Cohort membership implemented in the Kekule v4 benchmarks**; delocalized/GNN/GAT migration pending (Section 11). |

---

*If implementation diverges from this rulebook, update this file first and
bump the version.*
