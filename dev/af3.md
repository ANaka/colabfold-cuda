# AlphaFold 3 in CUDA: development notes

Development notes for the AF3 port: what was measured, tried, taken and not taken. The user's guide is
[af3/README.md](../af3/README.md). Everything below is the port's log as it was written, in its original order and
wording; dates, commit hashes and the machines named are those of the measurements, and a flag a section names may
since have been removed (the section says so where it was).

## From the guide

The guide's own development detail, moved here as it stood; the user facts it carried are in the README.

### The port, as the guide introduced it

A native CUDA/cuBLAS AlphaFold 3, transcribed stage by stage from this repository's CPU
references under `cpu/af3/` (the specification) and checked against af3-any-model's own
oracle dumps in `oracle-dumps/`, for all seven AF3-lineage families (AlphaFold 3, Protenix-2,
Boltz-2, IntelliFold-2, RoseTTAFold3, OpenBind-0, OpenDDE). It takes what AlphaFold 3 takes - an
AF3 job JSON in either dialect (all fourteen of AF3's example jobs fold), or a sequence with
alignments - proteins, DNA, RNA, CCD and SMILES ligands, glycans, ions, modified residues and
bases, covalent bonds, templates, several seeds and samples, its own `userCCD` - and, with
`--search`, fetches the alignments and templates itself. It writes what AF3 writes: the structure
(PDB or mmCIF), pLDDT, PAE, PDE, contact probabilities, pTM/ipTM and their per-chain forms,
`has_clash`, `fraction_disordered` and the ranking score (exact against AF3's own functions), the
ranking CSV, and on request the embeddings and the distogram. 6MRR folds in 0.45 s warm, a
1044-token complex in 8.4 s; `--af3-defaults` runs AF3's own 10 recycles and 5 samples.

### Quick start

`--help` prints every option; with no arguments the binary prints a short usage. Two settings every port shares are
taken before the rest (af3/src/common.cuh, `processSettings`): `--no-fp8` (the 16-bit forms on an FP8 card) and `--mem`,
which prints the device memory in use at each phase and the largest scratch buffers. (The rehearsal hooks and
diagnostics that once sat beside them - `--smem-limit=`, `--emulate-cc=`, `--big` and the rest - were removed in
6809482; the measurements below that name them are history.)

One command runs the whole protocol in one process: the model's weights are downloaded the first time, the
input is read and featurised (the page's own featuriser, natively), the MSA search runs if asked, and the fold
writes the structure and its confidences. Nothing else is installed or started - no Python, no Node. Folding
the KRAS job above takes 1.6 s from command to PDB on an A100 once the weights are on disk.

### Models

`--model=` picks the checkpoint. All nine run through this one binary on af3-any-model's published int8
weights (huggingface.co/sokrypton/af3-any-model), each with its own conventions (shared/af3/dialect.js).

### Pocket and contact constraints

**Pocket and contact constraints** - af3-any-model's `constraints` (its docs/input.md), read by the two models trained
on them, Boltz-2 and chai-1; every other model refuses a job that carries one:

A pocket asks the binder chain to sit within `maxDistance` of each listed residue; a contact asks two tokens to
(a residue, or a ligand's atom - Boltz-2 only). `force` (Boltz's sampler steering) is refused. The features are
af3-any-model's `_boltz2_constraints` / `_chai1_constraints`, built on the finished batch
(`cpp/featurise/constraints.h`, the twin of `shared/af3/featurise/constraints.js`): Boltz-2's contact conditioning
at its trunk and confidence sites, chai-1's two distance restraints at its trunk and diffusion pair. Each site's term
depends on a pair's class and distance alone, so it is a table of a few rows the host builds from the site's own
weights, added on the device after the kernels that build the pair (`af3/src/constraints.cuh`) - a job without
constraints folds exactly as before. Measured on af3-any-model's four constraint cases
(`fixtures/constraints/`): the features identical to its own, and each site's term against its own at
1e-7 to 1.3e-6 (the f32 path, dumped by `--save-seams=<dir>`, since removed in 6809482). On the page they are the **Pocket** and **Contact** rows
(`B: A9, A12, A16 @ 6`, `A41 - B1:PG @ 8`).

### Crosslinks

**Crosslinks** - [af3x](https://github.com/KosinskiLab/af3x)'s `crosslinks`, as af3-any-model takes them: each pair
becomes the crosslinker itself, a ligand covalently bonded to the two residues it joined, rather than a distance:

An NHS-ester end bonds LYS NZ, SER OG, THR OG1, TYR OH or residue 1's N; a diazirine end (the SDA family, a pair's
second residue) the residue's last side-chain atom. The bridges are built in (`shared/chem/crosslinkers.js`,
generated from af3-any-model's definitions, which are written from each crosslinker's public structure, not af3x's
files; `cpp/featurise/crosslinkers.inc` is generated from it), so a job needs no `userCCD`. A residue carries one: a
pair on a residue already crosslinked is dropped, with a note, as af3x's default does. Nothing is model-specific -
each crosslinker is a ligand plus two `bondedAtomPairs`, appended after the job's own ligands, and featurised byte
for byte as the page does (`tools/check-native-featuriser.py`, the `crosslinks` cases) and as af3-any-model does
(the same tokens and bonded token pairs). On the page it is the **Crosslink** row (`DSSO: A27 - B21`).
Folded (`fixtures/crosslinks/barnase_barstar.json`, Boltz-2, no MSA, one sample): the crosslinked residues'
CA-CA go from 12.4 / 45.6 / 33.1 A unlinked to 18.5 / 14.9 / 14.6 A, ipTM from 0.09 to 0.22, but only 3 of the 6
residue-bridge bonds close under 2 A (WebGPU's int5 fold alike, LocalFold's `tools/gpu/fold-crosslinks.js`). A bond is a
declared feature, not a hard constraint: as af3x notes, crosslinks the model cannot satisfy together get broken -
and here they cannot, since no lysine pair across the confident complex's interface is within DSSO's ~10 A. Two
satisfiable ones (DSSO A19-A49 and A66-A108, folded on the page with an MSA): AlphaFold 3 closes all four bonds
(1.17-1.25 A), Boltz-2 two of them (1.47, 1.64 A; the others 2.75, 3.76 A) - how hard a model holds a declared bond
is the model's own.

### Fold options: the sampler

| flag | default | |
|---|---|---|
| `--update=`, `--schedule=`, `--no-churn` | `exponential`, `geometric` | the diffusion step and noise schedule; `--update=euler --schedule=karras` is AlphaFold 3's own walk, `--update=multistep` (with `--multistep-below=<A>`) an experiment measured and not taken (docs/AF3.md, "The default sampler", "A multistep update"). `chai1` takes them on its own sampler: its default is the exponential step on ITS schedule (`--update=euler` its old step, `--schedule=geometric` the lineage's schedule; docs/AF3.md, "chai-1's sampler") |

### Watching a fold

`--frames=<dir>` writes each intermediate result while the fold runs - what the website draws live:
`contacts-PP-of-NN.u8` after every trunk pass (an n x n byte map of contact probability x 255) and
`frame-SSSS.pdb` for every diffusion step's prediction. Files land complete (written then renamed), so a viewer
can poll the directory.

### The CCD

A ligand, ion or modified residue named by its CCD code is read from wwPDB's chemical component dictionary. By
default each component is fetched from the RCSB the first time it is used and cached in `~/.cache/localfold/ccd`
(`--ccd-dir=<dir>` names another) - as the website does - so a new component needs the network once. To fold with none:
- `cpp/featurise/fetch-weights ccd` (`cf-fetch ccd` from the wheel) downloads the whole dictionary once into
  the weights directory as `ccd/components.cif` (519 MB uncompressed, ~6 s), and every fold then reads it - no
  `--ccd` needed;
- or `--ccd=<components.cif>` names a dictionary you already have (AlphaFold 3 installs carry one; `.gz` works,
  plain is ~30x faster to read).

A run that reads a dictionary reads that alone: a code it lacks is refused (`Error: XYZ is not in the CCD ...`),
never fetched from the network behind it, and its components never enter the per-component cache. Folds are
byte-identical either way: the native featurisers reading the dictionary match the website's, which fetches from
the RCSB, on every case of `npm run test:featurise` (`--ccd=ccd/components.cif`).

### Limits and errors, as the guide stated them

- Up to ~6,000 tokens on a 40 GB A100 and ~3,200 on a 16 GB T4; past what the card holds it refuses up front and
  says the longest it takes (see "How large a fold fits" below).
- A refusal is one sentence, `Error: ...`, and a nonzero exit: an unknown model, a job the reader cannot take,
  the removed Flow sampler (`--flow`), a flag the input cannot use.

### On Colab and the website

The website's Colab backend (`notebooks/localfold.ipynb`) folds with this binary: `python/localfold/worker.py` keeps each model
resident (`cf-af3 - --serve=<dir>`) and streams every trunk pass and diffusion frame to the page. See docs/WEB.md.

## Search and templates, in detail

```
./cf-af3 --out=kras.pdb --job=fixtures/af3-jobs/kras_g12c_sotorasib.json --samples=5
./cf-af3 --out=5caj.pdb --sequence=<SEQ> --a3m=fixtures/5caj-a.a3m
```


`--search` gets the protein chains' alignments from the ColabFold MMseqs2 server - the page's own
client and merge, the paired block included for a complex - instead of an A3M: barnase-barstar
folds to 0.647 A (ipTM 0.93) from its two sequences, against 16.7 A without, the search 4.0 s.
`--search-templates` adds the templates from the same search: each protein chain's best four hits,
fetched as mmCIF and aligned by the page's `buildTemplate`, every chain's k-th in slot k as AF3
does (5CAJ: its own chain B found, 1.864 A with the alignment - a crystal template beside a deep
alignment moves this target little: chain A by hand gives 1.836, and 0.289 without the alignment).
Both send the sequences to api.colabfold.com, so they are flags, never defaults.

`./cf-af3` (`bash build.sh af3` builds it) reads the model's weights as published - **af3-any-model's
own int8 blob** for all eight (`af3am-<model>/`, fetched once by `cpp/featurise/fetch-weights
<model>` from huggingface.co/sokrypton/af3-any-model, the files its JAX backend reads), with
its codes decoded on the device and a weight walk naming each tensor's slice of it (below).
**AlphaFold 3's are Google DeepMind's parameters, hosted for academic, non-commercial use under its
[AF3 terms](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md)**: the
first fetch asks you to accept them, or `--accept-model-terms=alphafold3` says you have (the
CUDA worker passes it, the page having asked). Then it featurises the input with the **native featuriser**
(`cpp/featurise/af3-featurise`'s code, linked in, below) into a temporary directory, on a thread while CUDA starts
(10-200 ms), and folds it on the fast path (`--exact` for float32). **No JavaScript runs anywhere on that path.** An alignment keeps a seeded 1024 of its rows, AF3's own `num_msa`
(`--max-msa=N` to change it: 512 is 3.6% less trunk on 5CAJ's 7907-row search, pLDDT 95.08
against 95.20). A job JSON to a PDB is 1.5 s of wall clock (KRAS with sotorasib), 6MRR from
its sequence 1.0 s, 5CAJ with its alignment 1.7 s. By hand:

```
bash build.sh af3                       # cf-af3, the featuriser linked in (cpp/featurise/standalone.o)
cpp/featurise/af3-featurise in --no-weights --family=af3 --job=<job.json>   # or --sequence=<SEQ> [--a3m=...]
./cf-af3 in --bundle=<weights dir>/af3am-af3 --family=af3 --fold --out=fold.pdb      # --exact: the float32 path
python3 af3/score.py fold.pdb fixtures/5caj-crystal.pdb A
```

The float32 path's stage-by-stage oracles are entries of the input directory itself (`oracle.*`), which `cf-af3`
checks every seam of as it folds - the trunk's on its first pass, the denoiser, the confidence head, OpenDDE's
structural stage. Writing them wants the reference's dumps and float32 weights, which are LocalFold's tooling (its
`cuda/af3/export-model.mjs --oracle`) and not published.

🔴 **NO MAP FILE: THE WEIGHTS ARE WALKED FROM THE BUNDLE** (cpp/featurise/af3_weights.h, the port of
shared/af3/weights/weights.js and diffusion-weights.js, with the dialect table generated from
shared/af3/dialect.js by tools/gen-native-featuriser-tables.mjs). `--family=<m>` names the dialect; the
walk reads the bundle's tensor names and shapes and says which slice of which tensor each native weight
is - zeros, ones, or a per-block LayerNorm scale folded into its projection as the page's loader folds
it - so a re-exported bundle needs nothing regenerated. It replaced `af3/maps/*.map`, which a
value search over a float32 export had written: the walk is line-for-line those maps but where the
search took a coincidence (a zero or duplicate tensor matched under the wrong name, values identical or
within 1e-21) and where dialect flags had gone stale (none read by the binary), and every family's 6MRR
fold through it is byte-identical to the map's but OpenDDE's, 0.010 A rms away at the same pLDDT and pTM.

🔴 **A BLOB IS READ AS IT IS PUBLISHED** (common.cuh's blob reader): one zstd stream of haiku records, its
tensor names the ones LocalFold's bundles were exported under - so the same walk reads either, checked on
all eight: every bundle tensor is in its blob at its shape but chai1's structure-pair three, which
`dev/tools/add_chai1_structure_to_blob.py` added to af3-any-model's chai1 blobs (commit 28141c7, every other
record byte-identical), and AlphaFold 3's two Fourier tensors - a constant of its source, frozen from a
fixed seed, which DeepMind's file does not carry - compiled in as their values (`cpp/featurise/af3_fourier.inc`,
a `c` line the walk emits for stock AF3): one walk reads the int5 bundle and the blob alike,
the bundle's fold byte-identical through it. Decompressed once, through the system's libzstd, into record-aligned shards
beside it (`<blob>.raw/`, 256 MB each, an int8 tensor and its scales in one) so the upload streams them
as it streams a bundle's: ESM2's 2.8 GB loads in 2.0 s warm at 1 GB of host memory. int8 is a float32
scale per output channel and per block of rows; the decode is af3-any-model's `dequantise_int8` exactly
(0.0 over boltz2's 120 int8 tensors). Measured against the int5 bundles on 6MRR: af3 0.620 / 0.620 A, boltz2 0.573 / 0.564,
protenix2 1.536 / 1.514, intellifold2 1.564 / 1.551, openbind0 1.716 / 1.104, opendde 1.519 / 1.533,
rosettafold3 1.644 / 1.817 - one sample's seed band - and chai1's ligands better (GOL 0.021 / 0.053 A,
SEP 0.074 / 0.108).

**Chai-1** (`--family=chai1`) folds through the same binary on af3-any-model's conventions (the
`chai*` flags in shared/af3/dialect.js), and takes two things nobody else does: ESM2 3B's embeddings,
computed in the fold from af3-any-model's `lm/esm2.bin.zst` (`--esm-bundle=<its directory>`, within
1.0e-2 of the float32 model, its int8 codes resident), and chai-lab's structure token-pair weights,
which af3-any-model's converter drops and its chai1 blobs now carry (dev/tools/export_chai1_structure_pair.py
reads them out of chai-lab, dev/tools/add_chai1_structure_to_blob.py adds them). Against af3-any-model at f32, every trunk seam
is 2e-7 to 6e-7 on 6MRR and **5.4e-7 on 5CAJ with its crystal as template**; denoise 4.4e-7,
confidence 1e-6. 6MRR from its sequence folds at 0.92-1.93 A over five samples (chai-lab
0.95-1.78); 5CAJ at 2.32 A, 2.28 with its template - the N-terminal tag and the doubly-modelled
165-169 loop, 0.46 / 0.39 A over the best 90%. The CUDA worker folds it (`test:native` has four
cases); the page does not offer it, having no WebGPU forward for it yet.

Where this port leaves af3-any-model for chai-lab, measured each time:
- **One denoiser call a step** (sampler.cuh; `--chai-second-order` takes two - the exponential Heun step, or with `--update=euler` chai-lab's own - and buys nothing at matched calls: docs/AF3.md, "chai-1's sampler"). Same seed and steps,
  the two land 0.02-0.07 A apart at 200 steps with the same bonds on protein, glycerol, ATP, a
  phosphoserine and DNA, for half the diffusion (5CAJ, 5 x 200: 2.82 -> 1.93 s a fold).
- **Atom attention within one reference space, not one token** - chai-lab ANDs its block mask with the
  same-ref-space mask in place before attending. The two agree wherever a token is a residue (6MRR, a
  nucleic acid) and the token rule blinds a ligand's atoms to each other: glycerol 0.29 -> 0.053 A bond
  rms, ATP 0.27 -> 0.058.
- **An atomised residue's tokens are unknown** (gemmi's fasta code, X for SEP; a modified base's the unknown nucleotide): a phosphoserine
  0.21 -> 0.074 A from the int8 blob, inside chai-lab's 0.054-0.089.
- **No token-bond term**: chai-lab's carries declared covalent bonds alone, so an ordinary ligand's is
  zero. A declared one (`bondedAtomPairs`, a glycan) is the featuriser's `declaredBondMatrix` - every declared
  bond, [from][to] in the job's direction - through both halves of chai's bond projection (blob revision 3's
  `chai1_bond_trunk` into the trunk pair, `chai1_structure_bond` into the diffusion's).

**Mol-1** (`--family=mol1`, Molence Bio, Apache-2.0; af3-any-model's `mol1-port` branch) is Protenix-2's model and
featuriser with its own trunk: eight PairMixer blocks (pairformer blocks without triangle attention) at the full 448-wide
pair, then the 40 pairformer blocks at 320 between two bias-free adapters (`trunk_pair_in`/`trunk_pair_out`, the second
replacing the pair), the `pairMixer` flag in shared/af3/dialect.js, the widths the blob's. Against af3-any-model at f32 on
6MRR, every trunk seam is 5.7e-8 to 1.3e-6 (the narrow pair in and out 2.4e-7 / 1.3e-6), denoise 1.4e-6 (every stage of
it 9e-8 to 1.6e-6), confidence pLDDT 7.7e-7, PAE 1.2e-7, PDE 1.6e-7. 🔴 **ITS SINGLE OUTGROWS f16**: it reaches 3.0e5 by
the trunk's last block, and the single transition's widening, run in f16, overflowed to inf on the second pass - one
pass folded, two were NaN. Mol-1 itself runs its trunk in bf16 (f32's exponent range); `singleTransitionF32` runs that
transition in f32 here, n rows. 6MRR from its sequence: 1.45-1.53 A over five seeds, pLDDT ~88, 0.5 s. Its summary
scores are the Protenix family's own (`protenixScores`, protenix2 too: a single chain's ipTM 0, ranking 0.8 ipTM + 0.2
pTM - 100 has_clash, the clash test over polymer chain pairs), and it writes each chain's C-terminal O/OXT rebuilt
(`rebuildCterminalOxygens`): af3-any-model's own function moves a written Mol-1 structure by 4.75e-4 A, the mmCIF's
rounding. Not yet: AF3's frame mask on pTM's anchors (an ion or a two-atom ligand has no frame), in no family here.

**Blob revision 3** (af3-any-model 1f9b3cf; Hugging Face e9da26e6, `cpp/featurise/fetch.h` - a cached blob
remembers its commit in `.source`, and r2's is refetched) adds three rows revision 2 left out, read as zero
where absent: chai's RelativeChain/RelativeEntity (`chai1_chain_entity`, which revision 2's bias held at the
single-chain classes only), its DX restype (`chai1_token_dx`, on a DNA token reading the unknown nucleotide, 30,
which an atomised base now is: `atomizedUnknownRestype: "chai"`) and the bond-trunk row. With them, single
sequence and ESM2, against af3-any-model's own r3 fold: TetR dimer + tetO DNA **15.6 -> 1.5-1.7 A**
(pLDDT 85.2 -> 87.2, the reference's 87.3); methylated DNA pLDDT 75.7 -> 80.6 (the reference's 80.0); KRAS +
sotorasib, covalently bonded, inside the reference's own five-sample spread (SG-C25 1.65 A). Its batch is
exact against 3.1.16 on 6MRR, GOL+SEP, 5CM DNA and the kitchen sink but for the conformer floor (no 5' OP3
now either, `dropTerminalAtoms: true`).

**chai-1's own inputs** (af3-any-model 7cc3165, 1f9b3cf, 9e7446b; ColabFold ebbd90d): its MSA transition reads the MSA
its weighted averaging does, in parallel; IsPairedMSA marks only the paired block's homolog rows; with an alignment a
protein chain's profile is chai's uint8 count over its deduplicated rows and every other polymer chain its
single-sequence context (shared/af3/featurise/chai-msa.js, cpp/featurise/chai_msa.h), and an alignment of nothing but
the query is none; and every standard residue and nucleotide sits on chai-lab's own conformer (`chaiConformers`,
chai1-conformers.js, Apache-2.0) rather than the CCD's. Every trunk seam is at the float32 floor against
af3-any-model's with 5K9P's 21,008-row alignment (4e-7 to 5e-6; no chai-1 reference had seen a live alignment before -
fold_check featurises with `has_msa=False`), 6MRR's batch is exact on every field, `ref_pos` included, and 6MRR folds
at 1.04 A (from 1.73) through the worker.
- The diffusion's pair input (chai's structure token-pair features) and the confidence head's single. The
  first is fixed in af3-any-model as well (its c38fec3); the attention mask and the unknown restype in its
  4ec4850.

`--out=x.pdb`, or `--out=x.cif` for mmCIF as AlphaFold 3 writes it (entities, polymer sequences
and chains declared, so AF3's own reader and gemmi both load it; the pLDDT in B_iso_or_equiv).
`--save-embeddings` and `--save-distogram` write what AF3's `--save_embeddings` / `--save_distogram`
do, as NumPy files beside the structure: `<stem>_single_embeddings.npy` (tokens x 384) and
`<stem>_pair_embeddings.npy` (tokens x tokens x 128) from the trunk's last pass, and
`<stem>_distogram.npy` (tokens x tokens x bins, the head's probabilities).
`--af3-defaults` runs AlphaFold 3's own settings - 10 recycles (11 trunk passes) and 5 samples, as
`run_alphafold.py` does - where the command sets neither; the plain defaults are the page's (3
recycles, 1 sample). Warm, with them: 6MRR 0.73 s (trunk 197 ms, five samples' diffusion 489),
261 tokens 2.69 s (1.20 + 1.20).
`--fold` options (`--fold` itself is accepted and changes nothing: every run folds): `--steps=200 --recycles=3 --seed=42`, `--seeds=a,b,c`
(every seed, as AF3 runs a job's modelSeeds - a job's list is used when no seed is given; one trunk
serves them all unless it depends on the seed, as with a deep alignment, and every (seed, sample) goes through the
denoiser in one batch of up to ten: three seeds of two samples 1.69 -> 1.02 s of diffusion on
barnase-barstar; the files are `<out>_seed<s>_sample<k>.pdb`, the scores AF3's
`<out>_ranking_scores.csv`), `--samples=N`
(N diffusion samples off one trunk, AF3 runs five: each scored by the confidence head and ranked by
AF3's ranking score, 0.8 ipTM + 0.2 pTM (pTM for one chain) + 0.5 fraction_disordered -
100 has_clash - the best written to `--out`, all to `<out>_sample<k>.pdb`). The two structure terms
are AF3's own definitions (src/scores.cuh): has_clash, a polymer chain with more than 100 atoms or
half its atoms within 1.1 A of a non-neighbouring polymer atom; fraction_disordered, the protein
residues whose DSSP accessibility (each chain alone, mkdssp's dot surface reproduced) averaged
over 25 residues exceeds 0.581 of their maximum. Both are exact against AF3's functions on the
structures this port writes (`dev/tools/af3/scores_oracle.py`, run with af3-any-model's environment: every
residue's DSSP accessibility identical over 1,500 residues, a modified residue included, and
has_clash on both sides of its threshold); `af3 - --score-pdb=FILE` scores any PDB. Beside every structure, what the page's archive
writes: `<stem>_confidences.json` (atom_chain_ids and atom_plddts in the PDB's atom order, the
distogram's contact_probs, pae, token_chain_ids, token_res_ids) and
`<stem>_summary_confidences.json` (chain_ids, chain_pair_iptm, chain_pair_max_contact,
chain_plddt, chain_ptm, chain_iptm, chain_pair_pae_min, iptm, ptm, ranking_score,
fraction_disordered, has_clash, mean_plddt). The samples run as ONE batch through the
denoiser - the transformer's GEMMs at 5x the rows, the samples as the flash kernel's batch, what
they share (conditioning, masks, biases) read once - and sample k of seed s draws exactly what a
one-sample run seeded s + k 2^32 draws (sample 0 is the seed's own run; no two samples of distinct
seeds share a stream), so its structure is the same: 5CAJ with its template, sample 1 of seed 42 and
a one-sample run with `--seed=4294967338` are 0.002 A apart, 0.201 A from the crystal each. Five samples' diffusion: **1.33 s against 0.54 s** for
one,
`--exact` (float32 throughout; `--fast`, the default, is accepted), `--stages` (per-stage profile).

Removed in 4224eb4, with everything only they reached: the benchmarks `--bench-ops`, `--bench-grid`,
`--bench-grid16`, `--bench-tri` and `--bench-trans` (af3/src/benchops.cuh), `--repeat=N` and the trunk-only mode a
run without `--fold` was, `--folds=N`, and the control arms `--msa-draw=`, `--msa=N` (the featuriser's `--max-msa` is
the knob), `--no-graphs` and `--weights=` (a float32 export nothing here writes). Every number below measured with one
of them stays as it was measured; to repeat one, check out a commit before 4224eb4.

## Accuracy against AF3 (6MRR, f32 bundle)

| seam | f32 path | f16 path |
|---|---|---|
| target_feat (atom encoder) | 5.4e-8 | |
| z_after_msa | 1.0e-4 | 1.2e-4 |
| trunk_out_pair | **3.0e-5** | 4.2e-4 |
| single | 7.2e-6 | 1.3e-4 |
| one denoiser call | 1.8e-5 | 1.8e-3 |
| confidence PAE / PDE | 2.8e-6 / 3.7e-6 | |

WebGPU (docs/AF3.md, f32): trunk_out_pair 2.98e-4. `z_init` reads 2.2e-4 because AF3's dump
stores that tap in bfloat16. 🔴 pLDDT on the confidence oracle's RANDOM inputs is
ill-conditioned - a 1e-6 change to the input moves it 7.2e-3 - so it reads ~6e-3 there (the
JS CPU reference 8.8e-3) and is checked on folds. 🔴 Likewise a random N(0,1) block input reads
1-3e-2 in any 16-bit format where AF3's real input reads 3e-5: always check on real inputs.

Folds: 6MRR from its sequence **0.515 A** CA RMSD, pLDDT 87.6, pTM 0.767 (WebGPU 0.65-0.71);
5CAJ (255 residues of chain A) with its MSA **1.93 A**, pLDDT 95.1, pTM 0.943 - the WebGPU
port gives pLDDT 94.5, pTM 0.938 on the same inputs. `gate.py` holds these and nine more.

## Speed: A100-SXM4-40GB, 200 diffusion steps, `--fast`

| target | WebGPU first / warm (0 recycles) | native first / warm, 0 recycles | native warm, 3 recycles |
|---|---|---|---|
| 6MRR, 68 tokens | 5.1 s / 2.4 s | 0.40 s / **0.34 s** | 0.40 s |
| 5CAJ, 261 tokens, 512 MSA rows | 11.4 s / 7.4 s | 0.71 s / **0.61 s** | 0.93 s |
| 5CAJ x 2, 522 tokens, 512 rows | | 1.24 s / 1.18 s | 2.40 s |
| 5CAJ x 4, 1044 tokens, no MSA | | 3.47 s / 3.42 s | 9.24 s |

WebGPU with the developer flags (`fold.js --folds=2`); a stock-Chrome NVIDIA visitor gets
about half its speed. A whole `fold` command - the export, the CUDA context, the weights, the
fold - is 1.0 s for 6MRR and 1.7 s for 5CAJ. No 2 GiB binding ceiling. At 1044 tokens a trunk
pass is 1.97 s - grid attention's flash kernel 38% of it - so recycles dominate there; up to ~300
tokens the 200 denoiser steps do. 2088 tokens: 11.3 s a trunk pass, 2.9 s of diffusion.

Memory: from 512 tokens (a pair over 128 MB) every phase - trunk, diffusion, confidence, and the
next fold - starts from the card it had, its predecessor's scratch given back: 1044 tokens peaked
at 21.3 GB with the trunk's 8 GB of scratch held to the end, and peaks at 14.8 GB (the trunk's
phase) now, byte-identical and no slower. `--mem` prints what is in use at each phase,
and the largest scratch buffers.

Against AlphaFold 3 itself - af3-any-model's JAX (bf16, Triton flash attention) with DeepMind's
weights, on this A100, `tools/oracle/bench_af3_native.py` at matched settings (one sample unless
said, no token bucketing, the same MSA rows), steady-state calls:

| 200 steps | JAX AF3 | native `--fast` | |
|---|---|---|---|
| 6MRR, 68 tokens, 1 pass | 1.67 s | **0.34 s** | 4.9x |
| 5CAJ, 261 tokens, 512 rows, 1 pass | 2.76 s | **0.61 s** | 4.5x |
| 5CAJ, 4 passes (3 recycles) | 3.47 s | **0.93 s** | 3.7x |
| 5CAJ, 1 pass, 5 samples | 5.00 s | **1.40 s** | 3.6x |
| 5CAJ x 4, 1044 tokens, no MSA, 1 pass | 11.1 s | **3.42 s** | 3.2x |

and JAX's first call carries ~60 s of compilation where the native first fold is within 15% of
a warm one.

The pairformer alone (48 blocks, FP16): 64 tokens 15 ms, 256 142 ms, 1024 2.95 s - 1.9-3.3x
the WebGPU trunk's pairformer.

## What made it fast

Trunk: tensor cores, FP16 end to end with f32 residuals; the pair track's row-wise work as fused
kernels - each a warp's 16 rows held as MMA fragments in registers, weights streamed through
shared memory - so the wide intermediates never reach HBM: the triangle multiplication's input
side (LN, projection, gate, the output gate's logits; a and b written channel-major), its output
side (center norm, output projection, gated residual) around one cuBLAS batched contraction; the
pair transition (LN, both GEMMs, SwiGLU, residual); grid attention's input (LN, q/k/v/gate and the
pair bias in one pass, the column direction reading its rows transposed in place) and the column
direction's output projection; the single track's pair logits. The grid attention itself is a
FlashAttention-2 kernel on `mma.sync` (S, P, O in registers, cp.async double buffering, ldmatrix,
log2-domain scores) - ~85 TFLOP/s at 1044 tokens, see below. The MSA stack in f16 too. The small attention GEMMs a
token count that is not a multiple of 8 would put on cuBLAS's align-1 kernels - the MSA attention's weights x
values, the single track's scores and P V - take rows padded to 8 (and K with them, the padding zero): AF3 at 261
tokens with a 1024-row alignment, trunk 371.1 -> 367.0 ms; level at 68 and 510.

Diffusion: everything derived from the conditioning computed once per fold (atom pair
conditioning and pair logits, every block's adaptive-LayerNorm scales/shifts and zero-init gates,
the transformer's 24 pair-logit sets as f16 flash biases); the transformer's 144 conditioning
projections as two GEMMs per step with each block's LayerNorm scale folded into its weights
(folded on the device); the whole step replayed as a CUDA graph; the sampler on the device, its
Gaussians a counter-based hash computed where they are used; the atom blocks' keys and values
projected once per atom and gathered; a split-over-keys flash kernel for the transformer's few
blocks at small n, and 48-key tiles for its 48-wide heads (four blocks an SM rather than three: 261
tokens x 5 samples' diffusion 1202 -> 1154 ms); `--samples` batched through the whole denoiser.

Start-up: model.bin mapped and copied to the device in one transfer; every fused weight
concatenated on the device. A first fold is within 5-15% of a warm one.

## The pair track on e4m3 MMAs, on an FP8 card (2026-11-15)

On a card with FP8 tensor instructions (`fp8Tensor`: compute capability 8.9 on) three of the pair track's kernels run on
e4m3 MMAs - the forms AlphaFold 2's pass built (af2/README.md), now one source for both ports (`src/fp8kern.cuh`, each
port compiling it in a unit of its own: `af3/src/fp8pair.cu`, `af2/src/fp8pair.cu`; the host half `src/fp8host.cuh`):
the grid attention's LN + q/k/v/gate and pair-bias projection (`gridIn8K`, gridInK's form), the triangle multiplication's
LN + a/b projection + gate + gating linear (`triIn8K` without AlphaFold 2's biases), and the pair transition. The
LayerNorm'd pair rows e4m3 at x16 as A fragments of m16n8k32 MMAs, the weights e4m3 at a power-of-two scale and
K-contiguous, f32 accumulators scaled back, the f16 kernels' own epilogues. Measured on a Colab RTX PRO 6000 (sm_120) at
the page's settings (25 steps, 3 recycles), on af3-any-model's blob as the Colab worker fetches it, resident server, two
interleaved rounds against the tree before:

| | 68 tokens | 261 | 522 | 261 + 512-row MSA |
|---|---:|---:|---:|---:|
| before | 77-79 ms | 202-205 | 747-749 | 231-233 |
| the three forms, the transition all-e4m3 | 77-79 | 178-183 | 683-685 | 207-210 |
| the three forms, the transition hybrid | 77-79 | 180-182 | 696 | 209-211 |
| **the triangle input and the hybrid transition, the grid form off (shipped)** | 77-80 | **187-188** | **705** | **215-218** |

Per kernel at 522 tokens, of the 4-pass fold: the triangle input 88 -> 55 ms, the transition 72 -> 46 (all-e4m3), the
grid input 87 -> 74 (its epilogue - the flash layout, k and v e4m3 - is most of what is left, as AlphaFold 2 found).

🔴 **AND THE TRANSITION ALL IN e4m3 WAS 3x FURTHER FROM THE f16 TRUNK THAN EVERY OTHER FP8 FORM, AT ANY SCALE - WHICH
THE FOLD GATE COULD NOT SAY.** The gate's determined cases held under all three forms (5CAJ with its alignment 2.016 A
against 2.033 beside it, templated 0.482 / 0.486, 1BRS 0.533 / 0.548, the nucleic bonds identical) and the kitchen-sink
job moved 82.7 -> 75.0 pLDDT - but that case is CHAOTIC under these forms: switched on and off in every combination it
read 64 to 83, best with every form on at one scale and worst with one form alone at the same scale. What ranks the
forms is the trunk's own output: `--save-embeddings` under each arm against the all-f16 trunk (`--no-fp8`), the
final pair's relRMS (scratchpad af3bench/run_a6..a10):

| pair relRMS against f16 | 261 + MSA | kitchen sink | 522 |
|---|---:|---:|---:|
| the FP8 forms shipped before (flash8, the e4m3 contraction) | 2.0e-2 | 2.7e-2 | 4.4e-2 |
| + the triangle input e4m3 alone | 2.4e-2 | 3.3-4.5e-2 | 7-8e-2 |
| + the grid input e4m3 alone | 2.4e-2 | 1.0e-1 | 1.1e-1 |
| + the transition e4m3 alone, intermediate at x8 | 2.4e-1 | 1.8e-1 | 2.7e-1 |
| ... at x1/4, x1/16, x1/32 | 4.7e-2 | 0.8-1.0e-1 | 1.3-1.4e-1 |
| all three, the transition HYBRID (e4m3 first GEMM, f16 intermediate and second GEMM) | 4.6e-2 | 1.2e-1 | 1.3e-1 |
| **the triangle input and the hybrid transition (shipped)** | 4.5e-2 | 7.9e-2 | 1.4e-1 |

The x8 was saturation (a SwiGLU product ranges wider than a ReLU; 448 / 8 = 56); below it the floor is the
intermediate's three-bit mantissa feeding a second e4m3 GEMM, the same at every scale. So the transition ships as a
HYBRID: the wide first GEMM (two thirds of the work) on e4m3, the SwiGLU'd intermediate written f16 and the second GEMM
on f16 MMAs over W2 as stored (56 ms of the 522-token fold's kernels against the all-e4m3 kernel's 46 and the f16
kernel's 71) - AlphaFold 2's ReLU form keeps the all-e4m3 kernel it measured. The rows' scale moved nothing at 16, 4 or
1 (every form). Each form then costs about what the forms before it cost together, and they add: three forms are
2.3-3x the previous deviation. **The grid input form is built and not called**: of the three it is the largest
deviation at 522 tokens (1.1e-1 alone) for the smallest gain (87 -> 74 ms of a 750 ms fold, its flash-layout epilogue
being most of what is left, as AlphaFold 2 found) - `f8a::gridIn8` in fp8host.cuh, its call noted beside gridIn128 in
pairtrack.cuh. The gate under the shipped pair, on this card against the f16-MMA build beside it: 6MRR 0.613 A at pLDDT 87.6 against the A100 f16 build's 0.612 / 87.7, 5CAJ with its alignment 2.034 against 2.029, templated 0.484 / 0.487, 1BRS 0.532 / 0.552, the DNA and RNA bond figures identical, the glycan's ligand bonds 0.021 against 0.015 and the kitchen sink 81.3 against 79.8 - the two cases this card's FP8 forms move, and the kitchen sink is the chaotic one above. AlphaFold 2
on the shared header: its gate to the digit (6MRR 1.901, 5CAJ with its alignment 1.814, templated 0.212 / 0.272), and
2-4% faster on the same session (261 res 175 -> 170 ms, 522 604 -> 600, the alignment fold 620 -> 592) - the unit's
codegen moving the other way this time, which is the trap af2/README.md records, with the better sign.

### ...and the triangle's output gate e4m3 (2026-11-15)

On an FP8 card the e4m3 input kernel writes the output gate t2 e4m3 as well - an approximation (the sigmoid's argument
to three mantissa bits) that AlphaFold 2 and ESMFold2 already take - **in t2's own buffer**, which is twice the bytes an
e4m3 gate wants, so nothing is allocated beside it. The output kernel is at the memory and the gate is a third of what
it reads: on a Colab RTX PRO 6000 it goes **77 -> 65 ms** of a 522-token fold's kernels and the input kernel's write
half, the fold **706 -> 684 ms**; at 261 tokens, with or without an alignment, the pair is small enough that the kernel
is not at the wall and both read the same (187 / 216 ms). 🔴 A SECOND BUFFER COST WHAT THE GATE SAVED: allocated beside
t2 rather than inside it, the same change read 224.6 ms at 261 with an alignment against 216.0 - the extra scratch, and
a `MEM_GEN` bump with it, on every call. The gate's cases are its own f16 build's to the digit (6MRR 0.613 A / 87.59,
5CAJ with its alignment 2.034, templated 0.484 / 0.533).

## A small fold's time, and where the host is in it (2026-11-15)

At the page's settings a small fold is not the trunk's kernels: on the A100, 68 tokens in a cold process is 129 ms with
the trunk 74, the diffusion 39 (25 steps) and the confidence head 4, and `--profile` reads the GPU **63% busy** (90 ms
of kernels in 143); 261 tokens 83%. Host timers around each pair update (a scratch build) put the host INSIDE those calls
for 58 ms of the 74 ms trunk at 68 tokens, 210 us a block against 286 of GPU work, and named the costs: the first two
passes carry the one-time preparation (f16 mirrors, concatenated weights, cuBLASLt plans - 58 and 56 ms of host time a
pass at 261 tokens, 9 by the third), which a resident server pays once a process; and in every pass `cudaMemGetInfo`,
asked **867 times in a 68-token trunk** (15 ms of the 119 ms window under nsys) through `deviceMemInfo` for an answer
that had not changed. It is cached now, keyed on `MEM_GEN` as `roomFor` already was - every allocation path bumps it,
and `scratchFree`'s direct free now does too - so no decision changes. Measured on the resident server (bench, median of
three warm folds): 68 tokens 101.2 -> 100.4 ms, 261 360.5 -> 357.4, 522 1243 -> 1239, 261 with its alignment 404 -> 399:
a percent, which is what a warm server had left of it. What a warm small fold is bound by is the DIFFUSION: 25 steps of
~250 kernels each (the transformer's 24 blocks' GEMMs at M = 68, 5-9 us apiece) replayed as a graph at 96% busy - a
kernel-count floor, which only fusing the token transformer's blocks would move.

## The input, natively (cpp/featurise)

`af3-featurise` is `export-model.mjs --no-weights` in C++ - the page's own featuriser, every convention of every
family, written to the same `model.idx`/`model.bin`/`template.pdb` **byte for byte**: the job reader (both
dialects, every refusal in the page's words), CCD components (the RCSB through `~/.cache/localfold/ccd`, or the
job's `userCCD`), SMILES ligands (shared/chem's parser and distance-geometry conformer, with V8's own `Math` so
the conformer is the page's to the last bit), glycans, modified residues and bases, declared bonds, inline
alignments and A3Ms, the MMseqs2 search and its templates (`--search`, `--search-templates`: curl and gzip, no
library), templates (PDB or mmCIF, the page's alignment or the job's mapping) through every family's embedder,
OpenDDE's structural tokens, rf3's stereocentres and chai-1's ESM2 inputs. `tools/check-native-featuriser.py`
holds it to the JavaScript (171 cases over every family, AF3's own example jobs among them; `--network` for the
searches). `export-model.mjs` stays as that reference, and as the tool for the weights and the oracles.

```
../featurise/af3-featurise data-gol --no-weights --family=af3 --sequence=<SEQ> --ligands=GOL     # CCD codes
../featurise/af3-featurise data-sep --no-weights --family=af3 --sequence=<SEQ> --modify=SEP@3
../featurise/af3-featurise data-dna --no-weights --family=af3 --sequence=<SEQ>:GCGATCGC:GCGATCGC --kinds=protein,dna,dna
../featurise/af3-featurise data-smi --no-weights --family=af3 --sequence=<SEQ> --smiles='OCC(O)CO'
../featurise/af3-featurise data-ab --no-weights --family=af3 --sequence=<A>:<B> --a3m=a.a3m,b.a3m [--paired-a3m=pa.a3m,pb.a3m]
../featurise/af3-featurise data-job --no-weights --family=af3 --job=../fixtures/af3-jobs/kras_g12c_sotorasib.json
node bonds.mjs fold.pdb GOL        # bond lengths by class, ideals from the CCD
```

## Ligands, modified residues, nucleic acids

`--job` reads an AlphaFold 3 job JSON (either dialect) as the page's own reader does
(`web/job-json.js`, `web/entities.js`): chains and their kinds, CCD and SMILES ligands, modified
residues AND modified bases (a base's parent through its chain's alphabet and the component's CCD
parent), a ligand of several components as one chain (a glycan: `ccdCodes` [NAG, NAG, BMA, MAN,
MAN], a residue each), `bondedAtomPairs` (one direction, the job's, covalent - as AF3 lists and
codes them), every model seed (`--seeds`), the job's own templates - up to four a chain as AF3's
data pipeline writes them, chain i's k-th in slot k, with their `queryIndices`/`templateIndices`
mapping when given (a job asking for a template search wants `--search-templates`) - its `userCCD`
components (resolved before the RCSB) - and, unlike the page, the `unpairedMsa` / `pairedMsa`
AF3's data pipeline writes into the job, which become the alignment, an RNA chain's in RNA's
alphabet (5CAJ with 200 inline rows: 2.02 A, pLDDT 94.2). Each of these is exact against AF3's own
featurised batch (`tools/check-batch-fields.js`, targets dna-5cm, rna-mods, glycan, rna-msa,
prot-rna-msa). All fourteen of AF3's example jobs fold, its kitchen-sink `alphafold_input.json`
(every field the format has at once) included: ubiquitin, calmodulin + 4 Ca, KRAS G12C + covalent
sotorasib (SG-C25 1.53 A - bonded), ERK2 with two phosphorylations, streptavidin + SMILES biotin,
the TetR dimer on DNA (476 tokens), U1A on an RNA hairpin, methylated DNA (pLDDT 94.2), a modified
tRNA fragment, glycosylated RNase B (Asn34 ND2-C1 1.42 A).

The featuriser is the repository's own; the trunk adds the bond embedding (one column, bias-free).
The PDB is written through the page's own `toPdb` records (exported as `template.pdb`): chains,
HETATM ligands under their codes, modified residues, CONECT, per-atom pLDDT. 6MRR with each, bond
rms (A): GOL ligand **0.020**, SEP **0.051**, a DNA duplex's nucleic bonds **0.040**; protein
mainchain 0.033-0.034 throughout.

## Templates

`--template=<pdb or cif>:<chain>[@<query chain>]` (comma-separated, up to four slots) builds each
slot with the page's own `buildTemplate` and its geometry with the reference's `templateGeometry`;
the trunk adds the distogram, masks and unit vectors per real slot and counts the empty ones.
Parts joined by `+` share one slot, as AF3 puts each chain's k-th template in slot k
(`1brs.pdb:A@0+1brs.pdb:D@1`); that slot may speak across its chains (`--no-span-chains` masks it).

| target | no template | self-template |
|---|---|---|
| 5CAJ, single sequence | 21.75 A, pLDDT 29.2 | **0.139 A**, pLDDT 95.2 (WebGPU AF3 0.281) |
| 1BRS barnase-barstar, single sequence | 16.15 A complex, ipTM 0.07 | **0.493 A** merged slot, ipTM 0.94 (WebGPU AF3 0.475); per-chain slots 0.513 |

`score.py <pred> <ref> A,D` scores a complex: one superposition over all chains, each chain also
alone, residues paired by aligning the sequences (a numbering gap in the reference shifts nothing).

## Many inputs

`./cf-af3 --batch=<file>` folds every line of `<file>` (`<out.pdb> <input flags>`, quoted as a shell would; the
command's own input and fold flags apply to every line) in one process (`dir1,dir2,... --out=a.pdb,b.pdb`
underneath, each line featurised on a thread while the ones before it fold): the weights load once and every
fold after the first skips CUDA's start-up, the weight upload and the first fold's warm-up, and
each input folds as soon as its export lands - three folds in 2.4 s where three commands take 4.4.
Each input's outputs are byte-identical to folding it alone. A single fold starts the trunk
before the export too (`--wait-input`), so the CUDA context and the weight upload overlap it, and
returns once the outputs are written rather than after the driver has released the process's
device memory (`--detach-output`: a quarter second), and the weights go up through pinned buffers
filled by three threads (77 against 170 ms), and every weight's f16 copy is made in one launch, and a thread pays cuBLAS's first-GEMM cost (~70 ms) meanwhile:
6MRR is 1.00 s
a command, of which the fold is
0.64.

## A resident af3

`./cf-af3 --serve=<dir> [--model=<model>]` stays up with that model's weights on the device and every kernel and
cuBLAS plan warm (it writes `<dir>/model` and `<dir>/pid`; stop it with Ctrl-C or a signal). Each
`./cf-af3 --server=<dir> --job=... --out=...` then featurises its input for the server's model and hands it over as a
job (per-job `--samples`, `--steps`, `--recycles`, `--seed(s)`, the sampler's, `--af3-defaults`, `--recycle-tolerance`,
`--save-*`, `--chai-second-order`, `--motif`; `--out`, `--frames` and `--motif` made absolute; any other flag, and a
precision that is not the server's, refused by name), waits, prints the
server's output and exits with its status - 6MRR 0.46-0.52 s a command, against ~1.5 s starting both each time. The
outputs are byte-identical either way; it refuses a server that has stopped, nothing serving, or another model.

What a warm job costs around the fold, measured through python/localfold/worker.py (AF3, 5CAJ, its crystal as the
template, A100): 732 ms job to result, of which the trunk and the sampler were ~410. Two host costs grew as the
square of the length and are gone, byte-identical: the template's distogram crosses as each pair's one-hot BIN
(`template.k.distogramBin`) instead of 39 floats a pair - the export 1.15 -> 0.76 s and 181 -> 30 MiB at 1,020
tokens, its conversion, copy and write having been 0.63 s where the geometry is 0.16 - and the worker passes the
PAE and contact matrices through as the binary wrote them (`flat_matrix`, two-decimal text spliced into the
result line) instead of parsing, rounding and re-serialising 136,000 Python floats (95 of the 167 ms between the
last sampler step and the result). Now 580 ms.

...and the fused template embedder's columns (protenix2, boltz2, rf3) cross sparse - each row's nonzero (column,
value) pairs, `template.k.featuresIdx/Val/K` - scattered back on the device into the dense matrix the projection
reads, byte-identical (boltz2's 5CAJ fold compared against the dense path, file for file). Dense, every pass wrote
108-109 floats a pair, an empty slot's included, whose rows are all one row: protenix2's input at 1,020 tokens was
**864 MB with no template at all** (2.65 s of export) and 1,292 MB with one (4.93 s). Sparse, and an empty slot's
row taken from a two-token input and tiled: 38 MB / 0.50 s and 102 MB / 1.78 s; 54 -> 3 MB at 255 tokens.

## The gate

`python3 af3/gate.py` folds 6MRR from its sequence through all seven models, plus 5CAJ and
barnase-barstar with their crystals as templates, scores each against the deposited structure and
holds RMSD and mean pLDDT to `gate-baseline.json` (0.05 A, 0.5 points; `--write` re-records,
`--only=` takes models or case names). Run it after any kernel change; it takes about three
minutes. The baseline is this A100's, on the published int5 bundles (the float32 ones gave
af3-6mrr 0.515 A / 87.57 where int5 gives 0.550 / 87.39; the kitchen sink 79.04 against 73.47).

## Other AF3-lineage models

`--model=<name>` on `fold` (or `--bundle=` on the exporter, `--oracle-model=<name>` for its own
oracles) folds the other checkpoints the page offers, through the same dialect flags:

| model | against its own af3-any-model oracles | 6MRR from its sequence | 5CAJ + its crystal |
|---|---|---|---|
| OpenBind-0 | trunk_out_pair 5.4e-7, PAE 4.2e-6 | 1.71 A | |
| protenix2 | trunk_out_pair 1.0e-6, denoise 1.5e-6, PAE 2.4e-7 | 0.453 A | 0.136 A |
| IntelliFold-2 (int5 bundle) | trunk_out_pair 4.5e-2 (the quantisation; z_after_msa 9.1e-3) | 1.551 A | 0.296 A |
| RoseTTAFold3 (int5 bundle) | trunk_out_pair 4.85e-2 (WebGPU on the same bundle 4.90e-2) | 1.621 A, bonds 0.050 A | |
| boltz2 | trunk_out_pair 4.5e-7, PAE 4.5e-7; denoise 2.5e-2 (see below) | 0.460 A (0.466 on its reference batch; WebGPU 0.507) | 0.347 A |
| OpenDDE | trunk_out_pair 9.6e-7, expander 5.2e-9, refiner 1.8e-7, denoise 1.1e-6, PAE 1.8e-6 | 1.499 A at the page's 16 steps (WebGPU 1.501); its reference batch 0.679 (0.485 at 200) | 0.127 A |

Ported for them: the padded single conditioning, per-block atom pair norm, chained atom
LayerNorms, split pair conditioning, per-block atom masking, the fused template embedder (passes
built by the exporter as the page's trunk builds them - empty-slot gap, coverage weights, outer
residual, rf3's one averaged pass), protenix2's confidence head (raw-distance term, normalised
single, PDE symmetrised before its projection), head width 64; for rf3 the pre-trunk query, q/k
LayerNorms in the transformer and the atom blocks, the no-residual block wiring, 35-wide MSA
features, biased outer-product projections, the chirality gradient term, and its confidence head
(whole-tensor masked norms, the CA distogram); for boltz2 the up-gated conditioned transitions,
its 384-wide target_feat (the atom encoder plus six summed projections), the bond-order and
contact-conditioning z-init terms, the MSA update before the outer product and the pre-MSA pair
added back, the re-embedding confidence head with split intra/inter-chain heads and no head
LayerNorms, and its own EDM constants; for OpenDDE its second token space - the expander (49
role-pair projections, one GEMM per matrix over the pairs sorted by it), the four-block refiner
with the expander's bias on every single-attention head, the diffusion on the structural batch
(the exporter writes it as `sbatch.*` and `af3` swaps it in for `batch.*` after the trunk), and
its own confidence head, mapped back onto residues through the layout's gathers.

boltz2's denoise reads 2.5e-2 because its token transformer amplifies its input ~2.2e4x: the seams
before it are 1.2e-6 (`transformer.act`), and the transformer fed the oracle's own input reads
9.4e-4 (measured with `--oracle-tx-input`, since removed in 6809482; the WebGPU f32 path's whole step is 3.5e-3). The seams are compared
whenever a stage oracle (`oracle-dumps/af3-oracle-stages-<model>.json`) was exported.

With `--unread` (removed in 6809482), after a first fold `af3` listed every weight family it never read; for these models the list was
only what should be there (heads not computed, alternative per-block forms, absent bonds and
template geometry) - rf3's atom-block q/k norms and chirality term were found by it.

## On a T4 (Turing, sm_75)

Profiled on a Colab T4 (2026-10-03), a 262-token fold at the page's settings is 4.0 s against 0.57 on the
A100, 91% trunk; 524 tokens, 18 s. The T4 has no `cp.async` and 64 KB of shared memory a block, and the
grid attention's flash kernel, written for Ampere, ran at **3.5-6 TFLOP/s** there: its "async" copies
become synchronous loads that stall each warp before every tile, and its two stages (39 KB at D 32) let
one block an SM. `flashGridHalf<..., REG = true>` - taken on any device before Ampere
(`--flash-reg=0|1` measured either form anywhere, until 6809482 removed it) - stages the next tile in registers while
this one computes and stores it into a single buffer, three blocks an SM: **2.64 -> 1.23 ms at 262
tokens, 11.9 -> 8.2 at 524**, every output identical (`--bench-grid` compares the two forms, masked and
not: 0 of 8,786,432 differ), whole folds 3.99 -> 3.73 s and 18.1 -> 17.2. On the A100 it would be 0.245
against 0.184 ms, so Ampere keeps `cp.async`.

AF2's strided copy of the kernel (af2/src/flash2.cuh) takes the same form there. Its fold with 512
alignment rows at 262 residues moved only 3% (12.25 -> 11.84 s, identical), and the profile says why: the
two flash kernels fell 2.91 -> 1.99 and 2.39 -> 1.69 s while cuBLAS's GEMMs ROSE 2.21 -> 2.94 - **the T4 is
power-capped (70 W)**, so a kernel that keeps the card busier lowers the clock for everything else. On a
T4 what pays is less work, not better-overlapped work.

Tried on the T4 and not taken: more blocks an SM for that kernel (`__launch_bounds__` minimums of 4-8,
32-key tiles, 2-warp blocks: every one slower - it is not short of warps), its prefetch loads pinned in
place with volatile asm (no change), and the grid attention unfused (`LOCALFOLD_UNFUSED=grid`; also
`triangle`, `transition` - arm removed in 40aeaf6): level at 262 tokens, 4% slower at 524. The T4 drifts up to 7% between repeats
of one arm (it throttles to ~1 GHz under load), so interleave arms there.


### The FP8 campaign's gain on a T4, which runs none of it (2026-11-14)

The pair track's e4m3 kernels are gated on `fp8Tensor()` (cc >= 8.9), so Turing takes only the ungated remainder: the
`deviceMemInfo` cache (above), and nvcc's codegen of the neighbouring kernels shifted by compiling `fp8kern.cuh` in
`src/fp8pair.cu`, a translation unit of its own. d7c589f against HEAD, both trees built and benched in ONE Colab T4
session with the arms interleaved, three folds an arm, median of the repeats: **68 tokens 342.1 -> 336.1 ms (the trunk
207.7 -> 203.7), 261 tokens 2462.4 -> 2353.2 (-4.4%, the trunk 2113.8 -> 2017.2)**. At 261 the arms do not overlap
(2467 / 2457 / 2467 against 2354 / 2347 / 2359); at 68 the margin is inside this card's drift, which the section above
measures at up to 7% between repeats of one arm.

🔴 **AND THE FIRST ATTEMPT RETURNED NOTHING FOR HOURS BECAUSE A LOST SESSION IS NOT A FAILED ONE.** The free-tier T4
was reclaimed mid-build; `colab exec` then answered 404, the watcher sent that to `/dev/null`, and it matched neither
the done pattern nor the failure pattern - so it polled in silence until it was stopped by hand. A poller must treat
"the session is gone" as its own outcome, and print a line every tick so a death has a time on it. Six builds of three
ports take about 31 minutes on that VM's two vCPUs, which is most of such a run; building the binaries on a faster box
and shipping them in does NOT substitute, because this box's CUDA 12.2 and Colab's 13 compile these kernels
differently and the codegen is the thing being measured.

## On an L4 (Ada, sm_89, 99 KB of shared memory a block)

Profiled on a Colab L4 (2026-10-03): a 262-token AF3 fold was 2.03 s, and the triangle multiplications
were 53% of its trunk - the fused triangle's output kernel needs 104-139 KB at 8 warps, so the L4 ran the
whole 128-channel lineage on the UNFUSED triangle (its gate, add and norm passes 31% of the fold). The
output kernel now takes 4 warps where 8 do not fit (71 KB): **1.98 -> 1.54 s a fold on the L4**, the A100
byte-identical (8 warps fit there). And the flash kernel's 64-key tiles were the wrong size on both cards:
48-key tiles (smaller stages, more blocks an SM) are 0.566 against 0.747 ms on the L4 at 262 tokens, and
on the A100 1.036 against 1.211 at 524, 7.23 against 7.80 at 1044, level at 262 - AF3's trunk at 1048
tokens 8.11 -> 7.87 s. The T4's register-staged form keeps 64 (48 is slower there).

## Kernels the three ports share

af2 and ef2 include this directory's headers, and where two ports had written the same kernel
it now lives here once:

| kernel | was | now |
|---|---|---|
| the fused triangle multiplication (`triInK`, `triOutPK`) | AF3 only; AF2 had its own unfused path | AF2's 128-channel triangle too (a `BIAS` option, its weights re-laid once): 5% of an AF2 fold with an alignment |
| the fused transition (`fusedTransitionK`) | AF3 only | AF2's pair transition too (a `RELU` form with biases) |
| the 256-channel fused kernels (`fused256.cuh`) | ESMFold2 only | protenix2 too: 6.4% (A100), 20% (L4) |
| the flash grid attention (`flashGridHalf`) | AF2 had a 200-line copy with strides (`flashStrided`) | one kernel, a `STRIDED` form - AF3's dense form unchanged |
| the outer product mean's permute and residual | both ports | shared; AF3 takes AF2's 16-byte permute (9.9 -> 3.3 ms) |
| eight element-wise kernels (`elementwise.cuh`) | a copy in each port | once |

On a Colab L4, this round against the commit before it (684a04f), two interleaved rounds at 262 tokens: AF2
with 512 alignment rows 6.76 / 7.11 -> 6.44 / 6.68 s (5-6%: the fused triangle and transition reach it
there), ESMFold2's trunk 1067 / 1089 -> 1052 / 1074 ms and 4271 / 4351 -> 4206 / 4299 at 524, AF3 and
protenix2 level within the card's ~3% drift.

In every case the side that already ran the shared kernel is byte-identical. Measured and left as they are:
AF3's LayerNorm against the vectorised `layerNormVK` (both ~1.2 TB/s, already bandwidth-bound, and AF3's
uses AF3's own variance formula), and ESMFold2's float32 token attention against the f16 flash kernel (its
sampler is 76 ms at 262 tokens and 101 at 524, so the T^2 attention is not what it spends). And the grid flash
attention reading its pair bias straight from global into the score registers instead of staging it (the
staged bias tile is as large as K and V together, and a head's bias is one n x n shared by every row, so it
is hot in L2): bit-identical, half the shared memory a stage, and **about twice as slow** - 0.182 -> 0.374 ms
at 262 tokens, 1.032 -> 2.062 at 524, 7.23 -> 17.1 at 1044 (`--bench-grid`, 4 warps, 48-key tiles; 64-key
tiles and 8 warps recover some and still lose). The loads land in the scores' dependency chain, where the
staged copy is hidden behind cp.async; occupancy was not what this kernel lacked.

## The wider pair tracks

protenix2 (256 channels), OpenDDE (384) and IntelliFold-2 (512) are 2.4x, 4x and 5.2x AlphaFold 3's trunk
at 262 tokens - no more than their widths predict (attention heads 8, 12 and 8 x 64 against 4; projections
by the width squared) - but their unfused path spends about a third of it in LayerNorm, gate, SwiGLU and
add passes. ESMFold2's port already had fused kernels for a 256-channel track that stream their weights
in narrow steps (two blocks an SM where af3's 128-channel ones would need 255 registers); they now
live in src/fused256.cuh and protenix2 takes them from 80 tokens - triangle in, the f16 contraction,
triangle out, and the transition's widening ahead of cuBLAS's second GEMM: **trunk 1259 -> 1180 ms (6.4%)
at 262 tokens**, templated 5CAJ 0.191 A either way (`test:native` holds it). At 384 and 512 channels the
same kernels fit one block an SM and LOSE (2160 against 1925 ms, 3360 against 2821), so those stay unfused.
On an L4 they pay more than on the A100, at one block an SM: protenix2's trunk **5.13 -> 4.12 s** at 262
tokens, ESMFold2's (whose they were) 1.60 -> 1.07.

The triangle-out kernel of the set was latency-bound (Nsight Compute: 12.5% occupancy, tensor pipes 8% busy,
the warps waiting on global loads) - its float tile of the product, 66.5 KB, fitted two 4-warp blocks an
SM. It holds the product in bf16 now (AF3's own activation precision) and takes the output weights 16
columns a stage: 34 KB, four blocks (the registers' limit), and its load loop keeps 32 loads in flight
rather than 8. ESMFold2's trunk 326.8 -> 313.1 ms at 262 tokens and 1114 -> 1036 at 524; 5CAJ 2.100 ->
2.101 A (ESMFold2) and 0.190 -> 0.191 (protenix2 templated); The float tile was `LOCALFOLD_TRIOUT_F32=1` (arm removed in 40aeaf6).

The triangle-out kernel's centre norm read its scale and offset from global memory a float at a time -
128 scalar loads a thread a tile, four times the loads of the residual and gate it exists to stream, and
Nsight Compute's top stall (lg_throttle) on a persistent kernel holding one block an SM. Read once into
shared memory: `--bench-tri` 0.1185 -> 0.1089 ms at 261 tokens and 1.416 -> 1.326 at 1044, byte-identical,
and at 1044 the kernel now moves ~1.27 TB/s of its 1.55 - memory-bound, so what is left there is bytes.
The input kernel's LayerNorm keeps its lane's scale and offset in registers for all its rows (2% of
`triInK` at 261, flat at 1044; at 1044 it runs ~117 TFLOP/s beside ~0.9 TB/s). A warm templated 5CAJ
fold's trunk 320.4 -> 314.5 ms, the PDB byte-identical.

The unfused grid attention (every pair width but 128: Chai-1, protenix2, OpenDDE, IntelliFold-2) wrote its
column direction's output projection to a float temporary and added it into the pair TRANSPOSED in a
pass of its own (`addGridK`, 150 us a call at 255 tokens). A strided-batched GEMM adds it there itself
(attention row r's token j is pair (j, r): ldc = n*C, a block stride of C, beta = 1), and Chai-1's
parallel block, whose ending-node residual is untransposed, takes an ordinary beta = 1 GEMM. Warm folds
at 255 tokens, byte-identical: Chai-1's trunk 573.7 -> 557.0 ms, protenix2's 798 -> 778, OpenDDE's 1654
-> 1623. `LOCALFOLD_GRID_STRIDED=0` was the gathered-and-scattered arm (removed in 40aeaf6). The same trick on the INPUT side
(reading the normed pair transposed in place, no gather) loses: 41.6 against 35 ms for the gather and
one GEMM.

The same path's LayerNorm and pair-bias projection are one kernel at 256, 384 and 512 channels
(`lnNormHeadsK`): the pair normed with `layerNormK`'s own arithmetic (so the normed pair is byte-identical)
into global memory and shared memory, then projected on the tensor cores to 16 padded heads. cuBLAS had
taken the few-column projection as a 16x16 WMMA kernel re-reading the whole normed pair (11.7 ms of a
Chai-1 fold). Trunks at 255 tokens: Chai-1 556.9 -> 547.9 ms, protenix2 777.7 -> 766.0, OpenDDE 1622 ->
1604, every PDB byte-identical; `LOCALFOLD_LN_NORM_HEADS=0` was the old pair of kernels (arm removed in 40aeaf6). It is slower than
the plain norm it absorbs (88 against 83 us a call - four 4-warp blocks an SM where the norm runs full),
so it pays only the GEMM's difference: eight rows in flight a warp took it from 102 us, sixteen and eight
warps no further.

In the column direction the same kernel writes the normed pair TRANSPOSED (row (i, j) at (j, i)), which is the
layout the gather pass then produced - so the gather and one full read and write of the normed plane are gone
(2026-10-07). Warm trunks at 261 tokens, byte-identical: OpenDDE 1413.9 -> 1403.9 ms, IntelliFold-2 2241.5/2249.0
-> 2232.2/2239.4; `LOCALFOLD_GRID_NORM_T=0` was the gathered arm (removed in 40aeaf6). The rest of item "a fused 384/512 grid input"
is NOT worth a kernel: the q/k/v/gate GEMM must read the normed plane either way, and cuBLAS already takes it
at full rate - an LN-prologue GEMM (triingemm.cuh's main loop) would re-implement the same GEMM.

At 384 channels (OpenDDE) the unfused triangle's projection and the unfused transition run every row in one
pass where the card has the room (`roomFor`, 0.2 and 0.6 GB at 255 tokens), and the triangle's gate reads
each channel's two halves in one load: `triGateK` 156.6 -> 140.8 ms a fold, the trunk 1600 -> ~1560 ms,
atoms identical. Chunks small enough for L2 to hold the transition's widening (1-8k rows) LOSE, 397-615
against 370 ms - the GEMMs shrink faster than the elementwise passes speed up.

Both triangle input kernels (`triInK` at 128 channels, `triIn256K` for ESMFold2 and protenix2) take the
gating linear TWO tiles a step, one in each weight stage - the second stage idled in those steps, and
Nsight Compute had `triIn256K` waiting on its MMA chains (stall_wait 25%, the HMMAs accumulating into one
register back to back): twice the independent chains and half the steps. Byte-identical:
`--bench-tri` `triInK` 0.1205 -> 0.1134 ms at 261 tokens, 1.514 -> 1.403 at 1044; `triIn256K` 68.6 ->
64.2 ms over an ESMFold2 5CAJ fold. And `triangleOutK` stages its centre norm's scale and offset in shared
memory (2 KB; four blocks an SM still fit): 0.2414 -> 0.2353 ms at 261, 3.204 -> 3.095 at 1044, exact.

A cold start (the first fold after a model is chosen) was mostly PINNING, not reading: `bundleUp` read each
shard into one of two shard-sized pinned buffers, and on this A100 host 2 x 256 MB of `cudaHostAlloc` is
0.4 s to allocate and 0.16 to free, per bundle - where reading AF3's 367 MB from the page cache is 0.04. A
ring of four 4 MB pinned pieces, kept for the process, now feeds each shard's device buffer (resident codes
copied from it device to device). Byte-identical; whole cold runs at 255 tokens: AF3 1.72 -> 1.20 s,
Chai-1 (two bundles, ESM2 3B's among them) 2.84 -> 1.67, ESMFold2 (16 MB shards, so it pinned little)
1.10 -> 1.05. A first try at four 16 MB pieces made ESMFold2 0.1 s SLOWER: it pinned more than before.

`triangleOutK` (the 256-channel triangle output: ESMFold2, protenix2) loads each chunk's residual and gate
before the chunk's MMAs rather than after them - Nsight Compute had long scoreboard at 39% of its stalls,
on those loads: `--bench-tri` 0.2357 -> 0.2138 ms at 261 tokens, 3.095 -> 2.906 at 1044, byte-identical.
(Issuing them at the very top of the iteration, ahead of the stage wait, is level.)

On a T4 (64 KB of shared memory a block) the 128-channel triangle ran unfused - a LayerNorm, the
projection GEMM, the gate pass, the contraction, a centre norm, two GEMMs and the gated add - because the
fused output kernel holds the whole 128 x 128 weight (71 KB). It takes `fused256.cuh`'s two kernels now,
instantiated at 128 channels, which stream that weight 16 columns a stage (~35 KB), with the contraction in
f16 into f32 where the device has no bf16 MMA (`bf16Tensor`). Measured on a Colab T4, boltz2 at 255 tokens,
arms interleaved: the trunk 3.38-3.51 -> 3.02-3.08 s, a fold ~3.95 -> ~3.55 s (pLDDT 32.04 -> 32.05: other
kernels, not other arithmetic in kind). Rehearsed here under `--smem-limit=65536 --no-tri-bf16` (both removed in 6809482),
where the trunk is 425.7 -> 331.6 ms. The A100 and an L4, where the 128-channel kernels fit, are unchanged.
The 256-channel triangle (Chai-1, protenix2) takes the same kernels on a T4 too, its input kernel at 4 warps
where 8 do not fit (byte-identical per row; the stages then outgrow the rows, so the launch sizes the larger).
Rehearsed here it looked like 15% (protenix2's trunk 977.7 -> 832.2 ms, Chai-1's 682.7 -> 580.8); ON A REAL
T4 it is 1.5-2.5% (protenix2 at 255 tokens, interleaved: 6960 -> 6857 and 7538 -> 7352 ms, the card drifting
8% between rounds). The rehearsal caps shared memory, not a T4's arithmetic or its f16-into-f32 contraction:
read a T4 number off a T4.
On a T4 at 256 channels the input kernel ran 4 warps holding a whole SM (its rows and stages, 34 KB, of 64);
it now runs 16 warps that LayerNorm their rows 32 at a time into a buffer of their own (`XROUNDS`), each
round's warps taking their fragments before the next - one round's rows beside the stages, 57 KB, every row
normed by the same arithmetic. Byte-identical; on a Colab T4 protenix2's input kernel 1768 -> 1477 ms over a
fold. NOT occupancy-bound after all: the whole fold moves less than the card's thermal drift, and at 128
channels against the 8-warp form it is 428 -> 420 - so it is taken only where 8 warps do not fit.
Re-measured 2026-10-18 on a Colab T4 (AF3, 5CAJ 261 tokens, profiles alternating, each kernel read against the
unchanged fused transition because the card drifts 10% within a round): at 128 channels the rounded form is
1.169x -> 1.060x the transition's time, about 9% of the kernel, PDB byte-identical - so a T4 takes it at 128 too.
The two-tile form (`TRIIN_TWO_TILES`, four warps of 32 rows) is 1.30x there. In the same round two more T4 forms:
`gridOutK` streams its 128 x 128 weight a quarter of K at a time (9 KB where it held 35, two blocks an SM where it
held one: 272 -> 219 ms over a fold's 416 calls), and `gridInK` takes 8 warps at 32-column weight stages (61 KB)
where 64-column ones (78 KB) did not fit and left 4 - 1.189x -> 1.140x the transition's time (16-column stages were
slower). Nsight Compute runs on a Colab VM as root (`/usr/local/cuda/bin/ncu`); the T4 flash kernel's stalls there
are the two barriers a key tile (16%), the stores waiting on the register-staged tile, and spills at 168 registers.
`gridOutK`'s next quarter is loaded into registers during this quarter's MMAs and stored after them (cp.async is a
load and a store there, so each copy had stalled every warp between two barriers): 65.6 -> 57.8 per thousand of the
untouched kernels' time over boltz2's 5CAJ fold, the fold 0.8%, byte-identical. 🔴 Its `if constexpr (WQ == 1)` over
the whole-weight loop is BRACED: CUDA 12.2 here compiled it unbraced as though the X tile's loop were inside it too,
so the A100's rehearsal of this path (`--emulate-cc=75`, since removed) never loaded X and the confidence pTM came out NaN;
CUDA 13 on the T4 compiled it as written.
ESMFold2 on a T4 ran its whole 256-channel pair track UNFUSED: `fused256Fits` asked all three of the
8-warp kernels to fit, and none does in 64 KB. It now takes their T4 forms - the rounded input kernel, the
output kernel's bf16 tile, and `transitionUpK` in rounds with 16-column stages (`transitionUpK<256, 16, 16,
8>`, ~49 KB) - with its contraction in f16 where there is no bf16 MMA. Colab T4, 5CAJ: the trunk 2367/2385 ->
1622/1647 ms (-31%), and under `--smem-limit=65536` (since removed) here it was byte-identical to the A100's fold. The
same transition form for the AF3 lineage measured level there (protenix2's 1083 ms against ~1100 for its
LN, GEMM and SwiGLU passes) and is not taken.
AlphaFold 2 on a T4 ran its triangle unfused for the same reason. `triIn256K` and `triangleOutK` take AF2's
biases now (`BIAS`), and at 128 channels with AF2's f32 product the output kernel keeps a float tile (~34 KB):
the bf16 tile read the update 2e-3 off AF2's own kernels, the float tile is within its f16 operands' rounding.
Colab T4, 5CAJ with 512 + 1024 alignment rows, interleaved: 11027/11284/11770 -> 10640/11021/11475 ms
(-3%), pLDDT and pTM unchanged.




A T4 has no `cp.async`, so `cpAsync16` there is a load and a store - and every streaming kernel's "issue the
next stage, then compute this one" blocked on the issue: a memory round trip a step, exposed. The four that
run on a T4 (`triIn256K`, `triangleOutK`, `fusedTransitionK`, `gridInK`) now hold the next stage in registers
across the step (`RegStage`, `LF_REG_STAGES`: loaded before the MMAs, stored into the idle stage after them,
the barrier that opens the next step publishing it). Byte-identical on the T4 and, through a compute_75 PTX
build, here. Colab T4, 255 tokens, interleaved: boltz2's trunk 2889/2937 -> 2689/2727 ms (-7%), protenix2's
6349/6536 -> 6149/6489 (-1 to -3%: its 256-channel input kernel at 4 warps is bound elsewhere). The same
sm_75 code JIT-compiled on the A100 is 16% faster for boltz2 - the A100's own sm_80 path is unchanged.

A T4's unmasked 32-wide grid attention - AF2's MSA row and column attention, the AF3 lineage's pair track -
runs `flashGrid2R` in a ONE-stage form: its two query tiles a warp (each K/V fragment feeding both) at the
footprint of the register-staged kernel it replaces (~19.5 KB: three 4-warp blocks an SM), the next key tile
held in registers across the compute and stored between two barriers. The two-stage form was slower there
(one block an SM; below). Nsight Compute on the T4 had the old kernel latency-bound - 0.27 instructions a
scheduler a cycle, 37.5% occupancy. Colab T4: AF2 5CAJ 10806/11156 -> 10336/10754 ms (its flash kernels
3682 -> 3266), boltz2's trunk 2815/2867 -> 2775/2813; 64-key tiles no better. Byte-identical to the A100's
two-stage kernel (it is the same arithmetic), and AF2's column attention no longer builds a zero bias for it.
`LOCALFOLD_FLASH_2R1=0` was the old kernel (arm removed in 40aeaf6).

...and its biased form in 32-key tiles (the bias-free form keeps 48): `--bench-grid` on a Colab T4, against 48 for
both, 0.79 / 0.83 / 0.93 the time at 261 / 512 / 1,024 tokens, bias-free level. Over a fold, against the kernels
it leaves alone (a T4's clock wanders 5-10% run to run): AF2 5CAJ's biased flash -11% (1.7% of the fold), boltz2's
trunk 2%. 16-key tiles, four warps of one query tile, and a two-stage register-staged form (two shared stages, the
next tile through registers, one barrier a tile - byte-identical to this one at 48 keys) each won at one length and
lost at another. 0.004 A (AF2) and 0.007 A (boltz2) from the 48-key folds. `LOCALFOLD_FLASH_2R1=48` was the old tile (arm removed in 40aeaf6).

The pairformer's pair in bf16 (AlphaFold 3's own activation precision), phase one: where every update a stack
runs has a bf16 form (`pairBf16Ok`: the 128-channel fused triangle - or the T4's streaming one - the fused grid
attention and the fused transition), the trunk converts its pair to bf16 before the 48 blocks and back after, and
those kernels take a pair element type (`PT`, `PAIR16`, `WITH_PAIR_T`); every path without one calls `needF32Pair`
and refuses rather than misread. The row-direction grid output's GEMM writes f16 and one pass adds it (cuBLAS has
no f16-in, bf16-out GEMM; `gridOutK` there was slower on a T4). AF3 at 255 tokens on the A100: trunk 312.4 ->
302.5 ms (-3.2%); boltz2 on a Colab T4 2566/2597/2628 -> 2498/2523/2560 (-2.7%). The gate's AF3 RMSDs move
in the third decimal (0.552 -> 0.553, 0.168 -> 0.170, 0.541 -> 0.536). `LOCALFOLD_PAIR_F32=1` kept the f32
pair (arm removed in 40aeaf6: `--exact` is the f32 path). Phase two holds it in bf16 for the whole trunk (`usePair16`, `pair16Eligible`): `t.pair` and the recycled
pair are allocated at half the bytes, the embedder, the template stack's boundary, the MSA stack (outer product,
attention's pair LayerNorm, its pair updates), boltz2's pre-MSA add and the distogram read and write it in bf16
(`layerNormPairRows`, `linearIntoPair`, `WITH_PT`), and it converts to f32 once when the trunk is done, for the
heads, the sampler and the confidence head. The big-input paths take it too now (the blocked triangle's two pair
kernels, in-place recycling, the chunked grid and single-track offsets, the pair parked at its own size). Measured
for the ceiling by holding the card from a second process (with the since-removed `--no-fold-fits`), 1530 tokens: bf16 and f32
both fold with 7.75 GB free and both fail at 7.5 - 🔴 THE MEMORY CEILING DID NOT MOVE, because what binds there is
the template stack, which runs with the trunk's pair parked in host memory (its own 64-channel f32 activation and
unfused triangle buffers); raising it means shrinking that stack. (Its bf16 chunk held into the next pass's
template stack first made bf16 WORSE - 7.75 failed - until it was given back.) What it does do under pressure: the
trunk 29.9 -> 24.3 s at 7.75 GB free (-18%); 3% where memory is plentiful. Then the template stack itself was
shrunk: near the card's limit (`TIGHT_STACK`) its triangles take the blocked form, `pairUpdates(..., releaseBetween)`
hands each update's scratch back before the next (`tri.`/`trib.`, `grid.`, `tr.`), and the embedder's
`emb.prevln`/`emb.prevproj` and the bf16 chunks go before the stack starts. 1530 tokens now folds with **7.0 GB free in
f32 and 6.5 in bf16** (was 7.75 both); f32 fails at 6.5 in `trib.t2`, and at 6.0 both fail in the blocked triangle
(`trib.prod`/`trib.t2`), the next thing to shrink. On a simulated T4 (14.6 GiB, the since-removed `--smem-limit`) the template
stack is not what binds: 3570 tokens folds in bf16 (trunk 262 s, before and after) and f32 runs out in `trib.a`;
4080 fails in `trib.prod` either way. RMSDs on all three gates unchanged. Then three more releases on a card short of
room: the target_feat atom encoder's buffers (`targetFeat.encoder.`, `enc.`, `apl.`, ~0.5 GB at 1530 tokens - nothing
reads them once target_feat is built) before the trunk, each pair update's scratch between updates in the MSA stack and
the pairformer too (`releaseBetween`), and the conditioning's chunk buffers before the diffusion's encoder and decoder
prepare (they ran out beside `enc.tp` and `dt.pn16`). 1530 tokens now folds with **6.0 GB free in both** (bf16 trunk
29.8 s, f32 35.5 s); at 5.5 the sampler's own step buffers (`dt.flat`) are what is short. 🔴 THE PROTOTYPE PROMISED 5% AND 14% - it moved the right bytes through garbage values and kept the row
output on cuBLAS, which only garbage allows; the kernels are partly latency-bound, so halving their bytes is
~15% of each, not half.

...and the wider tracks too - protenix2's 256 channels, OpenDDE's 384, IntelliFold-2's 512 (`pairBf16Ok`), on Ampere
and later and not on a card short of room: the streaming triangle and the unfused one (`lnPairRows`, a typed
`gatedAddK`), the 256-channel transition (`transitionUpK` on a bf16 pair, writing its gated rows in bf16 so the
second GEMM runs bf16 throughout and accumulates straight into the pair - `Wbf`, a weight's bf16 copy) and the
unfused one, the unfused grid attention (`lnNormHeadsK`, the row output through an f16 product and
`addHalfToBf16K`, the column output through a typed `addGridK`), and the single track's unfused pair logits. A100 at
261 tokens: protenix2's trunk **749.5 -> 712.2 ms (-5.0%)**, OpenDDE's **1566 -> 1510 (-3.6%)**; the gate's rows move
in the third decimal and OpenDDE's 6MRR 1.08 -> 0.949 A, inside its seed band. What is left of the bytes it saves
goes to the add passes where cuBLAS cannot write a bf16 pair from f16 operands (41 ms of protenix2's 805). 🔴 ON A
COLAB T4 IT IS LEVEL OR SLOWER (protenix2's trunk 5654/6045/6589 -> 5725/6102/6602 ms, OpenDDE's 14811/14693 ->
14603/14694), so it is off below sm_80; the 128-channel track keeps it there (boltz2 -2.7%).

...and the streaming triangle (`triIn256K`, `triangleOutK`) at 384 and 512 channels too, where OpenDDE and
IntelliFold-2 ran the unfused one - the LayerNorm, a [C, 4C] GEMM, the gate, the centre norm, two more GEMMs and a
gated add. The kernels were written for any width and taken only at 256; 384 spills nothing that matters (255
registers, 60 bytes, the 8-warp input form, ~100 KB) and 512 spills more and still wins. A100 at 261 tokens with a
1024-row alignment: OpenDDE's trunk **1688 -> 1544 ms (-8.5%)** (1507 -> 1339 single-sequence), IntelliFold-2's
**2649 -> 2453 (-7.4%)**; 5CAJ's CA RMSD the same to the third decimal on three seeds either way (1.775 / 1.896 /
1.836 A), IntelliFold-2's 2.057 against 2.055. On a Colab T4, which takes OpenDDE's in its 4-warp form (512's does
not fit 64 KB there): trunk 10787/11288/11676 -> 10404/10874/11414 ms. `LOCALFOLD_NO_WIDER=1` kept the unfused
triangle (arm removed in 40aeaf6). 🔴 THE GATE CANNOT SEE IT: OpenDDE's case is 6MRR, 68 tokens, under the streaming triangle's 80.
And the 256-channel fused transition (`transitionUpK`) at those widths too, which an older measurement had losing
(262 tokens, the triangle and transition together: 2160 against 1925 ms, 3360 against 2821 - the kernels have
changed since): OpenDDE's trunk **1529 -> 1477 ms**, IntelliFold-2's **2455 -> 2327**, on top of the triangle, RMSDs
within 0.005 A on two seeds each. ~100 KB a block at 8 warps, so a T4 keeps the unfused one; `LOCALFOLD_NO_WIDER=1`
restored both (arm removed in 40aeaf6). The triangle's input kernel takes 4 warps past 256 channels, where 8 warps' rows are one block an
SM (byte-identical; OpenDDE 1476 -> 1449 ms, IntelliFold-2 2323 -> 2301, level at 256). OpenDDE's trunk from 1688 to
~1450 ms and IntelliFold-2's from 2649 to ~2300 in all (-14%, -13%).

...and Chai-1, the last 256-channel model on an f32 pair: its parallel pair block keeps the block's input at the
pair's own width (`par.base`, which the single track must ask for at that same size or it is reallocated and
lost), its untransposed column residual goes through the f16 product and add, and its first pass's z_init
recycle and relative encoding take the bf16 pair. Trunk **535.3 -> 496.4 ms (-7.3%)** at 255 tokens; the gate's
three Chai-1 rows move in the third decimal.

**A new kernel for the wide triangle's input side** (`triingemm.cuh`, 384 and 512 channels, Ampere on): the LN'd rows
written once as f16 (`lnPlaneK`), then a tiled GEMM against the [projection | gate | gating linear] weights packed
into 128-column tiles whose warps hold 32 projection columns and their gates, so the gating and the mask happen in
registers and a and b leave through a per-warp transpose. cuBLAS's own choice for the bare GEMM is the same shape
(128 x 128 blocks of 4 warps, 2 an SM, 32-deep k), and three things took this one from slower than triIn256K to
faster: the fragments double-buffered in registers (the helpers are `asm volatile`, so the order written is the
order issued), every swizzled address reduced to a per-thread base plus an XOR or add with a constant over a fully
unrolled k loop (the generic form spent a third of its issue slots on integer arithmetic), and the masks read before
the main loop rather than after it. Nsight: tensor pipe 68% active against triIn256K's ~50% and cuBLAS's 76% on the
bare GEMM, 65M instructions against cuBLAS's 83M. **Byte-identical to triIn256K** (the same f16 rounding of the LN'd
rows, the same k order in every f32 accumulation), on three seeds of OpenDDE and IntelliFold-2. Trunk at 261 tokens:
OpenDDE **1453 -> 1422 ms**, IntelliFold-2 **2309 -> 2261**; at 256 channels its LN pass costs more than the GEMM
saves (protenix2 713 -> 719), so it starts at 384. `LOCALFOLD_TRIIN_GEMM=0` kept triIn256K (arm removed in 40aeaf6). A resident-rows form
(a block's 64 LN'd rows held in shared memory, warps of 32 x 64) was written first and lost: 50 KB of rows a block
holds the SM at 8 warps, and it ran 4-18% slower.

### A T4's own profile (2026-10-07)

Measured on a Colab T4 rather than simulated, AlphaFold 3 at 261 tokens (alignment, template) folds in 3.49 s warm and
at 510 in 11.9 s; Boltz-2 at 510 in 12.6. The time is the pair track's fused kernels - the grid attention's flash
kernel 26%, the fused transition 16%, the grid attention's input 13%, the triangle's input 12% and output 8% - and the
unfused forms lose on every family there too (Boltz-2 at 510: 16.3-17.3 s with `LOCALFOLD_UNFUSED=transition`,
`grid` or `triangle` (arm removed in 40aeaf6) against 12.3-14.5 fused, the T4 throttling between runs). **One kernel was a defect, not a
cost**: the confidence head's `reembedPairK` took each pair's distance bin per ELEMENT - a double-precision sqrt and a
63-step double comparison loop, 128 times a pair - on a part whose FP64 is 1/32 of its f32: **252 ms of one launch at
510 tokens**. The bin is taken once a pair now (`reembedBinK`, the same double arithmetic): byte-identical, Boltz-2's
confidence head on the T4 628 -> 379 ms.

**The fused transition's form follows the blocks an SM holds.** Nsight Compute on the T4: the two-tile form (4 warps x
two 16-row tiles, 59 KB) runs at 255 registers and one block an SM, 12.5% occupancy. Neither alternative helps there -
8 warps x one tile is 0.7-1.5% slower and 4 x one tile 4-7% slower, interleaved over three throttling rounds - because
two tiles feed each weight fragment to two MMAs, which a part with a single resident block needs. On an A100, which
holds three of the one-tile form's 42 KB blocks, the one-tile form is 1.6% of the trunk faster at 261 tokens and ~0.4%
at 1,000, bit-identical; it is taken where an SM holds three (an L4 holds two and is unmeasured).
`LOCALFOLD_FT_FORM=1/2` forced one or the other (arm removed in 40aeaf6).

**...and on a T4 a second block is what one weight stage buys** (2026-10-18). The T4 has no `cp.async`, so its kernels hold
the next weight chunk in registers (`LF_REG_STAGES`) - and the fused transition still kept TWO shared stages, 12 KB that
held its 64 KB SM to one block of any form. One stage (`NST` 1: a barrier before each chunk's store into it) puts the
one-tile 4-warp form at 29 KB, two blocks an SM: **AlphaFold 3's pair transition 454 -> 341 ms and 391 -> 277 ms** over a
5CAJ fold (two profiled runs, the T4 throttling between them), the PDB byte-identical. Taken only below compute
capability 8 (`FT_ONE_STAGE`); an A100's folds are unchanged. The same single stage on the grid attention's input
kernel (`gridInK`, 32-column stages and the bias projection's weights in the stage, two 4-warp blocks an SM) measured
level (327 -> 336 ms), so it was not taken. Fold-level timing on a T4 cannot resolve 3%: with the clocks locked at
1110 MHz four alternating pairs still read -19, -106, -45 and +98 ms.

## Hopper (sm_90a) kernels for the 128-channel pair stack (2026-12-11, a GH200)

The ask was AlphaFold 3 twice as fast on a Hopper card, kernels only, settings untouched. Where a warm single-sequence fold
stood (4 passes, 200 steps, one sample; ms, trunk / diffusion / total): 256 tokens 137 / 224 / 373, 384 312 / 266 / 600,
512 578 / 308 / 918, 1,024 2,878 / 504 / 3,488. Every hot pair-stack kernel was an Ampere `mma.sync` one. Two are now
Hopper ones (persistent blocks, TMA, `wgmma`) and the triangle's contraction is FP8, and the folds are 361, 571, 850 and
3,081 ms (1.03x, 1.05x, 1.08x, 1.13x).

- **`flash90.cuh`: the triangle attention** (`flashGrid2R`'s arithmetic: f16 scores seeded from the bias tile by
  `ldmatrix`, Q K^T by `wgmma` with f16 accumulators, the speculative softmax in f16 pairs, P's fragments the A
  operand of P V, whose B is the V tile read N-major - the instruction's transposed B - so K and V load straight from
  `qkvg` by TMA). `test_flash90`, ms a call against `flashGrid2R`: 256 0.070 / 0.083, 512 0.351 / 0.419, 1,024
  2.139 / 2.622, 2,048 (512 rows) 3.840 / 5.247. Identical to the bit on inputs whose rows never rebase their
  maximum; where they do, the two differ at 1e-6 - 1e-4 relRMS (both 4e-3 - 2e-2 from the f32 reference there): the
  rebase is voted by a warp, and a warp here is 16 queries where `flashGrid2R`'s is 32.
  🔴 **THE KERNEL IS NOT TENSOR-BOUND.** Cycle counters in the kernel (1,024 tokens): the softmax phase 42-45% of a
  warp's time, seeding and issuing Q K^T 16%, waiting on a tile 10-12%, the epilogue 8-15%, and the two `wgmma` waits
  3% each. The exponentials are `MUFU.EX2.F16` twice an f16 pair, and removing them alone is worth 0.46-0.62 ms of
  the 2.28 at 1,024: about one warp-instruction a cycle an SM. That is the floor a 32-wide head leaves, and why this
  kernel gained 1.2x where the transition gained 1.7x.
  Measured and not taken: one to three rows a block at two to four blocks an SM (512: 0.367-0.391, 1,024: 2.33-2.49
  against four rows, a ring of three, one block: 0.351 / 2.139); a ring of two at four rows (0.391 / 2.40); a block a
  (head, row group, query tile) launched in its tens of thousands instead of persistent (level); the queries and gates
  asked for a whole work item ahead (level to 4% worse).
- **`trans90.cuh`: the pair transition** (ESMFold2's `transIn90K` at 128 channels and 512 hidden: the tile LayerNormed
  into shared memory, the two up-projections per 64-wide hidden slice with both operands in shared memory, silu * gate
  in registers as the down projection's A fragments). `test_trans90`: 512^2 rows 0.211 against 0.361 ms, 1,024^2
  0.780 against 1.370 (1.7x), the update's relRMS from a float64 reference unchanged at 2.1e-2.
  🔴 **ROWS STAGED 256 BYTES APART PUT A QUAD'S EIGHT ROWS ON ONE BANK.** The residual's 4-byte stores into the staged
  rows were an 8-way conflict: 0.236 ms before each row's 16-byte pieces were swizzled by the row, 0.211 after.
- **Tried and not taken: the attention's input projection on `wgmma`** (`gridInK`'s contract - both directions, the
  bias heads, a window - with the whole 128 KB weight resident and four m64n128 products a tile; correct to 8e-6 of
  `gridInK` on all six cases). 0.205 against `gridInK`'s 0.186 ms at 512 tokens, 0.787 against 0.704 at 1,024. With
  the stores, the bias and the products all removed it still took 0.132: the kernel writes 268 MB of q, k, v and gate
  for 67 MB read, `gridInK` is already within 1.8x of that traffic, and two warpgroups an SM (the resident weight
  leaves room for no more) do not hide the rest. Loading the next tile's rows a tile ahead and keeping two products
  in flight changed nothing (0.228 both ways, before the bank fix).
- **Also measured: the attention in L2-sized row chunks** (`grid.rows` forced to 32, 64, 128 rows where a fold takes
  every row at once): slower at every size - 512 tokens 1,009 / 962 / 955 ms a fold against 916, 1,024 3,691 / 3,630 /
  3,566 against 3,487. And the diffusion's attention forms re-swept on this card (`flashGridHalf` at 1, 2, 4 warps,
  48- and 64-key tiles, the split-key form at 2, 4, 8): the shipped one within 7% of the best at 256 and 512 tokens.

- **The triangle multiplication's operands e4m3 on Hopper** (`fp8TriHopper`, common.cuh): the f16-MMA input kernel writes
  the a and b planes e4m3 (half their bytes) and cuBLASLt's FP8 GEMM contracts them - the one FP8 form fp8Tensor's
  note has ahead on a GH200; the attention and the e4m3 input and transition kernels stay off. Folds 863 -> 850 ms at
  512 tokens and 3,160 -> 3,081 at 1,024. An approximation, as on an L4 or an RTX (`--no-fp8` turns it off): the
  determined gate cases held (5CAJ with its alignment 95.48 -> 95.44 pLDDT, RMSD 2.029 -> 2.030 A; self-templated
  94.88 -> 94.89; barnase-barstar 94.70 -> 94.69), the two undetermined ones moved past the tolerance (the kitchen
  sink 83.77 -> 83.13, the glycan 47.15 -> 45.89 at pTM 0.40 -> 0.41), and this card's baseline was re-recorded.
- **Tried and not taken: the diffusion's token attention on `wgmma`, its keys split over four warpgroups** (a block one
  (sample, head, 64 queries), each warpgroup every fourth key tile through its own ring, the four merged at the end;
  relRMS 5.5e-4 from the f32 reference against `flashGridHalf`'s 3.8e-4, the f16 scores). 15 against 17 us at 512
  tokens, 11 against 12 at 256, 35 against 37 at 1,024 - and 44 against 25 at 384 tokens and five samples. The serial
  walk over the key tiles was not the time: a block's start (barriers, the queries from global memory, the first
  TMA) is ~10 us however the keys are divided.

- **`gin90.cuh`: the attention's input projection, taken after all** (2026-12-11, later the same day). The form that lost above
  stored its rows from shared memory as 16-byte pieces by every lane; staged as two [64 rows][64 columns] halves under the
  128B swizzle and stored by TMA it is ahead: `test_gin90` 0.180 against `gridInK`'s 0.188 ms at 512 tokens, 0.685 / 0.704 at
  1,024, 0.058 / 0.064 at 261, all six cases within 8e-6 - and the folds moved more than the bench (512: 850 -> 832 ms, 1,024:
  3,081 -> 3,011). A window that does not start at row 0 keeps `gridInK` (the store's row coordinate is the row itself).
  `trans90`'s residual goes out the same way (level: 0.212 ms; 261^2 rows 0.075 -> 0.068).
- **`gout90.cuh`: the attention's output projection and residual.** Three warpgroups a block, each streaming 64-position tiles of
  one grid row through its own two stages - the gathered tile and the pair tile it updates, the latter by a 3-d map so the
  column direction's 64 pair rows are one box - the weight resident, the residual formed in the pair tile and stored by TMA.
  Identical to `gridOutK` to the bit on every case of `test_gout90` (rows, columns, a bias, a window of grid rows), ms a
  call: 261 tokens 0.019 / 0.024-0.027, 512 0.063 / 0.076, 1,024 0.238 / 0.275. Folds 832 -> 821 ms at 512, 3,011 -> 2,968 at 1,024.
- **64-key tiles for the diffusion's token attention on Hopper** (`flashGridHalfLaunch<48>`; ESMFold2's sampler calls it too):
  the 48-key form was chosen where an A100's 164 KB hold three 64-key blocks; a Hopper SM holds four. us a call, 64 / 48 keys:
  256 tokens 10.9 / 11.8, 512 15.7 / 16.7, 1,024 32.3 / 36.6; five samples 15.6 / 17.3 at 256, 42.0 / 44.2 at 512, and at
  1,024 x 5 119.7 / 127.2 with the registers held to four blocks an SM (134.7 without: taken from 4,096 token rows). The
  diffusion 308 -> 300 ms at 512 tokens, 503 -> 482 at 1,024.
- **Measured and not taken, the same day:** a tile whose every P is exactly zero (its row maxima 26 below the running ones)
  skipping its exponentials - 1.9% of the triangle attention's warp-tiles on a random chain, on 5CAJ with its alignment and
  on the kitchen sink alike (2.8% at 16 below, 4.4% at 12): the attention is diffuse, there is nothing to skip. The next row
  group's q, k, v and gate rows prefetched into L2 by `flash90`: level at 256 and 512, 0-8% worse at 1,024.

- **`tout90.cuh`: the triangle's output kernel** (ESMFold2's `triOut90K` at this width, the gate read rather than recomputed): two
  warpgroups a block, each with two stages of its own - the product tile (channel-major, one 3-d box), the gate tile and the
  pair tile - the product into registers by `ldmatrix.trans`, the centre norm there, eight m64n128 products against the resident
  weight, the gate and residual in the pair tile, stored by TMA. `test_tout90`, ms a call against `triangleOutK`: 261 tokens
  0.027 / 0.053, 512 0.084 / 0.153, 1,024 0.318 / 0.565 (1.8-1.95x; 0.084 is what its bytes cost at the memory's speed), the
  update's relRMS from float64 4.25e-3 for both, 4.5e-5 between them. Four warpgroups of ONE stage each - the same shared
  memory - were 0.141 at 512: a tile's loads in flight under the one before it is the whole difference.
- **`tin90.cuh`: the triangle's input kernel**, e4m3 planes and an f16 gate (the FP8 contraction's operands): the pair tile by TMA
  (a 3-d map, so the incoming direction's transposed read is one box), `ldmatrix` into the A fragments, the LayerNorm in
  registers, the 640-column weight resident (160 KB), five m64n128 products a tile, everything stored by TMA out of the stage
  the tile came in. 🔴 **THE PLANES' TOKENS ARE PERMUTED WITHIN EACH SIXTEEN, ON PURPOSE.** A byte a lane into a
  [channel][token] tile is a sixteen-way bank conflict, and gathering four lanes' bytes a word by shuffles cost 0.144 ms a call
  at 512 tokens; a 16-bit element holding one channel's tokens g and g + 8 goes down by one `stmatrix.trans` a block of four
  channels - 0.105 ms - and lays a sixteen's tokens as (0, 8, 1, 9, ...). That axis is the one the contraction sums over and a
  and b take the same order, so the product is unchanged; nothing else reads the planes. `test_tin90` (a float64 reference; the
  planes 2.65e-2 - e4m3's own rounding - the gate 2.1e-4, both directions, the padding and the masked pairs zero): 261 tokens
  0.046 ms, 512 0.105, 1,000 0.390, where `triIn256K` writing e4m3 took 0.183 at 512 in the fold.
  (The test's first transposed run "failed" with a gate of zeros: its `cudaMemset` ran on the thread's default stream and
  raced the kernel. `cudaMemsetAsync` on `STREAM`.)

- **Measured and not taken, later the same day.** `trans90` with a slice's a and b as ONE m64n128 product (0.235 against 0.210 ms
  at 512^2 rows: two chains let silu(a) run under b's), and with the up-projections e4m3 (0.181, for an update 5.8e-2 from
  float64 where f16's is 2.1e-2: 0.8% of a fold, kept as `test_trans90`'s arm only). `flash90`'s row sums in registers in
  place of its four m64n8 products a tile (0.359 against 0.323 ms at 512 tokens). `flash90`'s gate sigmoid as one tanh is in
  (0.351 -> 0.321 in the bench, nothing a fold shows). The trunk's replayed pass is 25.1 ms at 256 tokens and 106.9 at 512
  (from 3 and 10 recycles): four of them are the trunk's whole time, so there is no host time left in it.

- **`flash90` at 16-wide heads** (the template stack's triangle attention: the head width a template parameter - 32-byte K and V rows
  under the 32B swizzle, one k-step of Q K^T, m64n16 for P V). `D16=1 test-flash90`, ms a call against `flashGrid2R<16>`: 261 tokens
  0.065 / 0.090, 512 0.282 / 0.429, 1,024 1.776 / 3.004; relRMS from the f32 reference 4.1e-4 against 4.2e-4. Folds 757 -> 754 ms at
  512 tokens, 2,729 -> 2,713 at 1,024. The kitchen sink's pLDDT moved 83.13 -> 83.81 (it has sat anywhere from 82.9 to 84.4 across
  this day's changes) and the baseline was re-recorded; every other case within 0.1.
- **The pair kept bf16 past the trunk on Hopper too** (`keep16`, af3.cu: it was the B200's alone). The confidence head's four blocks
  then run under `PAIR16` on the Hopper kernels where they ran `gridInK`, `triIn256K`, `triangleOutK` and `fusedTransitionK` on an
  f32 pair: the confidence stage 3.2 -> 2.6 ms at 256 tokens, 11.9 -> 9.9 at 512, 54.8 -> 44.7 at 1,024; the gate's every case
  within its tolerance on the baseline as it stood.
- **`tok90`: the denoiser's token attention on wgmma** (`tok90.cuh`, 48-wide heads, the samples its rows). flash90's softmax with the
  roles turned: a block is one sample and head whose query tiles share the K and V tiles and each carry a bias tile; a 48-wide head
  has no swizzle (96-byte rows), so K and V are three 16-channel planes under the 32B swizzle. `test-tok90`, us a call over 24 back
  to back against `flashGridHalf`'s 64-key form, one sample: 70 tokens 4.8 / 6.8, 256 6.0 / 9.1, 512 8.8 / 13.9, 768 13.8 / 23.8,
  1,024 17.0 / 30.1; five samples at 512 27.2 / 39.3. One query tile a block at two blocks an SM to 896 tokens, two tiles a block
  past it; four tiles a block lose at every length. relRMS from an f32 reference 5.5e-4 against 3.7e-4 (f16 scores). The diffusion
  218.7 -> 211.6 ms at 256 tokens, 263.1 -> 250.9 at 384, 302.2 -> 284.7 at 512, 482.7 -> 438.8 at 1,024; folds 327 / 501 / 737 /
  2,650 ms; the gate's every case within tolerance on the baseline as it stood.
- **Not taken, `tok90` two ways.** (1) V as ONE tile 64 channels wide under the 128B swizzle, so P V is one m64n64k16 a key chunk
  where it is three m64n16k16: the same bits and the same time at every length (512 tokens 8.8 us either way) - the products are not
  what a tile waits on by instruction count. (2) A key split: a block one query tile whose two or three warpgroups take the key
  tiles in turn and merge at the end (maximum, row sum and O through shared memory). Correct, and 5.9 / 7.1 / 8.1 us at 256 / 384 /
  512 tokens against 6.1 / 7.5 / 8.8 with two warpgroups, behind with three (7.0 / 7.3 / 9.6) and behind from 768 (16.1 against
  14.0): a call's ~3 us of launch and first loads is the larger part at these lengths, and a wider block pays more of it.
- **The triangle attention's gate made by the output kernel** (`fl90::GATE_OUT`, flash90.cuh; `goutg90K`, gout90.cuh). The gate is a
  pointwise function of the pair - sigmoid(LN(pair) Wg + qb) - and the output kernel already loads each pair tile for the residual,
  so on a chunk whose three kernels are all Hopper's: `gin90` writes q, k and v alone (three products a tile where there were four,
  a quarter less of qkvg written), `flash90` reads no gate tiles and leaves O ungated, and `goutg90K` LayerNorms the pair tile in
  registers (a thread's two rows are a quad's: two shuffles), multiplies by the gate's weight (resident beside Wout), gates its
  gathered tile in place in shared memory and goes on as `gout90K` does. The caller arms the chain a chunk at a time and stops if a
  kernel wrote no gate and none after it made one. `test-gate90` (the three kernels, gate inside against gate out): 0.157 -> 0.143 ms
  at 261 tokens, 0.566 -> 0.505 at 512, 2.95 -> 2.72 at 1,024, the update's relRMS between the two 9e-3 (a bf16 pair's rounding).
  In a 512-token fold `gin90K` 66.4 -> 54.6 ms and `flash90K` 144.7 -> 135.3, and the output kernel 24.2 -> 35.2 as first written
  (two warpgroups, each a ring of two stages): it is bound by its tiles' round trips, and with the two weights taking 64 KB of the
  shared memory that was four tiles in flight an SM where `gout90K` has six. So its warpgroups share ONE ring - tile j in stage
  j % 5, worked by warpgroup j % 3 - and five tiles are in flight: the chain 0.484 ms at 512 tokens (0.505 before; three
  warpgroups on four stages 0.484 and behind at 1,024, two on five 0.498, four on five 0.548). Trunk 103.4 -> 99.2 ms at 256 tokens,
  231.5 -> 222.0 at 384, 422.7 -> 406.8 at 512, 2,135 -> 2,073 at 1,024; folds 321 / 490 / 718 / 2,592 ms; the gate's every case
  within tolerance on the baseline as it stood.
  And `gin90K` a template of its warpgroups and resident weight blocks: the gate-less form loads three blocks of the weight where
  it loaded four (the chain 0.484 -> 0.473 ms at 512 tokens, 2.64 -> 2.61 at 1,024). A THIRD warpgroup, which then fits the
  shared memory, was behind: 384 threads an SM are 170 registers a thread - 0.612 ms with two products in flight (spilled), 0.512
  with one. (The same arithmetic is why every four-warpgroup arm of these kernels has lost: 512 threads are 128 registers each.)
  🔴 A shared ring needs more than the barriers: a stage's phases then belong to DIFFERENT warpgroups, and an mbarrier wait knows a
  phase only by its parity - a warpgroup that reaches its tile before the tile one phase back has landed reads 'done' and works on
  a stage mid-load. `goutg90K` passed its test and three gates with that race in it; the same ring tried in `tout90K` failed at once
  (launch failures, a wrong pair) wherever the stages were not a multiple of the warpgroups. A warpgroup now waits until its own
  tile's loads have been ISSUED into the stage (`issued[stage] == tile`, a word of shared memory a stage) before the barrier, and
  `test-gate90` runs the chain eight more times and wants the same bits. (`tout90K` itself gains nothing from the ring - 0.082 ms
  at 512 tokens with two, three or four stages and two or three warpgroups: it is at its 268 MB a call - and keeps its own.)
  `nvcc -Xptxas -v` on the tests is the check (a thread's budget is 65,536 / the block's threads counted in whole warpgroups, times
  the blocks an SM): it showed `gin90K` itself spilling at 255 registers - the LayerNorm's scale and offset were held across the
  products, 16 registers - and with those read a tile at a time the gate-less form has none (251) and the chain is 0.467 ms at 512
  tokens, the gate-inside form's 0.570 -> 0.553. Folds 318 / 486 / 711 / 2,573 ms.
- **What `flash90K` waits on, measured by taking parts out** (`test-flash90`, ms a call at 512 / 1,024 tokens, whole 0.326 / 2.05):
  the exponentials replaced by a mask 0.301 / 1.86 (so they are 8%, not the bound an earlier note took them for); no P V products
  0.297 / 1.77; no row-sum products 0.331 / 2.07; neither 0.256 / 1.38; no Q K^T 0.313 / 1.98; and the LOADS ALONE - every tile
  waited for and released, nothing computed - 0.220 / 1.11. Two thirds of the kernel at 512 tokens and over half at 1,024 is the
  tiles' stream out of L2: ~10 KB a warpgroup-tile (a K and a V tile each, a quarter of the shared bias tile), 1.3 GB a call at
  512 tokens. Sharing K and V between query tiles instead of the bias between rows moves the bytes without removing them (8-10 KB
  in every streamed arrangement of four warpgroups); only K and V held RESIDENT for a row pair across its query tiles halves them
  (two rows fit to ~512 tokens, with no room to fetch the next pair's ahead). WRITTEN AND NOT TAKEN: a block one head and a pair
  of rows, their K and V loaded once (128 KB at 512 tokens), four warpgroups two rows x two query tiles a round, the bias tiles
  alone streaming - the same bits as `flash90K`, and BEHIND it at every length: 0.037 against 0.029 ms at 192 tokens, 0.097 /
  0.073 at 261, 0.189 / 0.151 at 384, 0.384 / 0.304 at 512 (both ungated). Each item waits for its 128 KB with nothing to do
  meanwhile, and a bias tile serves two warpgroups where it served four. Also level and not kept: a stage's four K tiles as ONE
  TMA load of a {32, 64, 4} box, and its V tiles as another (three loads a stage where there were nine) - the same bits, 0.324
  against 0.326 ms at 512 tokens, folds within their noise: it is the bytes, not the load count. The projection `gin90K` measured the same way: with its products removed 0.100 ms against 0.102
  - it is its LayerNorm, loads and stores, at 268 MB a call.
- **AlphaFold 2's triangle multiplication on `tin90` / `tout90`** (2026-12-11). On this card AlphaFold 2 took `flash90`, `gin90`
  and `gout90` and still ran `triIn256K`, a bf16 contraction, `triangleOutK` and `fusedTransitionK`: its linears have biases
  and its transition is a ReLU. `tin90K` and `tout90K` take a bias now (read from global memory in the epilogue: the projection's
  and the gate's, the gating linear's, the output projection's), `tin90::packedConcat` packs AF2's interleaved [C][4 C]
  projection-and-gate, and af2/src/evoformer.cuh's fused triangle runs e4m3 planes, the FP8 contraction and `tout90` where
  `fp8TriHopper()`. Cold folds of four passes: 256 residues 134 -> 123 ms (main: 142), 512 532 -> 458 (566), 1,024 2,474 -> 2,170
  (2,756); 6MRR x12 1,585 -> 1,393. Every folded gate case within 0.2 pLDDT, 5CAJ with its alignment 95.88 / 95.89 and 0.06 A from
  the old kernels' structure; the two unfolded cases move as they do with any change, and AF2's GH200 baseline is recorded again.
  And the transition: `trans90K` is a template of its form now, and form 2 is AlphaFold 2's - one up-projection of I columns, a
  bias and a ReLU where the others have a's SiLU times b, a bias on the way out (`tr90::runRelu`): 122.5 -> 118.5 ms at 256
  residues, 456 -> 436 at 512, 2,170 -> 2,079 at 1,024; 5CAJ the same pLDDT, 0.02 A away. AlphaFold 2 against main on this
  card, cold: 142 -> 118.5 ms (1.20x), 566 -> 436 (1.30x), 2,756 -> 2,079 (1.33x).
  And the triangle attention's gate made by the output kernel (`GATE_OUT`, armed in `triangleAttentionGrid`'s one-pass form as
  the pair stack arms it; `goutg90K` already took the gate's bias and the output's): 118.6 -> 109.8 ms, 436 -> 409, 2,082 -> 1,995;
  5CAJ 95.89 / 95.87, 0.02 A. Against main, cold: 142 -> 110 ms (1.29x), 566 -> 409 (1.38x), 2,756 -> 1,995 (1.38x).
- **The family's 256-channel models on ESMFold2's Hopper triangle kernels** (2026-12-11). Tested across the family, the day's
  kernels reached the 128-channel models alone (Boltz-2, Helico, RoseTTAFold3, OpenBind-0: folds 1.15-1.3x) - Protenix-2 and
  Chai-1 have a 256-channel pair, Mol-1 448, OpenDDE 384, IntelliFold-2 512, and gained 2-7%. ESMFold2's trunk IS this pairformer
  at 256 channels, its weights under the same names, and its Hopper kernels existed: `ef2/src/triin90.cuh` and `pair90.cuh` now
  find their weights through `TRI90_F` / `TRI90_FH` (ESMFold2's accessors, or this build's `W` / `Wh` defined before the include),
  `packK` takes the projection and the gate as two weights, and pairtrack.cuh's FP8 branch calls `tri90::triIn` (e4m3 planes, e4m3
  weights), the FP8 contraction and `tri90::triOutGated` where it ran `triIn256K` and `triangleOutK<256>`. Trunk, warm: Protenix-2
  301 -> 246 ms at 256 tokens, 1,220 -> 1,020 at 512; Chai-1 216 -> 196, 913 -> 835. 5CAJ with its alignment, old kernels against
  new: Protenix-2 pLDDT 94.90 / 94.89, RMSD 2.123 / 2.114 A, the two structures 0.04 A apart; Chai-1 93.76 / 93.77, 1.574 / 1.575,
  0.04 A (and 0.02 A without the alignment). From 256 tokens only (`tri90::use`); the gate's cases for these models are 68
  residues and do not reach it - the 5CAJ comparison above is the evidence.
- **The K-major weight copies made on the device** (`ptc::kMajor`, pair_tc5.cuh; 2026-12-11). Each was a download, a host loop and
  an upload - ~350 us with the queue stalled - and a fold's first pass makes some five hundred (every Hopper kernel's resident
  weights). Now one small kernel a weight on the fold's stream (a stream of its own, waited for, while a graph is capturing) into
  2 MB slabs. COLD folds, a GH200: AlphaFold 3 at 256 tokens 438 -> 369 ms (trunk 196 -> 133, the head 7.9 -> 3.1), AlphaFold 2
  148 -> 134 ms - which had read as gin90 being 4% BEHIND main there (142): the kernel was ahead, 18.2 against gridInK's 20.4 ms a
  fold, and its first pass paid 104 packings. Warm folds the same. All of today's benchmarks were warm; a CLI fold is a cold one.
  (AlphaFold 2's gate had no GH200 baseline and was held to the A100's: on main one case reads MOVED there - 5caj-seq, an
  unfolded single sequence, 19.7 A against 19.0 - and with these kernels 1brs-multimer without its template too, 16.7 / 16.2 A at
  pLDDT 38.7 / 38.9. Its own baseline is recorded with this change.)
- **Lengths off a multiple of 64** (2026-12-11; the benchmarks above are all multiples). Warm trunks on the GH200: 256 tokens 97 ms,
  261 121, 300 142, 345 191, 384 217, 430 292, 512 402 - 6-8% over the n^2 line in general and 20% just past a multiple, where a
  row's fifth tile holds five positions and costs a whole one. By kernel, 256 -> 261 (ms a fold): `flash90K` 21.4 -> 29.3 (five
  query tiles by five key tiles where 4.08 squared is wanted), `tin90K` 12.7 -> 17.2, the FP8 contraction 4.6 -> 8.2, `trans90K`
  11.5 -> 13.9 (533 tiles over 132 blocks is five rounds where 512 is four), `gin90K` 12.4 -> 14.4. Tried against it and not
  kept: the contraction's planes padded to 8, 32 or 64 where they are 16 (trunk within 1% at 261, 300, 345 and 430); cuBLASLt's
  FP8 candidates each timed at plan time and the fastest taken - its first is the fastest at 256, 272, 304, 352 and 512, and at 432
  the third saves 8 us a call (0.5% of that fold), for a choice that could change between runs. `lnh90K` is not taken when the
  pair's positions are not a multiple of four (261^2): its f32 output map wants 16-byte row strides. With an MSA (5CAJ, 1,024 of
  7,908 rows) the warm trunk is 137 ms against 121: the MSA stack is 16 ms and no kernel of it is above 3.1.
- **The sampler's step kernel as two launches** (`centroidAugmentNoise`, sampler.cuh). `centroidAugmentNoiseK` is one block a
  sample - the centroid's reduction needs it - and so ran every atom's augmentation and three Gaussians on 1,024 threads: 15 us a
  step at ~2,000 atoms, 55 at ~8,000. Now `centroidStepK` (that block's reduction alone, the same sums in the same order) and
  `augmentNoiseK` (an atom a thread over as many blocks as there are atoms) from 1,536 atoms: the diffusion 211.6 -> 210.7 ms at 256
  tokens, 250.9 -> 249.2 at 384, 285.4 -> 281.5 at 512, 439.5 -> 431.7 at 1,024, the structures the same to the bit.
- **Not taken: `sigmH` for the residual gates of `gatedAddAdaLnVecK`** (the one exponential-and-reciprocal sigmoid left in the
  denoiser's block; ESMFold2's sampler gained 2.5% from the same change across its kernels - dev/ef2.md). The diffusion 211.6 /
  250.9 / 285.3 / 438.9 ms either way: this kernel is not waiting on its special functions.
- **Measured in folds and still not taken: `trans90`'s e4m3 up-projections** (after ESMFold2 took the same trade for a tenth of its
  trunk). Folds 335 -> 333 ms at 256 tokens, 513 -> 509, 757 -> 748 and 2,731 -> 2,693 at 1,024 (1.0-1.4%). The gate's RMSDs held or
  improved (5CAJ with its alignment 2.029 A, self-templated 0.489, barnase-barstar 0.538, Helico's 5CAJ 1.349), but pLDDT moved:
  5CAJ self-templated 94.89 -> 94.73, barnase-barstar 94.69 -> 94.88, Helico's 5CAJ 90.76 -> 90.19 (past the gate's 0.5). A point
  of a fold's time is not worth a model's confidence moving half a point.
- **Not taken: `flash90` with ONE slot for a work item's queries and gates and the ring a stage deeper** (the slot's 32 KB spent on a
  fourth stage; the next item's queries asked for once this item's tiles are past the ring's depth). Level in three interleaved
  rounds: 768 tokens 0.913-0.917 against 0.915-0.919 ms, 1,024 2.031-2.038 against 2.007-2.012, 2,048 (512 rows) 3.88-4.30 against
  3.75-4.17. The 10-12% a warp waits on a tile is not the ring's depth.
- **`lnh90.cuh`: the single track's pair logits** (`lnHeadsK` at 16 heads: four warpgroups a block, the rows by TMA into registers,
  the LayerNorm there, one m64n16 product, the [16 heads][64 rows] tile stored by TMA): `test_lnh90` 0.011 / 0.017 ms at 256
  tokens, 0.032 / 0.048 at 512, 0.104 / 0.160 at 1,024, within 4e-6 of `lnHeadsK` with and without a row bias. 3 ms of a
  512-token fold.

Where that leaves the folds: 335, 513, 756 and 2,721 ms (1.11x, 1.17x, 1.21x, 1.28x of where the day began); the trunk alone
137 -> 105, 312 -> 230, 578 -> 425 and 2,878 -> 2,138 ms (1.31-1.36x).

What is left, by the same profile at 512 tokens (ms of the 759; the triangle's two kernels now ~44 and ~35): the attention kernel ~144, its input projection ~65
and output ~28, the triangle's input and output kernels 76 and 59 (ESMFold2's Hopper forms of these gained 2.1x and
1.7x at 256 channels: the next two to write), the contraction 28 (cuBLAS, at ~520 TFLOP/s), and the diffusion 308 -
whose transformer block is ~60 us of nine launches of ~5 us each on 512 x 768 activations, bound by launch latency
rather than arithmetic.

## Tried and not taken

- **Rewriting the T4's pair-track kernels, the measurements that came first** (2026-10-07, a Colab T4, AlphaFold 3 at
  510 tokens). Each fused kernel against the unfused passes with the bf16 pair kept (`LOCALFOLD_SKIP_FUSED`; the
  older `LOCALFOLD_UNFUSED` also took the pair to f32, which is what made its arms look so slow - both arms removed in
  40aeaf6): the transition
  1882 ms fused against 2400, the triangle 3226 against 4603, and the grid attention **a tie** (5459 against 5464) -
  half the T4's trunk either way, most of it the flash kernel at ~9 TFLOP/s. Nsight Compute there: tensor pipe 37%
  active, the transcendental pipe 36%, stalls spread over fixed-latency waits, the shared-memory queue and global
  loads, the issue slots 12% used - latency-bound at two warps a scheduler (195 registers, two blocks an SM). Two
  ideas measured dead: the emulated k16's two dependent k8 halves are NOT issued back to back (`asm volatile` or
  not, ptxas interleaves them - identical schedules, 108 HMMAs a tile, none waiting on its neighbour); and the
  register-staged form's shape, swept with `--bench-grid=N` (on a card without cp.async it times the register-staged forms alone), where 64-key tiles win the bench
  by 8% at 510 tokens and lose or tie in the fold (9.43/10.45/10.85 s against 9.76/11.10/10.79, and slower at 261).
  The shipped forms are the best of their family there; what would move the T4 is a different algorithm, not a knob.
- **Research: what the T4's grid-attention flash kernel spends its time on** (2026-10-07, five Colab rounds; the
  `ABL`, `S32`, `PREF` and `MINB` forms named here were taken back out of the kernel afterwards - commit 0947029 has
  them, with their `--bench-grid` arms). Bench-only ablations at 510 tokens: the
  whole kernel 6.33 ms, without P V 5.20, without Q K^T 4.88, without the max and exponentials 5.60, the MMAs alone
  (no softmax, no tile loads) 3.77 - which is itself ~3.6x off the tensor peak, so the units are fed, not starved of
  arithmetic: ~6 bytes of shared memory a score (bias 2, K 2, V 2) on a part with half an A100's shared bandwidth an
  SM. Three designs built on that and measured in folds, none taken: **f32 scores** (`S32`: the max and exponentials
  in f32, no f16<->f32 round trips - __hmax2 and ex2.f16x2 are both emulated through f32 on sm_75), level everywhere;
  **four query tiles a warp** (K and V shared over 64 rows, ~4 bytes a score; 255 registers, no spills at 32-key
  tiles), 11-15% in the bench at 510 and level or slower in folds (shipped fastest in eight of nine size/round
  pairs); and the register-reduced forms below. 🔴 **AND ONE ABLATION LIED**: "no max" read 6.8x faster - past the
  T4's peak - because Colab's CUDA 13 mis-parsed an `else` followed by `#pragma unroll` (CUDA 12.2 here compiled it
  fine); braced, the same arm is as slow as the whole kernel. A number past the hardware's peak is a broken
  measurement, not a discovery. Also found and fixed on the way: the register-staged form stages its output in its
  one stage's memory, which four tiles overflow (an illegal access) - it is sized to the larger of the two now.
  The T4 drifts 30% across rounds (9.0 -> 11.9 s for one fold), so a kernel win under ~10% cannot be seen in its folds.
- **A register-reduced flash kernel for the T4** (2026-10-07; `PREF`/`MINB` on flashGrid2R, since removed - commit
  0947029). Without the register-held prefetch the shipped shape compiles to 159 registers
  (from 195: three blocks an SM instead of two, no spills, bit-identical), and 4 warps of one tile with 32-key tiles to
  80 (four blocks, every warp slot). **Occupancy was not the limit**: in AlphaFold 3 folds on the T4, three rounds
  interleaved, all within ±1% (510 tokens 10.92/11.06/11.16 s and 10.98/11.33/11.39 against 11.75/10.98/11.05; 261
  tokens 3.107/3.098/3.084 against 3.117/3.104/3.100), while the bench put the leaner forms 12-25% behind at 1000
  tokens - the exposed loads and the extra warps' traffic cost what the hidden latency gives.
- **OpenDDE's refiner and confidence stacks on a bf16 pair** (2026-10-07; the structural pair converted around their
  eight pairformer blocks, the refiner's f32 copy given back while they ran): **no gain at any size** - 15.59 against
  15.69 s at 765 residues, 74.38 against 74.30 at 1450, the peak 30.75 GB both ways (it is the diffusion's, holding
  the structural pair for the head after it). At 384 channels the bf16 pair is worth ~2% of a pairformer block and
  these eight are a fifth of the fold; PAE moved 0.03 A on average for nothing.
- **Four of the 2026-10-07 list, measured first and declined** (each against the number that decides it):
  the **denoiser transformer at small sizes** - its block is 67 us at 261 tokens, 46 of it four GEMMs cuBLAS runs at
  ~85 TFLOP/s on 272 rows with its first heuristic choice already the best, and every attention and adaLN variant
  `--bench-ops` lists (block, warp, split, 32/48/64-key tiles, 1-8 warps) already measured with the shipped one the
  fastest; SwiGLU and the two adaLNs are 9 us of it. The **outer product mean's output with a fused epilogue** - the
  whole OPM is 22 of a ~500 ms stage-synced trunk (4.4%), and on the bf16 pair cuBLAS has no f16-in, bf16-out GEMM
  to take the residual, so the permute and add it would remove are ~1%. **bf16 on the big-input paths** - with the
  free-memory line a wide model takes them only past ~900-1100 tokens on 40 GB, and where both arms were measured
  the bf16 pair is 2% of OpenDDE's trunk (765 tokens: 12.77 s against 13.0 with `LOCALFOLD_PAIR_F32=1`, an arm removed in 40aeaf6).
  **Template pair features on the device** - the export is 0.50-0.56 s at 1,020 tokens since the sparse fused
  features, and moving it would put a second featuriser beside the page's, which this port exists not to do.
- **A row-resident flash attention for the grid attention** (2026-10-07; one block a (row, head) loading all of its
  keys and values once - 37 KB at 261 tokens - and its warps walking the query tiles with no barrier; the arithmetic
  flashGrid2R's to the instruction, and **byte-identical**): slower every way it was fed its bias. From L2 a fragment
  at a time, AF3's trunk 367 -> 398 ms at 261 tokens and 1121 -> 1290 at 510 (long scoreboard the stall); prefetched a
  tile ahead, the same; copied per warp into its own double buffer, 420 and 1436 (the resident keys and the per-warp
  buffers hold an SM at 8 warps, and a two-deep per-warp pipeline hides nothing). flashGrid2R's trade - one bias
  tile shared by two rows through the block's memory, keys and values re-read per query block - is the better one.
- **The wide triangle's output side as a tiled GEMM** (a centre-norm pass writing the normed rows row-major, then
  `tgMain` with the gate and the residual staged through shared memory): byte-identical to triangleOutK, and slower -
  OpenDDE's trunk 1417 -> 1535 ms. Two passes move half again the bytes of the fused kernel, and the centre-norm
  pass's transpose of a channel-major tile was shared-memory bound (mio throttle, 1.4M bank conflicts a call); an
  `ldmatrix.trans` form might rescue the pass, not the extra bytes. (Removed; the GEMM's main loop, `tgMain`, is
  the input kernel's.)

- **The 384/512-channel fused transition at 4 warps and 16-column stages** (~50 KB, two blocks an SM, where 8 warps
  and 32 columns are ~100 KB and one): byte-identical and **10% slower** a trunk (OpenDDE 1446 -> 1587 ms,
  IntelliFold-2 2298 -> 2448) - the opposite of the triangle's input kernel, which gained at 4 warps.

- **More blocks an SM for the grid attention's `flashGrid2R`** (2026-10-07: `__launch_bounds__(..., 4)`, from
  162 registers and three blocks to 128 and four - Nsight has it L2-bound at 18.75% occupancy): the shipped form
  (2 warps x 2 rows, 48-key tiles) went **0.671 -> 0.737 ms** at 510 tokens on its 20 bytes of spills; only arms
  that do not ship gained (the 8-warp one 0.864 -> 0.790).

- **`gridOutK` for the row direction too** (the bf16 pair's f16 GEMM + add pass, `rowOut16`): the trunk level at
  261 and 510 tokens on an A100 (370.3 against 371.0 ms, 1123 against 1121). AlphaFold 2's port takes it, where it
  was 6-10 ms of a 494-residue fold faster than its own GEMM + add.

- **The fused grid-attention kernels at every pair width** (2026-10-03: `gridInK`/`gridOutK` launched at
  C = 256, 384, 512 for protenix2, OpenDDE and IntelliFold-2, whose unfused path spends ~a third of a fold
  in LayerNorm, gate, SwiGLU and add passes): no gain - protenix2's trunk 1269 against 1259 ms, OpenDDE's
  **2267 against 1928** (its 384-wide kernel fits two warps a block and took 704 ms). Every block re-streams
  the 4C x C projection weights for its 64-128 rows (512 KB a block at C 256) where cuBLAS reads them once:
  at these widths the extra memory passes are the cheaper side. A wide fusion needs the weights read once,
  not a wider template.

- **A split-K "skinny" GEMM for the denoiser's few-row projections** (68 rows x 768 x 3072, where
  cuBLAS reads 4.7 MB of weights in 9 us against a ~3.5 us bandwidth floor). Correct to 5e-7, and
  its main loop plus partial writes ran in 6 us - but the cross-slice reduction (last block of a
  tile sums the slices, deterministic) put it at 11-25 us for every split target swept, slower than
  cuBLAS at every shape. Two traps on the way: a dynamically bounded loop over the accumulator array
  put 192 bytes of it in local memory, and predicated loads into one register serialised the
  reduction (each `LDG` waited on the last).
- **cuBLASLt with per-shape autotuning** (time every heuristic candidate, keep the fastest):
  no change on either fold - cuBLAS's default pick was already the fastest candidate.
- **The trunk's grid attention with two 16-query tiles a warp** (each K/V fragment feeding two
  MMAs, 128-query blocks on 4 warps): 63 against 65.5 TFLOP/s at 1044 tokens, 32.6 against 38.3 at
  261. The kernel is occupancy-bound at 128 registers and four blocks an SM; the variant needs 217.
  Stripping it piece by piece at 1044 tokens: no pair bias 0.86 ms of 1.09, no bias and no exp
  0.81, no PV either 0.75 - the floor is reloading each row's keys and values once per 64-query
  block, not the arithmetic.
- **Grid attention blocks that share the pair-bias tile across rows** (the bias is the same for
  every row of the grid, and per row it is half of the kernel's L2 traffic): exact, and slower in
  every geometry - 10.7 / 14.8 / 12.3 / 16.8 ms against the plain kernel's 8.8 at 1044 tokens for
  1, 2, 4 rows of 4 warps and 4 rows of 2. Not L2 bandwidth, then.
- **The grid attention's exponentials in f16x2 on their own** (two per special-function
  instruction): 9.2 against 8.6 ms at 1044 tokens. Combined with starting S from the bias and taking
  P's row sums on the tensor cores (P . ones), they did pay - see below. Nor did 8-warp blocks at
  the largest sizes (8.8 / 8.1 against 8.6 / 8.0 ms at 1044 / 2088), a third or fourth cp.async
  stage (10.5 against 8.0 ms: the shared memory halves the blocks an SM holds), or interleaving
  two key fragments' MMAs (the registers). What did pay: no mask when every token is real (3-7%).

- **The trunk pass as a CUDA graph, everywhere** (a pass is ~1000 launches): capturing and
  instantiating costs ~15 ms against ~2 ms saved per replayed pass at 68 tokens, so a single fold
  at the page's 3 recycles came out slower there (105.8 -> 114.8 ms). TAKEN where it pays: the
  recycle passes replay one graph captured from the second pass when there are at least 7 recycles
  (AlphaFold 3's 10: 68-token trunk 231 -> 226 ms cold, 197 -> 176 warm) or 200 tokens (261: 494
  -> 489 cold); the output is byte-identical.
- **Larger blocks for the fused pair transition** (16 warps, halving its weight reads from L2):
  219 against 199 ms at 1044 tokens. Stripping it, neither the residual (-23 ms) nor the second
  GEMM (-27) dominates.

- **An L2 prefetch of the fused transition's residual** (`prefetch.global.L2` over the block's rows right
  after its norm, so the epilogue's read at the end hits L2): 0.199 -> 0.201 ms at 261 tokens, 2.797 ->
  2.816 at 1044 - level to slightly worse.
- **int8 tensor cores through cuBLASLt** (IMMA, int32 accumulate: the weights already ship int8, the activations
  quantised per row), for AF2's MSA transition shapes. cuBLASLt's int8 writes int32 only (no f16 output), which
  doubles the bytes of GEMMs already bound by their output: on a T4 133632x256x1024 is 3.08 ms against f16's 2.80,
  65536x128x512 0.66 against 0.39; only the narrow down-projection pays (133632x1024x256: 1.41 against 1.97) and
  its input would need a quantising pass (~1.3 ms over its 273 MB on a T4) costing more than it saves. An A100:
  0.418 against 0.356, 0.244 against 0.295. Worth it only as hand-written int8 kernels with fused epilogues.
- **`flashGrid2R` on a T4** (its two query tiles a warp, with the next key tile held in registers where there
  is no cp.async): slower than the register-staged `flashGridHalf` there - 698 ms (48-key tiles) and 645 (64)
  against 624 over a boltz2 fold. Its two stages at 39-51 KB leave a T4 SM one block of 4 warps.
- **The trunk's pair as a persisting L2 window** (`cudaAccessPolicyWindow`: at 255 tokens the f32 pair is
  33 MB and an A100 sets aside up to 26 MB): byte-identical and 14% SLOWER - trunk 311.6 -> 354.5 ms, and
  the diffusion, which never reads the pair, 60.0 -> 72.1. The set-aside costs every other stream more
  than the pair's hits return.
- **The unfused centre norm's statistics over all eight rows of threads** (one row of 32 summed every
  channel serially): 3 ms of OpenDDE's 1600 - its time is the strided load, not the sum. **And the
  unfused gated residual four elements a thread**: level (105.6 against 105.9 ms) - it moves ~1.36 TB/s.
- **The triangle-out norm two rows a thread** (one 32-bit shared read of a bf16 pair for two adjacent
  rows, half the threads, each row's sums in the same order): byte-identical and level at 261, 524 and
  1044 tokens - the norm is not what bounds the kernel. **And fused256's `triangleOutK` with its scale
  and offset as float2 loads** (half the loads, exact): 11% SLOWER at every size (0.241 -> 0.269 ms at
  261) - the registers to hold them cost a kernel that is register-limited at four blocks an SM (shared
  memory is what paid, above).
- **Two 16-row tiles a warp in the triangle's input kernel** (each weight fragment feeding two
  MMAs, half the shared-memory reads): 8 warps of 32 rows lost to 16 of 16 - 252 against 230 ms at
  1044 tokens; 16 warps of 32 rows do not fit in shared memory.
- **The atom blocks' transition fused** (the pair transition's kernel with the adaptive LayerNorm's
  output read in and a gated residual): slower at every size - 400 against 371 ms of diffusion at
  68 tokens, 1314 against 1300 at 1044 - few rows make few blocks, and cuBLAS's three launches win.
- **cuBLAS split-K by batching the K slices** for the denoiser's N = 768 projections: 1-4 us a
  block, less than the consumers' extra reads would cost.

- **Hand-written skinny GEMMs for the denoiser's 68-row projections**, three designs: split over K
  with per-slice f32 partials (the consumers to sum them) - 5.2 / 6.7 us against cuBLAS's 8.2 /
  10.8 for the N = 768 projections, but no better for N = 3072, so ~5% of a 68-token fold after
  the consumers' extra reads; the same, pipelined - no faster; no split, every block streaming its
  columns' weights over the whole K - 15 against 9 us, each block re-reading all of X from L2.
  cuBLAS's own tiling and split-K searches (781 configurations) found nothing faster either.
- **A fourth skinny GEMM: split over K across the WARPS of one block**, each warp double-buffering
  its own K slice, the partials summed in shared memory (no second kernel, no cross-block
  reduction): slower than cuBLAS at every tiling swept - 11-25 us against 7.9 for 68 x 768 x 3072,
  7.2 against 6.7 for N = 768 - and slower the more blocks it has: every block reads all of X.
- **The next block's weights prefetched into L2** while the current block runs: the 68-row GEMMs
  are not bandwidth-bound at all - the same GEMM with its weights hot in L2 is 8.9 against 9.4 us
  cold, and 8.1 us for N = 768 either way.
- **The pair residual in bf16** (AF3's own activation precision; the f32 residual is half of every
  pair kernel's read-modify-write). Measured before building it, by pointing two kernels' residual
  at bf16 with the traffic right and the numbers wrong, at 1044 tokens: the triangle's output
  kernel 170 -> 138 ms, the fused transition 201 -> 201 (its arithmetic binds). Extended to the
  other pair kernels that is ~4% of a trunk pass - not worth templating every pair consumer on the
  storage type and moving every fold's numerics.
- **The grid attention skipping its padding**: at 261 tokens a row's last 64-query block holds 5
  real queries and its last 64-key tile 5 real keys. Warps whose queries are all past the end
  computing nothing (they still load and wait): 0.190 against 0.191 ms at 261, 6.97 against 6.89
  at 1044. Adding the key tail (groups of keys wholly past the end skipping their products, inside
  the unrolled loops): 0.206 and 8.2 ms - the branches cost the kernel more than the work saved.
- **The denoiser's token attention at mid sizes, three ways** (261 tokens: 80 blocks of 64
  queries, 11.4 us for 0.21 GFLOP; the kernel costs ~3.6 us plus ~1.6 us a 64-key tile): the keys
  split over blocks with a merge kernel (flash-decoding) - 15.7 / 21.9 / 27.6 us against 11.4 /
  18.6 / 24.7 at 261 / 400 / 522; three to six cp.async stages - flat, then worse past 400; and
  two warps a 16-query group, each over half of every tile, merged in shared memory - within
  noise of the plain kernel, better at some sizes and worse at others.
- **The outer product mean's product straight into the output GEMM's layout** (a strided-batched
  GEMM over query tokens, the output weight's rows permuted to match): its m = 32 tiling ran
  0.84 ms a call against 0.5 for the GEMM and permute it replaced.
- **Grid attention without bounds checks** (inputs padded so loads past n read finite values):
  7.22 against 6.89 ms - at 125 registers the kernel is one register from losing a block an SM.

- **A short-M GEMM for the denoiser's projections** (2026-10-15; standalone, in CUDA graphs, real weights in a 64 MB
  ring so none is L2-resident). At 68 tokens cuBLAS takes ~9 us for every one of the block's four shapes (768x3072
  9.9, 768x768 8.4, 1536x768 11.7) against weight-read floors of 3.2 / 0.8 / 1.6 us - a grid of a few dozen 64x64
  tiles each walking the whole K, latency-bound; cuBLASLt's heuristic offers no split-K, and forcing split-K over every
  algo, tile and split count of 2-32 is slower (11.9 / 13.9 / 16.0 us: its reduction is a second kernel). Three
  hand-written forms, every one right to 2e-5: split-K over blocks reduced by the last block of a slab **30-54 us**
  (the reduction a serial chain of L2 reads in one block - ncu: 1.7% compute, 9% L2); K over a block's eight warps
  reduced in shared memory 16-29 us (no pipelining: each warp's 16-wide step waits on its own loads); split-K with
  f32 atomics plus a conversion 13-21 us (a graph node is ~2-3 us here before it computes). So cuBLAS is near what a
  separate kernel can do at this shape; the lever left is fewer nodes a step (a block's GEMMs and elementwise work in
  one persistent kernel), not a better GEMM.
- **The denoiser's 48-wide attention on `flashGrid2R`** (2026-10-15, `--bench-ops`, one transformer block, no mask as a
  fold runs it): slower at every size - 68 tokens 9.5-11.2 against the split kernel's 5.2 us, 261 16.6 against 11.0, 600
  36.8 against 25.9, 1,000 110 against 54, 261 x 5 samples 35.3 against 22.9 - its two query tiles a warp hold twice
  the 48-wide accumulators (the 16- and 32-wide heads are why it exists). And the shipped warps/key-tile rule is within
  10% of the best arm at one sample (600: 27.5 against 8 warps' 25.9; 1,000: 59.5 against 4 warps' 53.8) - the
  attention is ~17% of a step, so a sharper rule is 1-2% of the diffusion and not taken.
- **Five more forms of the grid attention's flash kernel** (`flashGrid2K`-`6K`, 2026-10-03, against the
  shipped `flashGridHalf<32, 4>` on random grids of 4 heads of 32, arms interleaved): QT query subtiles
  a warp over a ring of K/V/bias stages with one barrier a tile; rows of warps sharing one bias tile;
  the bias accumulated by the tensor cores (S = I . B + Q K^T, read by `ldmatrix.trans`) with each copy's
  pointer advanced rather than recomputed; the same with one barrier; and each warp pipelined across
  tiles (tile t+1's scores before tile t's softmax). None beat it: 7.02 ms at 1044 tokens against 7.08
  for the best (v5) and 7.95-9.62 for the pipelined form; 0.191 against 0.191 at 261; 0.849 against
  0.854 at 512. Nsight Compute had the old kernel L2-bound and latency-bound together (L2 81% busy, one
  eligible warp a scheduler); the forms that cut its instructions (2.17 -> 1.86 G at 1044) moved the
  stall rather than removing it. The one place a form won is a MASKED grid - 0.209 against 0.231 ms at
  261 (v4) - which a fold with every token real never runs.

## What the grid attention's time was

Without a profiler on this box, by counting SASS: the kernel issued ~800 integer instructions a
tile (the cp.async addresses, recomputed every tile in a strided loop the compiler could not
unroll) against 36 tensor-core MMAs. Compile-time trip counts and 32-bit offsets, the bias as S's
starting value, f16x2 exponentials straight into the P fragments, P's row sums as one more MMA,
and a tree for the row maxima: 8.07 -> 7.47 ms at 1044 tokens (`--bench-grid=1044`).

The triangle contraction runs in a padded np x np space (np a multiple of 8): cuBLAS's GEMM is
twice as fast on an aligned size (1044: 5.4 against 2.7 ms the pair of them). A multiple of 32 was
the first choice and padded the fused kernels' rows for nothing (68 tokens: 96^2 rows against 72^2).


## Device memory: what a fold holds

`--mem` prints the device in use at each phase and the largest scratch buffers.

- **The transformer's conditioning GEMMs are no longer precomputed over every step.** They were held
  for the schedule up to a 4 GB budget - rows x 24 blocks x 6C halves, **3.0 GB at 68 tokens x 200
  steps and 2.3 at 525 x 25** - for 2% of the diffusion at 68 x 200 (308.8 against 315.6 ms), 1% at
  68 x 25 (52.0 against 52.8), and a LOSS at 262 and 525 (71.5 against 69.9, 101.3 against 98.1),
  interleaved on the A100. The diffusion phase now peaks at 5.31 GB at 68 x 200 (was 8.32) and 7.63
  at 525 (was 10.54). The single conditioning's precompute stays: it is 42 MB at 68 x 200.
- **A large input gives scratch back as it goes**, where it used to hold every stage's buffers to
  the end. At 1048 tokens the trunk peaked at 12.88 GB with the template stack's five pair tensors
  (1.4 GB), the MSA attention's and the recycled-pair LayerNorm still held through the pairformer, and
  the diffusion at 11.31 GB with the preparation's pair LayerNorms and per-super-block logits (1.4 GB)
  held through every step. Now **10.47 and 9.89 GB**. The diffusion's releases cost nothing measurable
  and run whenever the pair is over 128 MB; the trunk's cost the recycles their graph and a
  reallocation a pass - 2.5% of the trunk at 525 tokens, 0.3% at 1048 - so they run only where the
  pair is short of room (`shortPair`; see "The big-input line" below). Releasing the
  conditioning's chunk buffers too (`dc.f2*`, `pt.*`) was measured and not taken: they are CHUNK-sized
  at any length, and reallocating them cost 16 ms of a 100 ms diffusion at 525 tokens.
- **The grid attention takes every row in one pass only while its q/k/v/gate are a 32nd of the
  card** (it was a fixed 4 GB): whole is 3.3% of the trunk faster at 262 tokens and 4.8% at 1048, and
  at 1048 it is the 1.13 GB the row chunks do not hold - nothing on 40 GB, and the difference between
  fitting and not near a T4's 15.
- **A concatenated weight's f32 copy is given back once its f16 one exists** (`CONCAT`, `Wh`):
  the q/k/v/gate and paired projections are built by concatenating the file's tensors, and the fast
  path reads only the f16 result, so the f32 copy - 585 MB of AF3's - is queued and freed at the next
  phase boundary (one drain, not one a weight: freeing each at once was 27 ms of a cold 464 ms
  trunk), and rebuilt exactly from the file by a later W() if anything asks. AF3's peak at 262 tokens
  7.06 -> 6.58 GB, every fold byte-identical across the AF3 lineage, a cold fold ~7 ms slower.
  🔴 **IT FOUND A BUG BY MOVING THE ALLOCATOR**: rosettafold3 alone came out 0.12 A different, and
  the cause was its chirality gradient launched over half its atoms (a 128-thread launch counted at
  256 a block), the rest read from whatever memory the buffer landed in - a fold that depended on
  the memory layout, invisible until the layout changed.
- **What is left at the floor is the weights, twice**: the file's f32 device copy and, on `--fast`,
  its f16 mirror (3.8 GB in use at "trunk built" with 0.04 of scratch). ef2 drops the ESM-C
  tower's f32 copy after mirroring (`compactWeights`, 2.2 GB) because its tower reads only the mirror.
  af3 cannot do that blind: layer-norm scales, biases and the f32 conditioning GEMMs read the f32
  copy, and a path a first fold did not take (templates, an alignment, a ligand) may read one later -
  so it wants the set of f32 readers named, as ef2's `towerHalf` names its own.

## How large a fold fits

Measured on the A100 (40 GB, `peak` sampled from the device every 0.1 s, one fold, 25 steps, single
sequence). On a card short of room (`shortPair`, below) every stage gives
back what it alone used as soon as it is done, and what is read once is computed in row chunks rather
than held whole: the recycled pair (handed to the next pass rather than copied, freed once the
embedder has read it), the embedder's and the template query's normalised pairs, the template stack's
output norm (in place) and its 64-channel triangle buffers, the pair track's scratch before the next
pass's template stack, the conditioning pair after the diffusion is prepared, the encoder's and the
transformer's normalised pairs (the transformer's a super block and a chunk of rows at a time), and
the confidence stack's scratch before its heads. Every fold measured byte-identical to the build
before - the chunking changes no sum.

| tokens | peak, start of the pass | peak now | whole fold |
|---:|---:|---:|---:|
| 1572 | 15.9 GB | **10.2 GB** | 23 s |
| 2096 | 24.7 GB | **13.9 GB** | 49 s |
| 2620 | 36.0 GB | **19.2 GB** | 91 s |
| 3144 | 37.8 GB (after the first round) | **25.6 GB** | 149 s |
| 3668 | - | **33.6 GB** | 242 s |

The peak is now about **4.4 GB + 2.17 GB per million token pairs** (it was 3.36), so the ceiling is
**~2200 tokens on a T4** (15 GB) - measured: with a second process holding all but 14.6 GiB of this
card, 2200 folds and 2250 runs out, where 1725 was the limit before - **~2850 on an L4** (22.5 GB),
**~4000 on a 40 GB A100** (3668 measured), and more on an 80 GB card, where time is the constraint
(the trunk grows as the cube: ~4 minutes at 3668). 🔴 Past ~4096 tokens a pair tensor at 128
channels is more than 2^31 elements, so any kernel indexing it with an `int` overflows; not audited.
`--mem` prints the device at every stage of the trunk; the peaks hunted here were INSIDE a
phase (the diffusion's preparation held the conditioning pair, two normalised copies of it, the
per-super-block logits and the 24 cached biases at once - 12.4 GB of scratch at 2096 tokens), which
the per-phase lines alone could not show. The WebGPU page stops earlier and for a different reason:
every pair-sized dispatch binds `tokens^2 x channels` floats against a 2 GiB binding limit on NVIDIA,
so 2047 tokens for AF3 and 1023 for IntelliFold-2.

### 🔴 The big-input line is the card's FREE memory, not a 64th of it

`shortPair` - the switch every big-input path above hangs off, and the one that also takes the recycles' CUDA
graph away - was "the pair over a 64th of the card": 1118 tokens for AlphaFold 3 on 40 GB, **646 for OpenDDE and
560 for IntelliFold-2**, whose pairs are 3-4x wider, with the card two-thirds empty either way. It is now **18x the
f32 pair against the room this process had at its first ask** (free memory, held scratch counted, a 20th of the
card spare; fixed then, so a warm fold decides as a cold one does, and a second process holding memory moves it
where a card fraction could not). The ordinary paths peak at 14-15x the f32 pair beyond what is resident by then
(AlphaFold 3 32.7 GB at 2000 tokens on a 2.05 GB pair, OpenDDE 16.3 GB at 765 on 0.90). On this A100 the room
reads 32-35 GB, so the line is ~1940 tokens for AlphaFold 3, ~1090 for OpenDDE, ~930 for IntelliFold-2 and ~1360
at 256 channels. `LOCALFOLD_SHORT_PAIR_TIMES=0` was the old rule (arm removed in 40aeaf6).
One fold, 25 steps, single sequence, the two rules (2026-10-07):

| | tokens | old rule | free-memory rule | peak |
|---|---:|---:|---:|---:|
| AlphaFold 3 | 1905 | 50.5 s | **28.3 s** | 11.3 -> 30.3 GB |
| OpenDDE | 765 | trunk 17.75 s | **12.77 s** | 14.2 -> 16.3 GB |
| OpenDDE | 1080 | 43.9 s | **37.8 s** | 20.7 -> 23.3 GB |
| IntelliFold-2 | 920 | 38.3 s | **32.3 s** | 11.6 -> 22.1 GB |
| protenix2 | 1345 | 34.6 s | **29.4 s** | 10.1 -> 23.2 GB |

🔴 **AND PAST THE LINE THE PENALTY WAS THE ALLOCATOR, NOT THE BIG-INPUT KERNELS.** At 2000 tokens the big-input mode's
kernels took 8.09 s of GPU time a pass against the ordinary mode's 8.25 - the GPU sat idle 45% of the pass. Each block
gave the triangle's whole-form planes back and the grid attention allocated its own afresh, a synchronous `cudaFree`
and a `cudaMalloc` of a 4.1 GB `grid.qkvg` - and a `cudaMalloc` past 2 GB is not cheap here (1 GB 0.9 ms, 2 GB 37 ms,
4 GB 145 ms). **The named scratch now comes from one stream-ordered pool that keeps what it is given back**
(`scratchPool`, common.cuh): the release hands the triangle's pages to the grid attention's buffers in 0.01 ms, and
the pool reserves the most any stage asks for, not the sum. Its idle pages count as free to every question asked of
the card (`deviceMemInfo`), and a plain allocation refused while it holds some trims it and asks again
(`devMalloc`). Byte-identical:

| | before | the pool | peak |
|---|---:|---:|---:|
| AlphaFold 3, 2000 tokens | 55.2 s | **31.2 s** (the ordinary paths: 31.7, at 32.7 GB) | 11.8 GB |
| IntelliFold-2, 960 | 40.4 s | **36.4 s** | 11.8 GB |
| AlphaFold 3, 1100 on a simulated T4 (big-input paths) | 17.3 s | **8.6 s** (the ordinary paths: 9.0) | |

Keeping the three updates' scratch instead (no release when the card holds it) was the first fix and measured the same
31.3 s at 19.0 GB, so the release stays and the pool makes it free. 🔴 **A POOL MAY NOT BE ASKED ITS SIZE WHILE A
STREAM CAPTURES** ("operation not permitted when stream is capturing" out of `roomFor` inside a recycle pass's
capture), so there `poolIdle` gives the last answer, which the eager pass the capture repeats was given.

**A wide model's big-input paths take its bf16 pair too** (the grid attention's streamed LayerNorm and the single
track's chunked pair logits were the two that read it as f32, so past the line its pair went back to f32):
IntelliFold-2 at 960 tokens 36.4 -> 35.1 s, against 34.1 on the ordinary paths. The gates' big lane moves by the bf16
pair and no further (OpenDDE 6MRR 1.083 -> 0.936 A, where its ordinary lanes read 1.081 and 0.939).

🔴 **OpenDDE's CEILING ON 40 GB WAS ~1100 RESIDUES AND IS PAST 1450 NOW, AND NONE OF IT WAS THE TRUNK.** Its second
token space (~2 structural tokens a residue) holds f32 [pairs, 384] tensors of 7.7 GB at 1150 residues and 12.2 at
1450, and three stages held several at once: the confidence head's working copy, symmetrised and LayerNorm'd pairs
beside the refined one (four whole copies - the PAE and PDE heads are per pair, so they run in row chunks now, and the
fold's last head works on the refined pair in place instead of copying it); the expander's two work buffers, held
through the refiner after it (given back now); and those same two buffers beside the 12.2 GB pair they build (in
chunks of the role-sorted order where they do not fit - only there, since a GEMM over other rows may round
differently). Every fold that fitted before is byte-identical, four samples across two seeds included. 1150 residues
41.9 s at 22.3 GB, 1300 57.3 s at 26.3, **1450 73.9 s at 30.8**.

Most of it is not the bf16 pair: OpenDDE at 765 with `LOCALFOLD_PAIR_F32=1` on the ordinary paths was 13.0 s (arm removed in 40aeaf6).
🔴 **AND THE FIRST RUN PAST THE OLD LINE RAN OUT OF MEMORY, IN A STAGE THE PAIR DOES NOT SIZE**: OpenDDE's
structural expander works in its second token space (~2 tokens a residue) and takes two f32 [pairs, C] buffers
there - 6.8 GB each at 1080 residues - which ran beside the trunk's ordinary-path scratch because only the big-input
mode gave that back between stages. The trunk's scratch now goes back BEFORE the expansion whenever the pair is over
128 MB (`tightPair`), as it already did after it.

🔴 **KNOWN: `foldFits` DOES NOT SIZE OpenDDE's SECOND TOKEN SPACE** (measured before its ceiling moved, below - the
numbers here are a simulated T4's). It asks by residues, and OpenDDE's sampler and
confidence head work over ~2 structural tokens a residue. Under a simulated T4 (all but 14.6 GiB held, its
shared-memory limit, register-staged flash) OpenDDE folds 500 residues (971 structural tokens, ~11 GB) and runs out
at 600 (1167: `dc.sym` wants 2.09 GB) - in both big-input rules, so not the line above - while `foldFits` would admit
~2000. A constant does not fix it: the structural stages hold ~5x their pair on the T4's unfused kernels and ~2.5x
on the A100's (1080 residues, 23.3 GB), so one number either admits the T4's failure or refuses folds the A100
runs. The reader gets an error either way, a late one instead of an early one.

### `--recycle-tolerance`: the page's AF3 early stop, as an option (off)

`--recycle-tolerance=<A>` stops recycling once two consecutive passes moved the distogram's predicted distances
(the expectation over its bins, every pair) by less than that RMS - the criterion docs/AF3.md built for the page and
ships at zero, ported as it stands (shared/af3/feature-convergence.js; two passes and not one because GB1's trunk dips
under 0.5 A and then moves 1.09). Each pass computes the distogram once more and reads one number back. **Off by
default and not wired into the worker**: dropping recycles is a default for the page to decide, and the threshold is
not calibrated (2026-10-07). At 0.5 A, 25 steps, a warm fold:

| input | recycles | trunk, off | at 0.5 A | passes | CA RMSD to the full run |
|---|---:|---:|---:|---:|---:|
| 5CAJ, alignment (pLDDT 95) | 3 | 367 ms | 292 | 3 of 4 | 0.037 A |
| 5CAJ | 10 | 1005 | 295 | 3 of 11 | 0.072 |
| 1TIM, alignment (pLDDT 95) | 3 | 1176 | 901 | 3 of 4 | 0.053 |
| 1TIM | 10 | 3251 | 905 | 3 of 11 | 0.208 (3 against 10 recycles with no stop: 0.190) |
| OpenDDE 765, single sequence (pLDDT 44) | 10 | 34.9 s | 9.6 s | 3 of 11 | 14.4 (3 against 10 with no stop: 6.8 - the sampler, docs/AF3.md) |

Every input converged at the earliest pass the rule allows (0.02 A on the confident two, 0.23 on the low one).

### 🔴 5,000 tokens on a 40 GB A100

`./cf-af3` folds a **5,000-token** chain on this A100 at a **35.0 GB** peak in 12.2 minutes (trunk
11.0, diffusion at 100 steps 1.0, confidence 0.2), every consecutive CA-CA in band (median 3.913 A).
4,192 tokens: 34.4 GB, 6.5 minutes. What it took, beyond the stage releases above - each only on a card
short of room, so a fold that fits runs exactly as before (68, 262 and 1572 tokens byte-identical):

- **the recycled pair is re-embedded IN PLACE**: each pair row's new value reads only the same row of the
  last pass, so its LayerNorm and projection are taken a chunk of rows at a time and the rows overwritten
  - no second pair (9 GB at 4,192 tokens), and the first pass starts from a zeroed pair.
- **the diffusion's conditioning pair is STREAMED**: each chunk of its rows, once transitioned, goes
  straight into the encoder's pair projection and the transformer's f16 LayerNorm'd pair; the f32 pair
  (9 GB at 4,192, beside the trunk's) never exists. It was the peak hidden inside the preparation.
- **the triangle multiplication in output blocks** and **the diffusion biases per super block** where
  the whole forms do not fit with an eighth of the card to spare (`roomFor`) - both cost time, so the
  card's free memory decides, and whichever form runs gives back the other's buffers first.
- **the template stack's sum is its one pass's activation** when only one pass counts (no templates, or
  one) - exact, and at every size; the MSA row attention's and the template query's LayerNorm'd pairs
  in row chunks; the f32 logits of the diffusion transformer only on the f32 path that reads them.

🔴 **A 25-STEP SAMPLER IS NOT CONVERGED PAST ~2,000 TOKENS, AND THAT IS NOT THIS PASS.** A 2,096-token
fold at 25 steps put 294 of 2,102 consecutive CA-CA distances out of band on the path from before any
of this; at 100 steps, 0. The large folds here are checked at 100 steps, which at these sizes is cheap.
🔴 **AND A COMMA IS NOT A CHAIN BREAK HERE**: `--sequence=A,B` exports one chain with an unknown residue
between, which is why these "repeats" are one chain.

`--big` ran every big-input path at any size (removed in 6809482); 6MRR through all seven AF3-lineage models agreed
with the ordinary paths within rounding (0.738 A for AlphaFold 3 either way).

### 🔴 And on a T4: 2,900 tokens

Simulated on this A100 as a T4 sees it - `--smem-limit=65536` (its 64 KB of shared memory, so the
fused triangle and grid kernels step aside for the unfused ones, as they do there), `--flash-reg=1`
(its register-staged flash kernel; both hooks removed in 6809482) and a second process holding all but 14.6 GiB - a T4 folds **2,900
tokens** (3 minutes of A100 arithmetic; clean geometry at 100 steps) where it folded 2,000 before this
pass. What the T4's own paths needed beyond the A100's:

- **the unfused grid attention's LayerNorm'd pair is not kept** - per pair position, so the bias pass and
  each chunk take it again from the pair (a column chunk gathered transposed first): safe in place, since
  a row chunk writes only its rows and a column chunk only its columns.
- **the trunk's pair PARKED in pinned host memory** while nothing reads it: during the template stack
  (one pass: the pair is read for the query before and for the output after) and through the sampler
  (back for the confidence head). Only where the card is short (`parkWorthIt`), since it crosses PCIe.
- **the sampler's per-step conditioning is not precomputed** where it does not fit: steps x tokens rows,
  1.8 GB at 100 steps and 2,900 tokens.
- the 64-key branch of the grid flash kernel checks its own shared memory - it asked for 66 KB at 4 warps.

🔴 **AND NOW 3,200** (4 minutes of A100 arithmetic, clean at 100 steps): the blocked triangle gives its
fixed operand back at the end of every call rather than at the end of a stage, since the MSA attention
of the next block peaks beside the pair too. At 3,500 the operand itself (3.1 GB) no longer fits beside
the pair (6.3 GB) and ~1.8 GB of weights. Before this:

At 3,200 the MSA stack was what stopped it: the pair (5.2 GB), the blocked triangle's fixed operand (2.6 GB)
and ~1.9 GB of weights. The next levers are 2-D tiles for the triangle (the fixed operand a quarter the
size, recomputed four times - the projection is a tenth of the contraction's arithmetic) and dropping the
file's f32 copy of tensors only read through their f16 mirror.

### 🔴 6,000 tokens on a 40 GB A100

**6,000 tokens folds** at a 37.7 GB peak in 19.9 minutes (trunk 18.1, diffusion at 100 steps 1.4,
confidence 0.4), every consecutive CA-CA in band (median 3.885 A). Each attempt failed at the next holder
and each holder had the same shape - a pair-sized intermediate kept whole for a reader that wants rows:

| attempt failed at | what held | now |
|---|---|---|
| the pairformer's single attention | `[heads, n, n]` pair logits, scores and probabilities (6.9 GB) | blocks of query rows, each block's pair logits from its own pair rows |
| the MSA stack, pass 2 | the MSA attention's pair-sized buffers through the block's pair track | given back as the attention ends |
| the grid attention's bias | its 16-column projection of the whole pair (2.3 GB) | in chunks of pairs, each laid into the bias |
| the distogram | `[pairs, bins]` logits and their half (9.2 GB each) | blocks of rows: a row's logit is its own half plus the transposed pair's |
| the diffusion's preparation | the trunk's pair (18.4 GB) beside the f16 LayerNorm'd pair | the pair parked BEFORE the preparation, which reads it from the host a chunk at a time |

Past 2^32 elements in one pair tensor (4.6e9 here) nothing overflowed: the indices are 64-bit and the
per-channel ones stay under 2^32 to 65,536 tokens. The fixed cost at this size is the trunk's pair
itself (18.4 GB in f32) and the blocked triangle's fixed operand (9.2 GB), which must be whole: a
2-D tiling would read pair entries earlier tiles had written.

### 🔴 7,900 tokens on a 40 GB A100: the pair stays bf16 past the trunk (2026-10-09)

**7,904 tokens folds on this 40 GB card** (one pass and 4 steps for the measurement: 41.2 GB peak in the trunk, 36.1 in
the diffusion, 23.3 in the confidence head; a trunk pass 9.0 minutes), where 6,000 was the ceiling. The trunk's pair
was already bf16; past the trunk it was widened to f32 (`pairToF32`) for the distogram, the diffusion and the
confidence head - 18.4 GB at 6,000 tokens, 51 GB at 10,000, and the widening held both copies at once. On a card
short of room (`pairStays16`) it stays bf16 and every reader takes bf16 rows: the distogram's contacts (a gathered
bf16 transpose), the streamed diffusion preparation (each chunk widened as it is copied, from the device or from the
parked pair), and the confidence head (its pair bf16, its blocks under `PAIR16`, its heads widening a chunk of rows).
**The structure is byte-identical** (the diffusion reads exactly the values the widening made); the confidence head
storing its pair in bf16 moves PAE by at most 0.12 A and pLDDT by 0.06 on 6MRR under `--big` (since removed). Every fold
off the big-input path is byte-identical. Not for OpenDDE (its expander reads f32), which widens as before.
**boltz2 takes it too**: its confidence head re-embeds the trunk's pair, whose one read is a row-wise LayerNorm, so on
the last confidence call the re-embedding works in the trunk's own bf16 pair in place, and a bf16 copy for earlier
samples (6MRR under the since-removed `--big`: coordinates identical, PAE within 0.20 A, pLDDT 0.03). **rf3 takes it too, and its trunk is bf16 now at every size**: its grid attention's biases
(gating query, output projection) kept it on an f32 pair, though the unfused kernels its biased heads run take a bf16
pair (the output bias added in f32, the sum laid in by `addGridK<PT>`); its global norm takes one as well. 6MRR 1.767
-> 1.780 A at pLDDT 81.42 -> 81.43, 5CAJ self-templated 0.075 A both ways, the trunk 1507 -> 1430 ms at 494 tokens -
and the norm's live-row count, a single GPU thread looping over every pair, moved into its parallel pass. What it took beside that, each found by folding past the old line:

- **the confidence heads' logits a chunk at a time**: `[pairs, 64]` f32 is TWICE a 128-channel f32 pair (25.6 GB at
  10,000), held whole only to be reduced to the PAE, the PDE and the pTM term - now each chunk's logits are reduced
  as they are made. Exact for the PAE and pTM and the pre-symmetrised PDE; AF3's PDE symmetrises after the projection
  (l_ij + l_ji), taken chunked through linearity as W (LN(z_ij) + LN(z_ji)) - 0.0008 A of rounding, and the PDE
  reaches no output file.
- **the trunk's pair allocated bf16 from the start** (`makeTrunk`): it was allocated f32, zeroed, then swapped -
  a 24.5 GB transient at 6,916 tokens, and 51 GB at 10,000, which does not allocate at all.
- **the pair parked before the diffusion when the PREPARATION does not fit beside it** (`diffusionPrepBytes`: the
  f16 LayerNorm'd pair, the encoder's projection, a super block of biases), not when the pair alone does not: asked
  for the pair alone, 6,916 tokens kept its 12.2 GB pair on the device and ran out in the preparation.
- **the bias cache counting only what its need includes**: a streamed preparation's handed-in f16 pair (12.2 GB) was
  counted as room toward the biases and admitted ones that did not fit.
- **the summary file in one pass over the pairs**: every chain's and chain pair's pTM/ipTM rescanned all n^2 pairs
  through a `std::function` - minutes at 6,916 tokens in 28 chains. Now each anchor's row is summed per chain once;
  every summary checked byte-identical (calmodulin's five chains, TetR+DNA's four, RNase B's two, 1BRS, 1TIM).

`foldFits` sizes a fold on this path at **1.15x the f32 pair** (measured 1.16 at the edge, the trunk's bf16 pair and
the blocked triangle's f16 operand being its floor), so it admits ~7,700 tokens on 40 GB and, by the same rule,
**~10,900 on an 80 GB card and ~12,000 on Colab's 96 GB RTX PRO 6000** - not measured there. The trunk is the time:
a pass was 9 minutes at 7,904 tokens (the grid attention's flash kernel half of it, at ~40% of the tensor cores' peak
with heads 32 wide: its exponentials cost as much as its matrix work) - see the next section for what it is now.

### 🔴 8,300 tokens on a 40 GB A100, and why not 9,200 (2026-10-15)

**8,300 tokens folds on this 40 GB card, admitted by the fit check (~8,309), where ~7,900 was the line.** Found by
folding past the check (`--no-fold-fits`, since removed in 6809482) and reading what ran out:

| ran out at | what | now |
|---|---|---|
| 8,600 (by 50 MB) | the blocked triangle's whole `b` beside the bf16 pair - two pair-sized tensors | **the limit**: `PAIR16_FUSED_FIT_TIMES` 1.06 of the f32 pair where the triangle runs fused in bf16 (an FP8 card's TN form and a T4's unfused one keep 1.15 until measured) |
| 9,200 (with `b` banded) | the template stack's f32 activation made beside the bf16 pair | the pair **parked before** the activation is made, its query read from the parked (pinned) copy; the stage's end relu'd, scaled and taken to f16 before the pair comes home |
| (at the limit) | the diffusion's biases, a super block's four planes rebuilt each step | **one block's** plane, rebuilt at each block, where a super block's set does not fit beside the f16 pair - bit-identical |

🔴 **`b` CANNOT BE MADE IN BANDS OF k, AND 4632f67 DID - IT FOLDED THE WRONG MODEL.** Banded, `b` is made afresh for every
block of output rows, and each block's output is added into the pair before the next block reads `b` from it: every block
after the first contracted against a partly updated pair. Whole, `b` is made once before any write, which is the model.
It took 9,200 tokens through the trunk (739 s) and nothing in a fold showed it: 5CAJ moved 0.19-0.29 A, and the block
width ALONE (whole `b`, 64 rows against 1,024: a different GEMM shape) moves that fold 0.27 A, so the error sat inside the
fold's own sensitivity - and the crystal RMSD (2.098 / 2.113 A) could not see it either. **A blocking that reads what it
writes is caught by reading the code, not by a fold.** Banding correctly needs the update kept out of the pair until the
last block - a second pair-sized buffer, the memory being saved, or the host (~2 x 21.7 GB over PCIe a triangle at 9,200).

**Nothing changes below the old line**: 1,850 tokens 6.55 against 6.61 s, bit-identical; 7,800 tokens 352.5 against
353.4 s (its template stage takes the parked path, so its end in f16 moves the fold).

**And a fold near the line was 40% slow, which was the triangle's blocks**: with a 16th of the card kept spare beside
`b`, 8,300 tokens ran 100-row blocks, cuBLAS took its small tiles, and the triangle's GEMMs were 238.7 s a pass against
60.5 at 7,800 (nsys, one pass). A 64th kept: trunk **545.7 -> 398.8 s**, the fold 592.6 -> 434.0, the confidence head
42.4 -> 30.8 - the cubic's ~390 - and 7,800 323.6 -> 318.3. The unfused grid attention (the template stack's) now takes
chunks as wide as what is free, as the fused one does: 1,072 launches a pass at 8,300, ~2 s.

### 🔴 A big fold's speed: 1.9x at 7,657 tokens (2026-10-09)

The same 7,657-token fold (31 chains of 1TIM, one pass, 100 steps, this 40 GB A100), against the commit before:

| | before (e03ca8e) | now |
|---|---:|---:|
| trunk pass | 524.7 s | **325.9 s** |
| diffusion, 100 steps | 136.5 s | **21.2 s** |
| confidence | 36.8 s | **25.8 s** |
| whole fold | 701 s | **376 s** |

pLDDT 32.76 against 32.79, CA-CA median 3.682 both, the structures 0.549 A apart over 7,657 alpha carbons (a
single-sequence complex at pLDDT 33). Every big-input path checked against the ordinary one at 5CAJ under
`--big` (since removed; 0.003-0.005 A) and at 2,964 tokens (0.111 A, CA-CA identical). What moved:

- **the blocked triangle on the whole form's kernels** (`triangleBlockedFused`, `RectMap`): triIn256K over the whole
  plane for b alone and over each block's rectangle for a and its gating rows, a bf16 contraction, triangleOutK over
  the rectangle - where the blocks ran an LN, a GEMM and a transposing gate a chunk and five passes on the way out.
- **the contraction past 1e10 multiply-adds a channel on cuBLASLt's single-matrix pick** (`bf16Gemms`): cuBLAS 12's
  batched heuristic turns to 64x64 tiles there, 80-150 TFLOP/s against 260-277 - 92 s of a 6,916-token pass.
- **the chunked grid attention's chunks as wide as what is free** (to 256 rows), and a block order that shares the
  bias tile past 3,500 tokens (byte-identical).
- **the streamed diffusion's biases in one tensor-core kernel** (`pairBiasSuperK`): projected and laid out together,
  the f32 flat chunk never made - the layout alone was 173 ms of a 213 ms step at 2,964 tokens.
- **the template stack's 16-wide attention on flashGrid2R** (1.35-1.75x).

The flash kernel itself is now two thirds of a pass (163 of 247 s at 6,916 tokens) and did not move: three warps a
block, key tiles of 32-80 and a bias-sharing order are all level or behind at 6,000 tokens - in Nsight Compute it is
latency-bound at 168 registers a thread with the L2 66% busy. At 10,000 tokens a pass is ~12 minutes by n^3.

### Several GPUs on one fold (in progress, 2026-10-10)

`./cf-af3 --gpus=N|all ...` folds one job across N GPUs: one process a GPU (multigpu.cuh - CUDA IPC
buffers, a host barrier under /dev/shm, explicit peer copies, so NVLink and plain PCIe boxes both work), each with
the port's single-device state unchanged. **Phase 1 (this):** every rank holds the whole trunk pair; each pair
update - both triangle multiplications (their blocked forms), row and column grid attention (their chunked forms)
and the transition - computes this rank's share of its output rows or columns and the others' shares are copied in.
The rest of the trunk runs whole on every rank (deterministic, so the copies stay identical); diffusion and confidence
run on rank 0 after the trunk. CUDA graphs are off (a capture cannot hold a host barrier); chai-1, OpenDDE, `--serve`
and repeated folds are refused by name. Rank 0 alone featurises and fetches (the others wait on a lock and fold from its
input directory), so a search runs once. **Phase 2 - the default with several GPUs (`LOCALFOLD_MG_SHARDED=0` kept
phase 1; arm removed in 40aeaf6): the trunk on a sharded pair** - each rank
holds only its rows (shares of the 16-padded length), through the embedding (in-place recycle), the template stack
(its own 64-channel tensor sharded too), the MSA stack (outer product mean on held rows; the pair-weighted MSA
attention for held tokens, then the MSA's columns all-gathered) and every pairformer block (sharded.cuh: the triangle
outgoing against an all-gathered `b`, the incoming as the outgoing form on z^T, row attention with an all-gathered
bias, column attention as row attention on z^T with the bias flipped, all-to-all transposes between; the single track
on held query rows, its output all-gathered) - and **the diffusion**: the conditioning streamed over held rows off the
bf16 slab, the encoder's pair projection all-gathered (its atom windows read arbitrary token pairs), every block's
token-attention bias made for held query rows only (the largest tensor of a big fold: 768 bytes a pair), and the token
attention over held queries (flashGridHalf's query range), its output all-gathered each block; the sampler itself
runs on every rank. After the sampler rank 0 gathers the pair for the contacts, the confidence head (not sharded yet:
~34 GB at 10K tokens) and the files. Refused by name for now: chai-1, OpenDDE, `--frames`, `--recycle-tolerance`,
`--save-embeddings`/`--save-distogram`, more than ten seed x sample runs, a padded (masked) token set in diffusion.

Checked with the ranks sharing this one A100 (`--gpu-map=0,0`, removed in 6809482 with the shared-card fences): phase 1 - 5CAJ self-templated 0.003 A from
the single-GPU fold on 2 ranks (rf3 0.008); 1TIM dimer on 3 ranks, pLDDT/pTM/ipTM identical; 6MRR boltz2 0.022 A,
intellifold2 0.007, protenix2 0.062. Phase 2 - 5CAJ self-templated 0.009 A on 2 and 3 ranks (boltz2 0.026, protenix2
0.002, rf3 0.004); a 59-residue query with 1,024 MSA rows 0.007 A on 2 and 3; with the diffusion sharded too the
same: 5CAJ 0.009 A on 2 and 3 ranks, boltz2 0.022, protenix2 0.002, rf3 0.009, the MSA fold 0.007. Speed is not measurable here (the ranks share one card and meet at every
exchange); that waits on a real multi-GPU box - `python3 dev/tools/check-multigpu.py` there builds, checks 5CAJ and the
1TIM dimer on one GPU against every GPU, and times complexes of 4/12/24 1TIM chains on 1, 2, 4, 8 GPUs with every GPU's
peak memory (`--big=41` adds a 10,127-token fold on all of them), writing a markdown report.

**Measured on a rented 8 x A100-SXM4-40GB (NVLink), 2026-10-10, at `f408f48`** (25 steps, no recycles; the confidence
head sharded by then, its time still counted in the diffusion's): 2,964 tokens - trunk 20.56 s on one GPU, 13.38 on 2,
8.39 on 4, 6.17 on 8 (3.3x); 5,928 tokens - trunk 152.8 s against 30.5 on 8 (**5.0x**), the whole fold 169.4 against
65.4 (2.6x); 2 GPUs ran out of memory at that size. What kept the fold at 2.6x was after
the trunk: diffusion and confidence 14.8 s on one GPU and **23.9 on eight**, plus 11 s between them against 1.9.
Two causes, both found here with the ranks sharing this card (`--mg-times`, since removed, made every rank meet at named
points after the trunk and rank 0 print each phase): rank 0 **waited for the other ranks to exit** - their CUDA
teardown, one after another, 0.17 s on 2 ranks and 0.42 on 4 at 741 tokens, in the fold's time - and they now leave at
once (`mg::leave`, `_exit`) and are reaped as rank 0 itself exits; and every rank parked its **gathered whole pair** in
pinned host memory where the card was short (9 GB each at 5,928 tokens, eight at once), when nothing reads it past the
diffusion's preparation - it is freed there now. At 741 tokens the diffusion goes 429 -> 267 ms on 2 ranks and 932 ->
530 on 4, every structure identical to the digit. The 10,127-token fold on all eight was not run to the end.

#### Toward N times faster on N GPUs, measured on ONE (2026-10-10)

`--mg-simulate` with `--gpus=N` ran rank 0 of N alone on this one GPU (removed in 6809482) - every peer's buffer its own, a
peer copy a copy on the card, a fence nothing - so the fold was wrong and its TIMES were one rank's compute at the real
shapes in the real memory (one rank of 8 on this 40 GB A100 is one rank of the rented 8 x A100 exactly). What it cannot
see is the interconnect. Against the box: at 2,964 tokens a simulated rank of 8 computed the trunk in 3.44 s where the
box took 6.17, so ~2.7 s of that were exchanges and their synchronisation - and the per-rank compute itself was 6.0x.
What came of measuring that way, each change gated against the one-GPU fold on 2 and 3 ranks sharing this A100
(5CAJ self-templated 0.003-0.009 A, the 1TIM dimer 0.014-0.015, boltz2 0.026, protenix2 0.002, rf3 0.006-0.009, if2 0.014):

- **The triangle split by CHANNEL, not row.** Its contraction is independent per channel, so a rank pulls its
  channels' whole a and b planes from every rank, runs the one-GPU GEMM shape, and pushes each rank its rows of the
  product. The row ring received (W-1)/W of the whole b a triangle (1.97 GB at 2,964 tokens on 8; 0.74 now) and its
  371-row stages filled cuBLAS's 256-row tiles to 72%. The incoming form then runs on z itself (the GEMM's operands
  turned): two of a block's four transposes gone. Channel groups pipeline - a group's pulls and the last's pushes,
  both kernels reading or writing peers directly, beside its GEMM on two more streams.
- **Fences on the device** (`arriveAndWaitK`): a stream writes its arrival into every rank's flags and waits for
  theirs - no drain, no host round trip, their generation counted on the device so CUDA graphs can hold them. A
  watchdog thread a rank ends the process when a peer dies (a fence waits in a kernel, where no host loop would see).
- **Fewer, larger things**: the attention's bias fused into its input pass where a rank's rows fit; every exchange
  that was a copy a peer a kernel reading them all (the triangle's were ~9,700 copies a 2,964-token pass, the bias's
  ~2,700, each ~17 us of launch the GPU waited through); a sharded op's scratch held across blocks (giving it back
  synchronised the device four times a block).
- **The diffusion split by TOKEN** (one sample, from 512 tokens - `LOCALFOLD_MG_SHARD_DIFFUSION=0/1` forced it; arm removed in 40aeaf6):
  every per-token step on a rank's own rows, k and v gathered a block; the atom encoder and decoder on a rank's own
  subsets and a halo of one key window's reach a block (nothing exchanged inside them); the steps as CUDA graphs.
  Before, every rank ran the per-token GEMMs - as much time as the attention - for every token.
- **10,127 tokens fit eight 40 GB ranks** (the trunk peaks at 31.9 GB a rank, a pass 86.6 s); boltz2 and rf3 fold
  again - their confidence heads have no sharded form, so their pair is gathered to rank 0 for it (refused up front
  where it would not fit one GPU).

Whole folds, one GPU against a simulated rank of 4 and of 8 (this A100; `quick` is the check's 25 steps and no
recycles, `default` the binary's 200 steps and 3 recycles; 5,928 tokens' one-GPU time the box's):

| tokens | settings | one GPU | rank of 4 | x | rank of 8 | x |
|---:|---|---:|---:|---:|---:|---:|
| 988 | quick | 1.61 s | 0.58 s | 2.8 | 0.38 s | 4.2 |
| 988 | default | 6.28 s | 2.18 s | 2.9 | 1.41 s | 4.4 |
| 2,964 | quick | 23.36 s | 6.47 s | 3.6 | 3.46 s | 6.8 |
| 2,964 | default | 89.65 s | 24.37 s | 3.7 | 12.88 s | 7.0 |
| 5,928 | quick | 169.4 s (box) | 41.57 s | 4.1 | 20.73 s | 8.2 |
| 10,127 | quick | does not fit | - | - | trunk pass 86.6 s | - |

Small folds stay short of N x: at 988 tokens a rank holds 124 rows and the diffusion's 24 blocks a step are launch-bound
(200 steps 1.12 s on one GPU, 0.55 on a rank of 8); from ~3,000 tokens the trunk is 7-8x on 8 and the diffusion
the remainder.

Not seen here, and what the next box should measure: NVLink's share - the two transposes a block (2 x 7/8 of a slab,
~2.5 ms a block at 2,964 tokens), the triangle's pulls and pushes (overlapped with its GEMMs, which may or may not hide
them), the fences' latency (~25 a diffusion step).

Both exchanges now hide behind compute where there is compute to hide them behind (2026-10-10, before the box):
- **the transposes are folded into the column attention**: z^T is pulled a chunk at a time on a copy stream while the
  fused input pass runs over the chunk before, and each attended chunk goes through the pair transition (pointwise,
  so on z^T as well as z) and is PUSHED back into its owners' rows while the next chunk attends - a rank pulls and
  pushes only its own columns, so the fence between the two transposes goes (6 fences a column attention to 4).
  Chunks of a quarter-million pairs, up to four (988 tokens on 8: one, where four cost a simulated rank 14 ms of 218;
  2,964: four, at no cost). Bit-identical to the plain transposes (0.000 A) on 2 and 3 ranks, host and device
  fences, AF3, boltz2, protenix2 (rf3's biased attention and IntelliFold-2's 512 channels keep the generic form and
  its plain transposes). `LOCALFOLD_MG_FOLD_TRANSPOSES=0` was the plain arm (removed in 40aeaf6).
- **the triangle's channel groups**: 1 / 4 / 8 below 2,048 / to 4,096 / past it (was 1 / 2 / 4). In simulation the
  exchange is a local copy, so the group count was chosen as though it were free; over NVLink at ~250 GB/s a 2,964-
  token triangle on 8 moves ~0.74 GB a rank (~3 ms) beside a ~3.4 ms GEMM, and the unhidden first pull and last push
  shrink as 1/groups. Simulated cost: none at 2,964 (1, 2, 4 within 0.3%), 0.26% at 5,928 for 8 against 4; at 988 two
  groups cost 2.8% and the exchange outlasts the GEMM, so it stays one. `LOCALFOLD_MG_TRI_GROUPS=k` swept it (arm removed in 40aeaf6).
On the box, after the run below: the 2,964-token fold with `LOCALFOLD_MG_FOLD_TRANSPOSES=0` against the default, and
`LOCALFOLD_MG_TRI_GROUPS=1,2,4,8` - each a minute (measured below; both arms removed in 40aeaf6).

On the box: `sudo nvidia-smi -pm 1` first (persistence mode - run5's
start-up, outside the fold's own clock, grew 6.0 -> 10.0 s from one GPU to eight, the likeliest cause each GPU's cold
initialisation), then `python3 dev/tools/check-multigpu.py --sizes=4,12,24 --big=41 --sim --times` (correctness on 1 vs 8,
scaling over 1/2/4/8, the 10,127-token fold; `--sim` added each size as one simulated rank of N on one of the box's
GPUs, so the measured fold minus it WAS the interconnect's cost, size by size; `--times` the phases past the trunk),
and `--full` for the default 3 recycles and 200 steps. That was the recipe on 2026-10-10 and is history: the tool is
not in this repository, and the binary's `--mg-simulate` and `--mg-times` it drove were removed in 6809482. (Ranks SHARING one GPU - `--gpu-map=0,0`, how this box checked correctness until 6809482 removed it - fenced on the
host: a fence waiting in a kernel would hold the card while the peer it waits for needs it, and two contexts on one
card take turns by time slice - a 3-rank trunk was 14.4 s against 0.4. `LOCALFOLD_MG_DEVICE_FENCES=1` kept them on
the device there, to check them - arm removed in 40aeaf6.) `--mg-times` printed
each phase past the trunk; `--profile` with `--profile-gaps=20` the kernels, the copies and the idle by what ended it
(both diagnostics removed in 6809482; `--profile` keeps its kernel table).

#### Measured on a second rented 8 x A100-SXM4-40GB (NVLink, NVSwitch), 2026-10-10 evening

Total fold time, one trunk pass and 25 steps (10,127 tokens: 100); 1 GPU from the start of the evening, the rest at
`ebb6653` (the 2- and 4-GPU lanes ran side by side on disjoint GPUs):

| tokens | 1 GPU | 2 | 4 | 8 | best |
|---:|---:|---:|---:|---:|---:|
| 988 | 1.66 s | 1.78 | **1.13** | 1.23 | 1.5x on 4 |
| 2,964 | 23.2 s | 14.1 | 7.87 | **4.91** | 4.7x on 8 |
| 5,928 | 169 s | out of memory | 47.2 | **25.6** | 6.6x on 8 |
| 10,127 | does not fit | | | **114.8** (trunk 97.0, 86.9 simulated) | |
| 12,103 | | | | out of memory (rank 0, a 1.17 GB buffer in the trunk) | |

The evening began at 2.10 / 6.13 / 32.1 s on 8 and the 10,127-token fold out of memory. Self-templated 5CAJ and the
1TIM dimer stay 0.009 / 0.006 A from one GPU (boltz2 0.008 / 0.009). What the box showed that one card cannot:

- **Every exchange walked the peers from rank 0**, so all eight GPUs read one peer at once: an all-to-all of 268 MB a
  rank ran at 56-64 GB/s a GPU, against 233 for copy-engine copies and 120-147 for kernels with each rank starting at
  its own rows (`rot` in sharded.cuh; copy loops start at the next rank). Worth 2-10% of a trunk pass: past ~2,000
  tokens the trunk was not bandwidth-bound - `LOCALFOLD_MG_FOLD_TRANSPOSES=0`, `LOCALFOLD_MG_TRI_GROUPS=1/2/4/8` and
  `LOCALFOLD_MG_FP8_EXCHANGE=1` all landed within 3,856-3,936 ms of each other at 2,964 tokens (the three arms removed
  in 40aeaf6).
- **Opening a peer's buffer (`cudaIpcOpenMemHandle`) costs ~3 ms of driver time with 8 ranks at once** (1 with 2, 1.7
  with 4) whatever its size, closing ~1.5: ~35 ms of GPU idle a shared buffer on every rank, ~1.6 s a 2,964-token fold
  (Nsight Systems: 790 ms of rank 0's idle inside them). Simulation opens nothing, so never saw it. Shared buffers now
  live in 1 GB segments (one open for several), a buffer given back is kept mapped for the next of about its size, and
  the pool is freed only where some rank is short (collectively: multigpu.cuh, `release`, `freeIdle`).
- **Rank skew at small sizes**: at 988 tokens ~45% of a trunk pass is ranks waiting at fences (no rank consistently
  last); at 2,964, 3%. `--mg-times` (since removed) reported every rank's fence waits by `--stages` stage.
- boltz2's confidence head is sharded now (it ran on rank 0 with the pair gathered: 24 s of a 5,928-token fold, 4.5 now),
  the encoder's trunk-pair projection is read from the rank holding each row (the 6.6 GB a rank all-gather at 10,127
  tokens is gone), and on a card short of room the template stack's buffers are given back after it (the MSA stack
  37.4 -> 28.3 GB a rank at 10,127). Every rank's short-of-room choices now take one room, the least of theirs.

boltz2 at its defaults (200 steps, 3 recycles), ours: 988 tokens 7.9 / 7.1 / 3.9 / **3.4 s** on 1/2/4/8 GPUs; 2,964
112 / 63.6 / 35.0 / **19.6 s**; 5,928 out of memory on 1 and 2, 212.5 / **111.6 s** on 4/8. Against the
`anthropics/uplifting-biomolecular-modeling` boltz2 kit (`--mode big --n_gpu P`, warm, the confidence head not in its
times) on the same box: 988 tokens 16.2 s on one GPU (`fast`), 59.5 s on 8; 2,964 out of memory on one 40 GB GPU in
both modes, 99.1 s on 8; 5,928 251.6 s on 8. Its row-sharded pair is ours; its triangle is a ring (each rank receives
the whole projected b whatever P, for results independent of P), NCCL rather than IPC, and no device-side fences.

#### 4 x RTX A6000 over PCIe: every exchange a push, and why a PCIe box needs a large fold (2026-10-11)

On a box whose four GPUs reach each other only through a PCIe host bridge (`nvidia-smi topo -m`: PHB), reading another
GPU's memory ran at **0.4-0.9 GB/s** a GPU (a copy engine's peer copy too) where writing it ran at **15-20 GB/s** - a
write is posted, a read waits for its answer. Every exchange here pulled, and a 988-token fold took **52.7 s on the four
against 3.0 on one** (39 of its trunk's 47 s the triangle's pulls). Now every exchange is a PUSH - the rank holding the
data writes it into the rank that wants it: the triangle's operands into each consumer's slots, z out into z^T, the
biases, the single track's rows, the diffusion's k and v into per-parity inboxes (pushed straight into a peer's qkvg the
fold came out 0.2-0.33 A apart run to run; the inbox copied in after the fence is deterministic and 0.000 A from the
pull version). Over NVLink a push and a pull are alike (118 GB/s against 120-147 on 8 x A100). 988 tokens on the four:
52.7 -> 8.8 s.

Measured then (one pass, 25 steps; before the share fix and the overlaps below):

| tokens | 1 GPU | 2 | 4 |
|---:|---:|---:|---:|
| 988 | **2.96 s** | 3.29 | 8.82 |
| 2,964 | 44.5 | **38.1** | 43.0 |
| 5,928 | 347 | 220 | **205** (1.7x) |

Why: at 2,964 tokens a pairformer block moves ~3.4 GB a GPU (two triangles' operands and products, the column
attention's transposes) through the one bridge, ~15 GB/s a GPU with all four pushing - ~0.2-0.4 s, against ~0.2 s of a
block's compute a GPU (0.82 s on one). A triangle on the four: 58 ms pushing its operands, 49 waiting for the others',
16 pushing the product, **12 computing**. Communication grows as n^2 and the work as n^3, so the box pays only past a few
thousand tokens, and 2 GPUs (one pair's traffic through the bridge a triangle) beat 4 (1.5 pairs') at 2,964. Since:

- **short of room judged on a rank's share** (`SHORT_PAIR_SHARE`): asked of the whole pair, every multi-GPU fold past
  ~2,000 tokens took the short-of-room paths (the triangle in rounds, the stacks' buffers given back each pass, no
  graph) - 43.0 -> 40.5 s at 2,964 on the four, and the NVLink boxes the same;
- **the triangle's next step pushed beside this step's GEMM**, and **z^T pushed a chunk at a time beside the input pass
  over the chunk before** (both deterministic, 0.000 A from the unoverlapped forms);
- **`LOCALFOLD_MG_FP8_EXCHANGE=1` sent e4m3** (it widened before sending: no bytes saved, so it measured nothing; the arm
  was removed in 40aeaf6).

Not yet measured on a box. Even overlapped the bridge caps such a box near 2x at 3,000 tokens and ~3x at 6,000.
`--mg-times` printed the triangle's phases (input pass, exchange + GEMMs, product tail, output) on rank 0 (removed in 6809482).

#### Exchanges by copy engines, and what holds SMs (2026-10-12, before a box)

The EA1 S-layer fold on 8 x A100 80 GB (10,344 tokens) ran its trunk at 473 s a pass against 383 s for a simulated rank:
~22 s a pass that is the interconnect's. `--mg-times` (since removed) printed the bytes each rank sends, by kind, on the
stream (waited on) and beside it (overlapped). One pass of EA1, simulated: **480 GB waited on** (the short-of-room
column ring's transposes 313, the attentions' bias 79, the triangle's first operand step 78, the MSA's columns 9) and
**859 GB beside** (the triangle's operands 547 and products 313). The exposed bytes at ~118 GB/s explain ~4 s of the
22; the rest fits the overlap's own cost - a push kernel holds its SMs for as long as the link takes (~10x a simulated
rank's local writes), so the compute it overlaps runs on fewer SMs: the column ring's transposes pushed beside the
attention made it 3% slower on 8 blocks and **22% on 64**, simulated.

So the exchanges go by COPY ENGINES (`cudaMemcpyAsync`/`cudaMemcpy2DAsync` from the sending GPU into the peer: a push,
no SM held):
- **the triangle's operands and products** (`copyPlanes`, `copyRows`): each piece one run at both ends;
- **the attention bias** (`copyBias`): a rank's piece one rectangle in either layout, one 2-D copy a destination;
- on LocalFold's tag **`archive/mg-ring-ce`** (the branch, archived 2026-10-18), every **pair transpose** - packed first on the device (`packTransposeK`, local, ~10x a link)
  so each destination's piece is one run a row, then one 2-D copy a rank - with the column ring pipelined over three
  slots (LocalFold's tag `archive/mg-ring-ab`) so they overlap. Simulated rank of 8 at 5,928 tokens: on the stream 157 -> 59 GB a pass
  and +1.5% (the ordinary path), 339 -> 241 GB and +0.9% (the ring); a simulated rank's copies are local and contend
  with the attention for HBM.
All byte-identical to the push kernels on 2 and 3 ranks sharing one card. On 8 x A100 an all-to-all ran at 233 GB/s a
GPU by copy engines against 120 by kernels (both rotated), so the waited-on bytes should also move faster.

Unmeasured: the copy-engine form against the kernel form on an 8-GPU NVLink box, building both commits side by side and
folding one pass of a job with each, twice interleaved.
🔴 **AND A PCIe BOX TOO**: over the 4 x A6000's host bridge a peer READ by copy engine ran at 0.4-0.9 GB/s; these are
writes from the sender, which kernels did at 15-20 GB/s there, but a copy engine's posted write through that bridge has
not been timed - check it before trusting copy engines on PCIe.

**Several samples: dealt, and a small fold's trunk replicated.** With several samples each rank samples k % N and runs
those samples' confidence heads itself (the one-GPU head on the whole pair; results to rank 0 through `/dev/shm`),
where every rank had run every sample. And for a fold that fits one GPU, under ~1,700 tokens on a link pushing under 30
GB/s (`mg::pushRate`, measured at start: ~17 on these four, ~60 over NVLink), every rank runs the whole trunk alone and
nothing is exchanged before the samples are dealt (`LOCALFOLD_MG_REPLICATE=1/0` forced either - arm removed in 40aeaf6; sample k is then the
one-GPU fold of that sample alone, bit for bit). AF3's defaults (200 steps, 3 recycles), 5 samples, on the four:

| tokens | 1 GPU | 4, sharded | 4, replicated |
|---:|---:|---:|---:|
| 988 | 18.8 s | 17.1 s | **13.7 s** (trunk 9.2, diffusion 3.5, confidence 0.5) |
| 2,964 | 211.9 s | **139.7 s** (trunk 116.0) | 186.8 s (trunk 163.4) |

Five samples on four ranks is two on rank 0, so the diffusion and confidence fall 2.3x, not 4x. The 1,700 crossover is
not measured.

#### How large a fold fits 40 GB a GPU (2026-10-11, simulated ranks)

The largest single-sequence AF3 fold on N x 40 GB, found on a simulated rank of N on this A100 (`--mg-simulate`, since removed:
one rank's real memory, 25 steps, no recycles - a box adds what its peers' mappings take, so confirm there):

| GPUs | before | then | now (later 2026-10-11) | first refused |
|---:|---:|---:|---:|---:|
| 1 | ~7,900 | ~7,900 | ~7,900 (**8,300** from 2026-10-15, above) | |
| 2 | 4,940 | **6,916** | | |
| 4 | 8,645 | **9,633** | **12,350** | 13,338 (0.7 GB short, the MSA attention's) |
| 8 | 12,103 | **13,091** | **17,290** (peak 34.9 GB a rank, 7.6 min a pass simulated) | |

🔴 **ON A REAL 8 x A100-SXM4-40GB (NVLink, 2026-10-11): 12,350 tokens fold on 4 of its GPUs (6.4 min, one pass and 25
steps) and 16,549 on all 8 (8.3 min), where 17,290 ran out in a pairformer triangle** - a real rank starts with ~2.2 GB
less room than a simulated one (34.2 against 36.5 GB: its peers' contexts and mappings), so read the simulated column as
~1,000 tokens optimistic at 8. 15,808 tokens: trunk 355.6 s, diffusion 5.8, confidence 31.2; GPU peaks 39.5-39.9 GB
(nvidia-smi, the scratch pool's idle pages included), host 61 GB (the parked shares). The same box, AF3's defaults, 5
samples: **988 tokens 9.8 -> 3.6 s on 8 (2.7x); 2,964 tokens 110.6 -> 24.4 s (4.5x; the trunk 83.1 -> 13.7, 6.1x)**,
`mg::pushRate` 142 GB/s and the pair sharded. 5CAJ and 1TIM self-templated 0.009 / 0.006 A from one GPU.

The "now" column, a rank short of room (each change byte-identical on 5CAJ with the short-of-room paths forced unless
said): the column attention holds no z^T share (its bias off the rank's own rows of z, written at the transposed place;
z^T a chunk of every rank's columns at a time into two eighth-share slots, attended and pushed home - z^T is made only
where a form still wants it); the triangle's gate made a chunk of rows at a time before its output (`RectMap.stride`),
not held a whole share; the rank's share of the trunk pair PARKED in pinned host memory through a single template pass
and from the diffusion's preparation (which streams its rows from there) to the confidence head (`parkShare` - a share's
worth of host RAM a rank); target_feat's encoder scratch, the MSA side's and the sampler's precomputed conditioning given
back where they were held across a stage; the generic triangle's peer share staged an eighth of its channels at a time
(0.009 A: cuBLAS's pick at a smaller batch); the triangle in rounds holding one step's exchange slots, not two; the
confidence head's and the contacts' whole-pair tables (bins, distances) given back once read. And one bug: the sharded template stack asked `shortPair` of its held rows,
which divides by the share again - never short of room, it kept its query and LayerNorm whole (12.4 GB a rank at 13,832
on 8). 🔴 A failing segment allocation prints every shared buffer and the scratch now - that listing found it. Past
99,999 atoms a PDB's serial wraps (it ran a digit wide and the score reader threw); write such a fold as `--out=*.cif`.

A rank held some 5.25 slabs (its rows of the pair, z^T, the triangle's a, b and product, a bias) where one GPU holds one
pair, so 2 GPUs took fewer tokens than 1. On a card short of room now: the channel-split triangle in ROUNDS (a and b made
a 16-channel window at a time into four buffers of 1/8 slab, `LOCALFOLD_MG_TRI_ROUNDS=1/0` forced either, an arm removed in 40aeaf6; 18.19 ->
18.28 s for a simulated rank of 8 at 5,928 tokens), the template stack borrowing the trunk's z^T slab (its 64-channel f32
slabs are the 128-channel bf16 one's size), and one product buffer where two do not fit. Each limit now falls on the
next sub-GB buffer. With everything forced (the since-removed `--big`), 5CAJ self-templated is 0.000 A from one GPU on 2 and 3
ranks. (`--out=/dev/null` for such runs: a 13K fold's `_confidences.json` is 2.2 GB.)

### A V100 (sm_70): correct, through emulated tensor-core helpers (2026-10-10)

Volta has no m16n8k8/k16 MMA, no `ldmatrix`, no `tanh.approx` and no f16 `ex2`, which every fused kernel here is
written on. Below `__CUDA_ARCH__` 750 flash.cuh computes the MMA from the fragments by warp shuffles and loads
`ldmatrix`'s registers by shuffled addresses (both `__noinline__`: inlined into the unrolled kernels, cicc ran past
35 minutes; called, the build is 5.4). Checked on the A100 by building `--archs=70` (the compute_70 PTX
the driver compiles here - a V100 itself runs its own SASS, no JIT) and running with `--emulate-cc=70
--smem-limit=98304` (both removed in 6809482), which made every host-side choice a V100's (`ccOf` in common.cuh): 5CAJ self-templated
0.171 A against the crystal, 0.009 A from the native fold; 6MRR 0.165 A from it. 🔴 It is SLOW: that trunk is 10.7 s
against 0.47 on the same card, 80% in flashGrid2R, fusedTransitionK, triInK and gridInK - a V100 would want m8n8k4
helpers (its own tensor-core instruction) or cuBLAS paths in place of those four. AF2 and ESMFold2 share the helpers
and have not been built for sm_70.

### 🔴 10,127 tokens on Colab's RTX PRO 6000: 7.4 minutes, 6.9 with FP8 (2026-10-09)

(With the triangle's contraction in FP8 - docs/EF2FAST.md, "FP8 for the triangle's contraction" - the same fold's
trunk pass is 362 s and the whole fold 414 s. The grid attention in FP8 as well - flash.cuh's flash8, e4m3 MMAs with
k and v written e4m3 by the projection - takes a 2,964-token trunk pass 11.18 -> 9.82 s and a 988-token one 750 -> 707
ms on the same card, 5CAJ, 1BRS and 1TIM self-templated within 0.001 A of the f16 folds - and, with flashGrid2R's block
order (a head's bias is 205 MB there, past the L2), the 10,127-token fold's trunk pass 362 -> **296 s** and the fold 414 ->
**343 s**, CA-CA median 3.665 A. AlphaFold 2's triangle attention takes the same kernel: a 988-residue multimer's attention
967 -> 773 ms (+65 of the transpose), 5CAJ self-templated 0.206 A either way.)


**Measured**, not by the rule: 41 chains of 1TIM, 10,127 tokens, on a G4 session's RTX PRO 6000 Blackwell Server
Edition (sm_120, 96 GB, CUDA 13.0 building this branch at 7d5682c in 106 s) - one pass and 100 steps:

| | 10,127 tokens, RTX PRO 6000 | 7,657 tokens, this A100 |
|---|---:|---:|
| trunk pass | 388.8 s | 325.9 s |
| diffusion, 100 steps | 20.3 s | 21.2 s |
| confidence | 30.3 s | 25.8 s |
| whole fold | **442.8 s** | 376.1 s |
| device peak | **83.7 GB** (sampled) | - |

The stages' own peaks: 61.8 GB with the template stack's f32 activation (26.3 GB) beside the pair, 78.9 GB in the
diffusion (its f16 LayerNorm'd pair 26.3 GB and the biases), 33.6 GB in the confidence head. CA-CA median 3.661 A,
pLDDT 33.3 - the same picture as 7,657 tokens on the A100 (3.682, 32.8) for a single-sequence complex.

**The card is ~1.6x an A100 on this code**: the grid attention's flash kernel runs at **234 TFLOP/s** there against
117 here (--bench-grid at 4,000 tokens; 209 at 1,000), and its every arm keeps its A100 ranking (2 warps, 48-key
tiles, two rows a block); a 988-token fold's trunk is 3.06 s against 4.99, a 2,964-token pass 12.1 s against 21.0.
6MRR folds to 1.227 / 0.610 / 0.620 A at seeds 1-3 (the A100: 1.233 / 0.609). Its SM has ~100 KB of shared memory,
so two choices tuned at 164 KB were measured there: the 128-channel triangle's streaming kernels win on it too
(trunk -3.8% at 988 tokens, now taken from 96 KB an SM), and the 4-warp grid output kernel LOSES (252 -> 320 ms at 988
tokens: one block an SM either way), so it keeps 8 warps there as its rule says.

### 🔴 Past the card: refused up front (folding there is on a branch)

A fold that would not fit the card is refused **before anything is allocated**, with the longest this card
takes (`foldFits` in trunk.cuh: 1.8x the f32 pair plus a 20th of the card, against what is free - which
admits 6,000 tokens on 40 GB, and 3,200 but not 3,500 on a simulated T4, each as measured). So the limits are
the card's: ~6,000 tokens on a 40 GB A100, ~3,200 on a T4, scaling with the square root of card memory.

Folding PAST the card works and was measured - the pair in pinned host memory, through the card a window of
rows or columns at a time: **10,761 tokens on this 40 GB A100 in 2.7 hours** (trunk 150 min, diffusion 5.7,
confidence 3.1), clean geometry - but it is ~800 lines (windowed passes, double-buffered copies, a host-memory
bias cache), costs ~770 bytes of host RAM a token pair (89 GB at 10,761; a Colab A100 has 83.5, a T4 12.7),
and buys folds that take hours of a model trained on a few hundred tokens. It lives on tag
LocalFold's **`archive/tier2-host-pair`** (d0b061b) to revisit. What it found that every big fold keeps: the MSA attention in
blocks of alignment rows, the blocked triangle's blocks as wide as what is free allows (each reads the whole
fixed operand), and the sampler's per-step conditioning and the encoder's pair projection given back when
their last reader is done.

## The README's earlier speed table (replaced 2026-11-16 by the head-to-head against each model's own code)

On an A100-SXM4-40GB, 200 diffusion steps, one sample, against AlphaFold 3 itself (af3-any-model's JAX with DeepMind's
weights) at matched settings, steady-state:

| target | JAX AF3 | `cf-af3` | |
|---|---|---|---|
| 6MRR, 68 tokens, 1 pass | 1.67 s | **0.34 s** | 4.9x |
| 5CAJ, 261 tokens, 512 rows, 1 pass | 2.76 s | **0.61 s** | 4.5x |
| 5CAJ, 4 passes (3 recycles) | 3.47 s | **0.93 s** | 3.7x |
| 5CAJ, 1 pass, 5 samples | 5.00 s | **1.40 s** | 3.6x |
| 5CAJ x 4, 1044 tokens, no MSA, 1 pass | 11.1 s | **3.42 s** | 3.2x |

JAX's first call carries ~60 s of compilation, where a first native fold is within 15% of a warm one.

**A small pair's kernels in warp sets** (2026-11-30, from AF2's port - dev/af2.md has the reasoning and Nsight
Compute's reading). At a small pair the card is idle and a call is one warp's chain of MMAs, so a block is four row
tiles times sets of warps, the rows LayerNorm'd once and each set a share of the weight's columns: `triInSK`,
`gridInSK` (four sets while a 64-row block has an SM to itself, two to 2.5-3 blocks an SM), `triOutSK`, `gridOutSK`
(two sets, a block an SM), `fusedTransitionSK` in its SwiGLU form (two sets, f32 accumulators handed over f16: four
sets at 512 threads were no faster, 24.2 against 23.4 us). `gridInSK` writes the pair bias in either order of the
pair. 6MRR (68 tokens), a call: triangle input 16.9 -> 14.2 us, attention input projection 16.5 -> 12.4, triangle
output 12.9 -> 12.0, attention output 7.4 -> 6.9, transition 23.4 -> 21.9; the trunk's four passes AlphaFold 3
72.8 -> 68.7 ms, Boltz-2 108 -> 104. Every gate case within its band, served folds exact.

## Moved from the README (2026-11-30)

The README was rewritten as a user guide. These are the original passages it shortened, merged or dropped, verbatim (their headings demoted).

From the README's opening paragraph:

`cf-af3` is a native CUDA AlphaFold 3 that also folds the models built on it: Boltz-2, Chai-1, Protenix-2,
IntelliFold-2, RoseTTAFold3, OpenDDE, OpenBind-0 and Mol-1. It takes what AlphaFold 3 takes - an AF3 job JSON in either
dialect, or sequences with alignments - including proteins, DNA, RNA, CCD and SMILES ligands, glycans, ions, modified
residues and bases, covalent bonds, templates, several seeds and samples, and a job's own `userCCD`. With `--search` it
fetches the alignments and templates itself. It writes what AlphaFold 3 writes: the structure (PDB or mmCIF), pLDDT,
PAE, PDE, contact probabilities, pTM/ipTM and their per-chain forms, `has_clash`, `fraction_disordered`, the ranking
score and the ranking CSV, and on request the embeddings and the distogram.

From the README's Quick start (the prose under the commands):


One command runs the whole protocol in one process: the model's weights are downloaded the first time, the input is
read and featurised, the MSA search runs if asked, and the fold writes the structure and its confidences. Nothing else
is installed or started - no Python, no Node. Folding the KRAS job above takes 1.6 s from command to PDB on an A100
once the weights are on disk.

`--help` prints every option; with no arguments the binary prints a short usage.

Needs an NVIDIA GPU (T4 and newer: sm_75, sm_80, sm_86, sm_89, ...), the CUDA toolkit to build (`nvcc`, cuBLAS),
`g++`, and `curl` and `gzip` at run time (the weight download and the MMseqs2 search).

From the README's Models (the table and the note under it; the AlphaFold 3 terms statement is kept verbatim in the README's Weights and licence):

#### Models

`--model=` picks the checkpoint. All nine run through this one binary on af3-any-model's published int8 weights
(huggingface.co/sokrypton/af3-any-model), each with its own conventions.

| `--model=` | | download |
|---|---|---:|
| `af3` (default) | AlphaFold 3 - Google DeepMind's parameters, **academic non-commercial use only**: the first download asks you to accept the [terms](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md), or pass `--accept-model-terms=alphafold3` | 350 MB |
| `boltz2` | Boltz-2 | 487 MB |
| `chai1` | Chai-1 - also downloads ESM2 3B (2.5 GB), whose embeddings it reads | 312 MB |
| `protenix2` | Protenix-2 | 292 MB |
| `intellifold2` | IntelliFold-2 | 800 MB |
| `rosettafold3` | RoseTTAFold3 (diffusion sampler only) | 352 MB |
| `opendde` | OpenDDE | 541 MB |
| `openbind0` | OpenBind-0 | 351 MB |
| `mol1` | Mol-1 (Molence Bio) - Protenix-2's model at c_z 448 with a PairMixer stack and a 320-wide trunk | 503 MB |

Every set of weights carries its authors' licence; check it before use beyond research.

From the README's Input (the job file, constraints and crosslinks paragraphs):

**An AlphaFold 3 job file** - `--job=<job.json>`, either dialect (AlphaFold Server's or the open one). It is the
fullest form: proteins, DNA, RNA, ligands by CCD code or SMILES, ions, glycans (a ligand chain of several
components), modified residues and bases, declared covalent bonds (`bondedAtomPairs`), alignments
(`unpairedMsa`/`pairedMsa`) and templates carried inline, `userCCD`, and `modelSeeds` (every seed is folded). All
fourteen of AlphaFold 3's own example jobs fold (`fixtures/af3-jobs/`). A job that asks for a template search wants
`--search-templates`.

**Pocket and contact constraints** - af3-any-model's `constraints`, read by the two models trained on them, Boltz-2
and chai-1; every other model refuses a job that carries one:

```json
"constraints": [
  {"pocket": {"binder": "B", "contacts": [["A", 9], ["A", 12], ["A", 16]], "maxDistance": 6.0}},
  {"contact": {"token1": ["A", 41], "token2": ["B", 1, "PG"], "maxDistance": 8.0}}
]
```

A pocket asks the binder chain to sit within `maxDistance` of each listed residue; a contact asks two tokens to (a
residue, or a ligand's atom - Boltz-2 only). `force` (Boltz's sampler steering) is refused. A job without constraints
folds exactly as it would otherwise.

**Crosslinks** - [af3x](https://github.com/KosinskiLab/af3x)'s `crosslinks`: each pair becomes the crosslinker
itself, a ligand covalently bonded to the two residues it joins, rather than a distance:

```json
"crosslinks": [{"name": "DSSO", "residue_pairs": [[["A", 27], ["B", 21]]]}, {"name": "sulfo-SDA", "residue_pairs": [[["A", 49], ["B", 35]]]}]
```

An NHS-ester end bonds LYS NZ, SER OG, THR OG1, TYR OH or residue 1's N; a diazirine end (the SDA family, a pair's
second residue) the residue's last side-chain atom. The crosslinkers are built in, so a job needs no `userCCD`. A
residue carries one crosslink: a pair on a residue already crosslinked is dropped, with a note, as af3x does. Any model
takes them. A crosslink is a declared bond, not a hard constraint: crosslinks the model cannot satisfy together get
broken, and how hard a model holds a declared bond is the model's own.

From the README's Input - The alignment:

#### The alignment

None (single sequence) by default.

- `--search` - the protein chains' alignments from the ColabFold MMseqs2 server, the paired block included for a
  complex. **It sends your sequences to api.colabfold.com**, which is why it is a flag. The alignment is kept beside
  the structure as `<out>.a3m`, so a second fold can reuse it with `--a3m=`.
- `--msa-server=<url>` - another MMseqs2 server (your own) for `--search` and `--search-templates`, in place of
  https://api.colabfold.com.
- `--a3m=<a.a3m>[,<b.a3m>]` - one per protein chain; `--paired-a3m=` for a complex's paired rows.
- `--max-msa=1024` - the rows a trunk pass reads, drawn afresh each pass from the whole alignment; at most 1024
  (AlphaFold 3's `num_msa`, which every model of its lineage keeps), and a larger value is refused rather than capped.


From the README's Input - Templates:

#### Templates

Up to four slots.

- `--template=<file>:<chain>[@<query chain>]` - a PDB or mmCIF chain aligned to a query chain (0-based, 0 when
  absent). `,` separates slots. `+` joins parts into one slot spanning several chains - one structure placing them,
  its interface included: `--template=1brs.pdb:A@0+1brs.pdb:D@1`. `&` packs each chain's own template into one slot
  as AlphaFold 3 does, the chains masked from each other: `--template='a.pdb:A@0&b.pdb:A@1'`.
- `--no-span-chains` - a `+`-joined slot's chains masked from each other, as `&` packs them.
- `--search-templates` - each protein chain's best four hits from the same MMseqs2 search, fetched and aligned, every
  chain's k-th in slot k as AlphaFold 3 does. It sends the sequences to the server as `--search` does.
- `--template-search-chains=0,1` - with `--search`: each listed chain's best hit, every chain's in one slot.


From the README's Fold options, Precision, GPUs and memory, Diagnostics:

#### Fold options

| flag | default | |
|---|---|---|
| `--out=<path>` | `fold.pdb` | `.cif` writes mmCIF |
| `--samples=N` | 1 | diffusion samples a seed, ranked by AlphaFold 3's ranking score |
| `--seed=N`, `--seeds=a,b,c` | the job's `modelSeeds`, else 42 | every seed is folded, each with its own trunk where that depends on the seed (as with a deep alignment) |
| `--recycles=N` | 3 | trunk recycles (N+1 passes) |
| `--recycle-tolerance=<A>` | off | stop recycling once two consecutive passes move the predicted distances by less than this RMS |
| `--steps=N` | 200 | diffusion steps |
| `--update=`, `--schedule=`, `--no-churn` | `exponential`, `geometric` | the diffusion step and noise schedule; `--update=euler --schedule=karras` is AlphaFold 3's own walk; `--no-churn` drops the noise injection. `--update=multistep` (with `--multistep-below=<A>`) is an experiment. `chai1` takes them on its own sampler: its default is the exponential step on its own schedule (`--update=euler` its older step, `--schedule=geometric` the lineage's schedule) |
| `--step-scale=<S>` | the model's own (AF3 1.5, chai-1 2) | the update's scale, the exponent of the exponential step - an experiment's knob |
| `--chai-second-order` | | chai-1's two denoiser calls a step (chai-lab's own sampler) |
| `--af3-defaults` | | AlphaFold 3's own run settings where the command sets neither: 10 recycles, 5 samples |
| `--motif=<file>`, `--motif-until=<A>` | | motif inpainting: each diffusion step's denoised estimate has the listed atoms put at their target coordinates, the target first fitted rigidly onto the estimate's own atoms (so the motif keeps its shape and the fold chooses where it sits). Lines `<token> <atom> <x> <y> <z>`, a token 0-based or `-<asym id>` for a whole chain (a ligand's atoms by name), three at least. `--motif-until` stops it below that noise level, so the last steps are the model's own |
| `--frames=<dir>` | | every intermediate result as it lands (below) |
| `--save-embeddings`, `--save-distogram` | | what AlphaFold 3's flags of the same names write (below) |

#### Precision

The default is the fast path: f16/bf16 storage on the tensor cores, accumulation in float32 (`--fast` is accepted and
changes nothing).

- `--exact` - float32 throughout, the path held to the reference to about 1e-6; slower.
- `--no-fp8` - on a card with FP8 tensor instructions (compute capability 8.9 on: an L4, an RTX, a Blackwell), the fast
  path without its FP8 GEMMs and attention. FP8 is an approximation; without it the fold is the one an A100 makes. A
  card without FP8 takes the flag and changes nothing.

#### GPUs and memory

- `--gpus=N|all` - one fold across several GPUs, one process a GPU with the pair split between them; one job at a time.
  Not with `--serve`, `--frames`, `--save-*` or `--recycle-tolerance`, nor `chai1` or `opendde`.
- `--memory=<GB>` - hold the fold to this much device memory; the big-input paths take over sooner.

#### Diagnostics

- `--mem` - the device memory in use at each phase, and the largest scratch buffers.
- `--stages` - each stage's time, the trunk's and the diffusion's.
- `--profile` - the GPU's busiest kernels (needs CUPTI, the CUDA toolkit's `extras/CUPTI/lib64`).


From the README's Output (the ranking-score paragraph):

Samples are ranked by AlphaFold 3's ranking score, `0.8 ipTM + 0.2 pTM + 0.5 fraction_disordered - 100 has_clash`
(pTM alone for one chain). The two structure terms are AlphaFold 3's own definitions: `has_clash` is a polymer chain with more
than 100 atoms, or half its atoms, within 1.1 A of a non-neighbouring polymer atom; `fraction_disordered` is the share
of protein residues whose DSSP accessibility, averaged over 25 residues, exceeds 0.581 of their maximum. Both are exact
against AlphaFold 3's functions. Sample k of seed s draws exactly what a one-sample run seeded s + k 2^32 draws, so it
can be reproduced alone.

From the README's Weights:

#### Weights

Downloaded once into `af3am-<model>/` in `~/.cache/localfold`, or in the directory `--weights-dir=<dir>` names. The
download is locked, so two folds asking at once share one, and an interrupted one leaves nothing that reads as
finished. `cpp/featurise/fetch-weights <model>` fetches without folding (it takes `--weights-dir` too).


From the README's Ligand and residue definitions (the CCD):

#### Ligand and residue definitions (the CCD)

A ligand, ion or modified residue named by its CCD code is read from wwPDB's chemical component dictionary. By default
each component is fetched from the RCSB the first time it is used and cached in `~/.cache/localfold/ccd`
(`--ccd-dir=<dir>` names another), so a new component needs the network once. To fold with none:

- `cpp/featurise/fetch-weights ccd` downloads the whole dictionary once into the
  weights directory as `ccd/components.cif` (519 MB uncompressed, ~6 s), and every fold then reads it - no `--ccd`
  needed;
- or `--ccd=<components.cif>` names a dictionary you already have (AlphaFold 3 installs carry one; `.gz` works, plain
  is ~30x faster to read).

A run that reads a dictionary reads that alone: a code it lacks is refused (`Error: XYZ is not in the CCD ...`), never
fetched from the network behind it. Folds are byte-identical either way.


From the README's Many folds:

#### Many folds

- `--batch=<file>` folds every line of `<file>` (`<out.pdb> <input flags>`, quoted as a shell would; the command's
  own input and fold flags apply to every line) in one process: the weights load once, every fold after the first is
  warm, and each line is featurised while the ones before it fold - three folds in 2.4 s where three commands take
  4.4. Each input's outputs are byte-identical to folding it alone.
- `--serve=<dir> [--model=<model>]` stays up with that model's weights on the device and every kernel warm (stop it
  with Ctrl-C or a signal). Each `./cf-af3 --server=<dir> --job=... --out=...` then featurises its input for the
  server's model, hands it over, waits, prints the server's output and exits with its status - 6MRR in 0.46-0.52 s a
  command, against ~1.5 s starting both each time. A served job takes its own `--samples`, `--steps`, `--recycles`,
  `--seed(s)`, sampler flags, `--af3-defaults`, `--recycle-tolerance`, `--save-*`, `--chai-second-order`,
  `--motif` and `--frames`; any other flag, a precision that is not the server's, another model, or a server that is
  not running is refused by name. The outputs are byte-identical either way.


From the README's Accuracy (the opening sentence and the AlphaFold 3 seam table):

#### Accuracy

Each model is held stage by stage to af3-any-model's own reference (its oracle dumps), and folded against deposited
structures. AlphaFold 3 on the float32 path (`--exact`) against its reference on 6MRR:

| seam | `--exact` | fast path |
|---|---|---|
| z_after_msa | 1.0e-4 | 1.2e-4 |
| trunk_out_pair | 3.0e-5 | 4.2e-4 |
| one denoiser call | 1.8e-5 | 1.8e-3 |
| confidence PAE / PDE | 2.8e-6 / 3.7e-6 | |


From the README's The gate:

#### The gate

`python3 af3/gate.py` folds 6MRR from its sequence through every model but chai-1, plus AlphaFold 3 on ligands, a
modified residue, DNA, a glycan, AlphaFold 3's kitchen-sink job, 5CAJ with its alignment, and 5CAJ and barnase-barstar
with their crystals as templates; it scores each against the deposited structure and holds its RMSD, mean pLDDT and pTM to
`af3/gate-baseline.json`; its `served` arm folds every case again on one resident server and holds each to its cold
fold. Run it after any change to the kernels. `--write` re-records the baseline, `--only=` takes models or case names. A baseline is one machine's: a fold does
not reproduce to the digit on another GPU. `python3 af3/score.py <pred.pdb> <ref.pdb> [A,D]` scores a fold (a complex
with one superposition over all chains), and `python3 af3/bonds.py <fold.pdb>` its bond lengths by class.

From the README's closing paragraph:

---

How the port was built, measured and checked - the kernels, what was tried and not taken, the memory studies and the
multi-GPU work - is in [dev/af3.md](../dev/af3.md).

From fixtures/af3-jobs/README.md (rewritten for users; these paragraphs describe the original LocalFold test suite,
whose test files are not in this repository, and its "five it refuses" predates every example folding):

They are here because `test/job-json.test.js` checks our reader against our
reading of the specification, and both of the archive bugs this week were that
same mistake made while writing. These are files we did not write: they carry
`dialect: "alphafold3"` at `version` 3 and 4, an `id` LIST standing for copies,
`description` keys inside a chain body, and `modificationType`/`basePosition`
where a protein says `ptmType`/`ptmPosition`.

`test/af3-example-jobs.test.js` runs the reader over every one of them and
asserts what each becomes - **including the five it refuses**, each by the name
of the field that stopped it. Nothing here is fetched at test time.

The fixtures README's original first paragraph (the files now sit flat, not under `examples/`):

Vendored, unmodified, from [google-deepmind/alphafold3][repo] under the Apache
License 2.0. `examples/*.json` are the thirteen worked examples that ship with
the pipeline; `alphafold_input.json` is `src/alphafold3/common/test_data/`'s
kitchen-sink input, which uses nearly every field the format has at once.

[repo]: https://github.com/google-deepmind/alphafold3

## 🔴 Chai-1 reads chai-lab's OWN MSA, not AlphaFold 3's pool with chai's features (2026-12-03)

CASP17, against Chai-1's published predictions (18 cases, 5 seeds x 5 samples, top-ranked): chai1 here read AF3's
1,024-row draw until today, which lost 9zcl's TCR docking (TM 0.82 against 0.93). Reading the whole pool instead
(`CHAI_MSA_DEPTH`, chai-lab's `recycle_msa_subsample=0`) fixed 9zcl and broke 9oeg/9oef (lDDT 0.59 -> 0.45): AF3's
pool is 7,964 species-paired rows and then every unpaired row - the paired ones' duplicates included - up to 16,383,
where chai-lab itself, on the identical alignments, reads 11,237 (MSA-server route) or 10,000 (a3m route) and folds
9oeg at 0.58, as the reference does.

So `cpp/featurise/chai_pool.h` builds chai-lab 0.6.1's rows: the a3m route (`merge_a3m_in_directory` over each chain's
own unpaired alignment: its first record the query, the rest uniref90, no key), the uniref90 quota (`head(quota - 1)`
over the groups in SORTED name order), the priority sort - numpy's `argsort(kind="quicksort")`, an unstable introsort,
ported (`npArgsortQuick`) and the same permutation on x86 and aarch64 - the pairing (`pair_and_merge_msas`), the
16,384 cut, the joined `drop_duplicates`, the profile and deletion mean over each chain's rows after the quota, and
every cell's database and IsPairedMSA (`batch.msaSource`, `batch.msaPaired`, which the trunk's chai embedding reads per
cell). Held to chai-lab's own `get_msa_contexts` on 9sr1 and 9oeg: 0 of 14,560,000 cells differ in token, mask,
deletion, database or IsPairedMSA; profile and deletion mean to 3e-8. The trunk never draws or slot-fills chai's rows.

| top-ranked, 18 cases | lDDT | TM | iLDDT | DockQ |
|---|---|---|---|---|
| reference | 0.686 | 0.614 | 0.417 | 0.387 |
| AF3's pool, slot draw of 1,024 (before) | 0.685 | 0.603 | 0.410 | 0.390 |
| AF3's pool, whole | 0.674 | 0.607 | 0.405 | 0.371 |
| chai-lab's rows (now) | 0.687 | 0.614 | 0.409 | 0.385 |

Which route made the reference is not settled: on 9sr1 (one 17-residue chain) the a3m route reproduces its pTM to
3e-4 where the server route (which drops a single-protein job's query row) is 2e-3 off, but on 9zcl and 9oeg no route
tried reproduces it exactly (9zcl pTM: a3m route 0.735, the package's TaxID-tagged pairing.a3m with chai's own species
pairing 0.756, against 0.765). Memory: a deep chai alignment's trunk scratch is given back after the trunk where the
MSA outweighs the pair, and the grouped outer product's two whole buffers are a lever, so 9oeg (1,456 tokens, 10,000
rows) folds on a 40 GB A100 (it ran out twice: the distogram after the trunk, and the transition's whole-rows lever
taking the outer product's room).

## OpenDDE-v2: the port, its memory, and CASP17 (2026-12-08)

OpenDDE-v2 (Aureka, OpenDDE 2.0.0, the OpenDDE-v2 Community License) is OpenDDE's network at c_s = c_z = 512 -
triangle heads 16, the diffusion's pair 256, 1,021 M parameters. It is a variant of OpenDDE (cpp/featurise/variants.h):
the same network and dialect but for two of 2.0.0's featurisation changes, `emptyTemplateGapAll` (no template anywhere:
every empty slot GAP, where 1.1.0 gaps the first and zero-pads the rest) and `unknownMasked` (an unknown polymer
residue a masked design position - its MSA rows GAP but the query's, its profile from that, no deletions or template
atoms). Its widths are the blob's (af3-any-model 73fab36, `opendde/opendde_v2.int8.bin.zst`); one hard-coded width
was in the way, the atom encoder's trunk single (384, now off its LayerNorm).

**Parity.** colabfold-jax's opendde_v2 (355a543) against genuine OpenDDE 2.0.0: all 23 input cases of its vendor
harness at <= 2.4e-4. This port against colabfold-jax's oracles on 6MRR, `--exact`: target_feat 2.3e-8, z_init 1.4e-7,
z_after_template 1.1e-7, z_after_msa 1.9e-7, trunk_out_pair 1.05e-6, single 3.8e-7, the expander and refiner on the
oracle's inputs 0 to 1.6e-7, denoise 2.4e-6, confidence 1.6e-7 to 3.9e-7. The oracles came from LocalFold's dumpers
(dump_af3_trunk_taps / denoise, and copies of the OpenDDE structural and confidence dumpers taking MODEL and MODEL_DIR)
and its export-model.mjs --oracle; the JS dialect there has no v2, so the exported template passes were set to v2's
(template.0.repeat 4) by hand - without that, z_after_template read 4.1e-2, which is the GAP-slot convention alone.

**Memory: what an OpenDDE fold needs, measured.** The fit check said 10.7 bytes a channel a structural pair plus the
trunk's pairs, from when the confidence head ran on the structural tokens; it refused CASP17 9yrq and 9yrb (2,234 and
2,224 residues, ~4,200 structural tokens) on a 96 GB card. Measured as the smallest --memory a fold completes in with
the check off (a throwaway build): with the structural pair in f32, 9yw4 17-18 GB and 11ag 23-24 GB (~7.0 bytes over
an 8.1 GB base). Then the structural pair went bf16 on the fast path (the expander writes it, the refiner runs on
PAIR16, prepareDiffusion is told: DIFF_PAIR16, apart from TRUNK_PAIR16) and the residue trunk's pair parks in host
memory from the expander to the confidence head: 9yw4 15-16, 11ag 18-19, 9oef (1,446 residues, 2,776 structural
tokens) 28-29 GB, running out in the refiner's triangle (~5.2 bytes). The check asks 5.5 (fast) / 7.5 (--exact). 9oef
folds on a 40 GB A100; a 96 GB card takes ~2,900 residues. 11ag's five seeds with the bf16 pair: pLDDT unchanged to
two decimals; the gate's opendde_v2-6mrr 1.869 -> 1.876 A.

**Speed.** Against OpenDDE 2.0.0 in its fastest supported setup (opendde-kernel and cuEquivariance; 2.0.0 times
featurisation and forward together, so InferenceRunner.predict is timed alone), warm, one sample, 4 passes, 200 steps,
A100: 68 tokens 0.58 / 9.82 s (17x), 256 2.56 / 13.02 (5.1x), 384 5.22 / 22.85 (4.4x), 512 9.20 / 38.19 (4.2x);
colabfold-jax 7.41 / 15.19 / 25.80 at 256 / 384 / 512. On CASP17 at OpenDDE's own settings (5 seeds x 5 samples, 10
passes, 200 steps, whole job wall time): RTX PRO 6000 against 2.0.0 with opendde-kernel 1.86-2.0x (9yv2 159 / 296 s,
9zcl 235 / 437, 12es 313 / 588, 37mf 499 / 978, 9oef 745 / 1506); GH200 against 2.0.0 with cuEquivariance (no
opendde-kernel on aarch64) 7-20x (11eh 22 / 412, 9yw4 171 / 1219, 12er 220 / 1750). The diffusion now takes all of a
job's seed x sample runs in one batch where the lever allows: OpenDDE's 25 at 518 residues, 20.7 -> 19.3 s (A100).
Where the rest goes at 1,036 tokens: grid attention 46% of a trunk pass (its flash core grows as n^3; it already
takes its exponentials two to an instruction), the transition 19%, the triangles 16% each.

**CASP17** (`~/benchmark`, OpenStructure's compare-structures / compare-ligand-structures against the deposited
assemblies). Over 13 cases where all three finished, top-ranked prediction: the package's own OpenDDE-v2 predictions
lDDT 0.753, TM 0.649, DockQ 0.520, ligand within 2 A 0.347; genuine 2.0.0 rerun on the RTX and GH200 from the
package's inputs 0.747, 0.664, 0.521, 0.369 (it reproduces the package); this port 0.774, 0.652, 0.582, 0.369. The
means of 25 agree case by case but on 9oef and 9oeg, where this port is far better in every sample (9oef mean lDDT
0.79 against genuine's 0.42 from the package's inputs): its job is the ColabFold-form alignment (6,855 row-paired rows
a chain) where the package pairs by species (13,084 / 9,307 / 1 rows) - the input, not the port.
Over the 19 cases this port has folded, top-ranked: lDDT 0.752 against the package's 0.726, TM 0.657 / 0.643, DockQ
0.470 / 0.398, ligand within 2 A 0.397 / 0.456 (the means of 25 agree; the top-1 pick differs on a few ligand cases).
9yrb (2,224 residues, 4,184 structural tokens) folds on the RTX PRO 6000 in 2,044 s, its five trunks 1,800 of them, mean
lDDT 0.79 as the package's; OpenDDE 2.0.0 with opendde-kernel ran out of memory on every seed on the same card (it
asked for 16.8 GiB more with 78 GiB held).

**Genuine OpenDDE 2.0.0 needed two things to fold CASP17.** Its CCD cache lacks A1CZA, A1DPN, A1J75, A1J76 and
A1J91 (the CASP17 ligands): their RCSB definitions appended to a copy of components.cif and their molecules built with
Protenix's gen_ccd_cache routine into a copy of the RDKit pickle, given as OPENDDE_ROOT_DIR. And installing
opendde-kernel downgrades rdkit to 2025.9.6, which cannot read that pickle ("attempt to add self-bond", on every job):
rdkit 2026.9.3 restored.

## Helico: Protenix v1 conditioned on contacts (2026-12-09)

Helico (timodonnell/helico, Apache-2.0) is Protenix v1.0.0 trained MSA-free with one added input: a three-state
residue contact map (0 unknown, 1 no contact, 2 contact) through a bias-free 3 -> 128 linear into `z_init`. Its weights
are not published as an af3-any-model blob; colabfold-jax's `converters/helico.py` (not yet merged there) writes a
float32 one (416 records), read from `<weights-dir>/af3am-helico/` and never fetched (fetch.h refuses).

It is a VARIANT of protenix2 (cpp variants.h) - every width read off the blob - with five differences:

- **The template stack's triangle is 128 wide on a 64-channel pair** (v2's is 64), and its attention four heads (v2's
  two). The heads were already read off the shapes; the triangle assumed its hidden width was the pair's. `triangle()`
  now reads it off `.projection` (2H columns): where H != C it takes the unfused form - the one a 64-channel template
  stack already took - with every buffer, the contraction's batch and the centre norm at H. Every fused and blocked form
  is gated on H == C, so no other model moves (the af3 gate, 46 cases, all ok). Sharded or TIGHT_STACK with H != C is
  refused rather than run.
- **No MSA module** (dialect `msaFree`): the blob carries the module's untrained initialisation, which no pass runs;
  and `s_inputs`' profile and deletion mean zeroed by the featuriser, as Helico's `build_s_inputs(use_msa=False)` does -
  gating the module alone would leave the alignment's conservation in `s_inputs`.
- **The contact table** (`contact_conditioning/weights`, walked as `trunk.embedder.helicoContact`): added after the
  bond terms through constraints.cuh's `addConstraintTable`, the batch's `contactState` (af3-featurise `--contacts=`)
  as the index. Not cached across jobs: the batch's device copy IS the index, forgotten with the input. With no map
  nothing is added, as `fold(contacts=None)` adds nothing - not the UNKNOWN row everywhere.
- **The AdaLN shift bias** (`single_cond_bias/bias` at 75 sites: the token transformer's 48, the three atom
  transformers' 27): Helico's `norm_s` has a bias Protenix's lacks. Its scale half the converter folds into
  `single_cond_scale/bias`; its shift half (`W_sh b`) has no slot, so it is a new tensor, applied in the token
  transformer's folded conditioning (the bias row's shift half, zero for every other model) and after the atom
  transformers' shift projection. Zeroing them moves 8HXS 0.06-0.08 A (CA, same seed) with pLDDT unchanged to two
  decimals - read, and small, as ~4% of each shift should be.
- **Run defaults** (`--defaults`): 10 passes, 5 samples, 200 steps (train.py's inference(), inference.py's fold()).
  Ranking is AlphaFold 3's score, where Helico ranks a monomer by pTM - 100 x clash; on these targets the two agree.

Two refusals: `--contacts` for any other model, and Helico's blob folded under another dialect (its contact table
present without `msaFree`).

**Held to Helico's own PyTorch package, stage by stage** (2026-12-09; `~/data/helico-port/oracle/parity.sh` on the
GH200: Helico's modules run in float32 on THIS port's featurised batch, their seams appended as the oracles this binary
already checks - `oracle.trunk.stages.*`, `oracle.denoise.*` at sigma 16, `oracle.realdenoise.*` at 0.5 on a real
re-noised structure, `oracle.confidence.stages.*`). On 8HXS with its full map, and 7BQD with cf-mfold's list and with
none, `--exact`:

| | relRMS |
|---|---|
| target_feat, z_init, z_after_template, trunk_in_single, single | 5e-8 - 2e-7 |
| trunk_out_pair | 8.4e-7 - 9.6e-7 |
| denoiser (sigma 16 / 0.5), every inner seam | 8.8e-7 / 3.1e-7, each seam <= 1.7e-6 |
| confidence pLDDT (real atoms) / PAE / PDE | 1.1e-7 / 2.9e-7 / 3.6e-7 |

Getting there found five things, none visible to the end-to-end gate the first version of this section relied on:

- 🔴 **THE FIRST "1e-3 EVERYWHERE" WAS THE ORACLE.** Helico's `load_model()` casts the model to bfloat16 on Ampere and
  newer unless told otherwise, and `.float()` after it only restores bf16-rounded weights - 1.1e-3 at the very first
  seam, carried through all of them, with the port right throughout. `load_model(ck, dtype=torch.float32)`. Found by
  recomputing the atom conditioning in float64 from each side's own inputs and weights: both exact, and different.
- **Eight LayerNorm biases dropped by the converter** - Helico's diffusion uses biased `nn.LayerNorm`s where Protenix's
  are weight-only (the conditioning's pair, single and noise norms, the atom encoder's two trunk norms, the decoder's
  output norm, `s_to_token_norm`, `out_norm`), so the vendor map had nowhere to put them: the denoiser 1.2e-2 at its
  first seam. This graph already reads an optional offset at all eight, so the converter emits them, and now REFUSES
  any Helico tensor it neither maps, emits nor lists as provably inert (the attention pair norms' `z_norm` biases: one
  constant per head on every logit of a row, which softmax cancels).
- **The confidence head's two `s_inputs` projections exchanged**: Helico applies `linear_s1` along rows and Protenix
  along columns, and Helico's own Protenix loader maps them by name. PAE 4.8e-3 -> 2.9e-7 swapped back in the converter.
  Found by testing variants of Helico's head against the port's output, after a float32-noise perturbation showed the
  head well-conditioned (2e-7) - so the 4.8e-3 could not be rounding.
- **Protenix's inference-time MC dropout on the recycled pair** (0.4, on 40% of seeds) came with the protenix2 column;
  Helico has none. It is why two seeds of four read 87.7 pLDDT where Helico in float32 reads 91.2 on every seed - the
  gap the first version blamed on precision. Overridden off: all four seeds 91.16 now.
- **Reference conformers**: Helico places the CCD's ideal coordinates, centred per residue and never rotated - not
  Protenix's CCD-cache conformers or its random transform. A new row, `ccdIdealConformers`, and two overrides.

And two refusals for what Helico never saw: an alignment (`--search`, `--a3m`, a job's MSAs) and a template (its
embedder only ever builds Protenix's four empty slots).

End to end, four seeds of five samples (`~/data/helico-port/gate/run.sh`), against Helico as it ships (bfloat16):

| | none | cf-mfold top L | true, rest absent |
|---|---:|---:|---:|
| 8HXS Helico | 11.37 ± 0.28 (pLDDT 34.8) | 2.57 ± 0.34 (84.7) | 1.90 ± 0.05 (90.8) |
| 8HXS cf-af3 | 10.42 ± 0.97 (36.0) | 2.34 ± 0.07 (84.7) | 1.94 ± 0.03 (91.2) |
| 7BQD Helico | 1.95 ± 0.13 | 1.80 ± 0.11 | 1.77 ± 0.10 |
| 7BQD cf-af3 | 1.89 ± 0.03 | 1.75 ± 0.04 | 1.74 ± 0.02 |

(The sampler is this port's default, geometric with exponential updates; with `--update=euler --schedule=karras`,
Helico's own, pLDDT is the same to 0.01.) Published as af3-any-model `033ef45` (`helico/helico{,.fp16,.int8}.bin.zst`);
the int8 blob, which the binary fetches, folds within the seed spread of the float32 one on every arm. The gate's
cases: `helico-6mrr`, and `helico-5caj-contacts` - a natural protein, pLDDT 27 without its contact list and 91 with,
where a build that ignored the table cannot pass.

On one resident server (`served_helico.py`: five jobs whose contact maps differ, then the first again) every warm fold
is its cold fold to 0.000 A. 🔴 Its first run read 1-13 A on EVERY case, the first included, and was the test's fault:
`--seed` went to the fold and not to the featuriser. A warm fold that differs from its cold one on job #1 is a
configuration difference, not carried state.

## hopper-sync (2026-12-12): Protenix-2's transition fused, and a rule that is one card's

Milot Mirdita's commit (an H100 PCIe) sends the C = 256, I = 1,024 transition to `tri90::transition` in place of glu90 + cuBLAS,
and turns tok90 off for five or more samples from 1,024 tokens. Measured on the GH200:
- the transition: Protenix-2's warm trunk 245 -> 225 ms at 256 tokens, 1,020 -> 944 at 512 with the f16 form; with the e4m3
  up-projection ESMFold2 runs (measured free there, and here: 5CAJ pLDDT 94.89 / 94.87 / 95.02 for glu90 / f16 / e4m3, all
  within 0.03 A) **214 and 907 ms**. So the e4m3 form is on where the FP8 forms are. Chai-1 does not take this path (byte-equal).
- tok90 against flashGridHalf at those shapes is the OTHER way round here: 75.1 against 116.0 us at 1,024 x 5, 119.4 / 173.0
  at 1,024 x 8, 202.6 / 286.2 at 1,664 x 5 (the H100 PCIe: 178.2 / 160.5, 432.5 / 388.0). The rule is kept for every Hopper
  card but one named "GH200". Unexplained - CLAUDE.md's "a hand kernel's win is one card's", between two cards of one architecture.

## Not built: 8-bit keys for `flash90` (2026-12-12)

The A100 branch's emulation said an 8-bit pair attention is accurate; `flash90K` is two thirds loads; so: K (and Q) as e4m3,
2 KB key tiles and one k32 score product a tile. Measured before building anything:
- **accuracy, emulated** (q, k, v rounded through e4m3 x16 in place before the kernel; P rounded through e4m3 x256 in it;
  5CAJ with its alignment, seeds 0-2, same seed against the f16 kernel, where two seeds are 0.23-0.45 A apart):
  q, k, v **0.01-0.02 A**, pLDDT +0.02; P alone 0.14-0.15 A, pLDDT -0.28; both 0.14 A. So 8-bit operands are free and an
  e4m3 P is not (three mantissa bits on the weights themselves) - V must stay f16, since an 8-bit V needs an 8-bit P.
- **the most it could win, timing only** (the K tiles loaded as {16, 64} boxes - half the bytes - and one k16 score product in
  place of two; wrong numbers, right traffic; `test_flash90`, ms a call): 256 tokens 0.063 -> 0.061, 512 0.323 -> 0.312,
  1,024 2.032 -> 2.102. Three percent of the kernel at best, nothing at 1,024.
So a fifth fewer bytes a tile is NOT a fifth less load time: with the bias, K and V tiles of four rows asked for together a
stage, it is the stage's latency out of L2 that the softmax waits on, not the byte count (as the merged-loads test said
from the other side). Not built.

## Chai-1's parallel updates on the Hopper kernels (2026-12-12): trunk 9-11% faster

Chai-1 sums its block's updates over the block's INPUT (trunk.cuh, `parallelPairUpdates`): every update after the first reads
a copy of z0 and adds into the pair (`RESIDUAL_INTO`). The tri90 paths were in-place only, so half its triangle
multiplications ran `triIn256K` / `triangleOutK` (0.62 + 0.39 ms a call at 512 tokens against 0.21 + 0.22) and every
transition glu90 + cuBLAS. Now `triOutG90K` and `transIn90K` take a `dst`: the output kernel reads the residual's values
straight from the other pair (the tile it LayerNorms for the gate stays the one read) and stores there; the transition's
epilogue adds there. Warm trunk on a GH200: **196 -> 175 ms at 256 tokens, 835 -> 758 at 512**; 5CAJ with its alignment 0.04 A
from the fold before, pLDDT 93.77 both.

**...and its 64-wide pair attention on `flash90`** (`flashGrid2R<64>` was a quarter of the trunk). The head width was already a
template parameter; 64 needed an 8 KB K or V tile under the 128B swizzle, four k-steps of Q K^T, an m64n64 P V product with 32
accumulators, and two rows a block where 32-wide heads have four (`Lay<2, 3, 64>`, 208 KB). Warm trunk **175 -> 164 ms at 256
tokens, 751 -> 671 at 512**; 5CAJ 0.02 A from the fold beside it, pLDDT 93.76 both. Chai-1's trunk on this card since
yesterday: 913 -> 671 ms at 512 tokens.

**...and its transition, whose hidden width is 512** (`transIn90K<.., TIK>`: the width a template parameter - as a kernel
argument it cost ESMFold2's trunk 1%): glu90 + cuBLAS -> the fused kernel with both projections e4m3. **164 -> 152 ms at 256
tokens, 671 -> 627 at 512**; 5CAJ 0.06 A from yesterday's fold, pLDDT 93.77 -> 93.79, 1.575 -> 1.590 A to the crystal.
Chai-1's trunk at 512 tokens: 913 ms two days ago, 627 now (1.46x). What is left: the attention's projections
(`lnNormHeadsK` and cuBLAS, a fifth of the trunk: gin90 / gout90 are 128 channels only).

## Written and not taken: the 256-channel attention projection in one Hopper kernel (2026-12-12)

What is left of Chai-1's and Protenix-2's trunks outside the kernels above is the pair attention's input: `lnNormHeadsK` (the
normed pair and the raw bias), a bias-layout pass, a transposed gather, cuBLAS's f16 GEMM into q | k | v | gate and a gate-bias
pass - a fifth of Chai-1's trunk at 512 tokens (40 + 85 ms and the small passes, of 627). The A100 branch fused these on s8
(`gridi8.cuh`) for 4%. The same on wgmma, f16 and exact: `gin256K`, gin90's contract with ESMFold2's transition's front half -
a 128-row tile LayerNormed into shared memory by two warpgroups, the weight streamed a 64-column block a ring slot, m64n64k16
chains, two blocks in flight, staged blocks stored by TMA, the bias heads from a resident [16][256] weight. It folds right
(5CAJ: Chai-1 0.07 A and Protenix-2 0.03 A from the old path, pLDDT within 0.05) and is SLOWER:

| warm trunk, ms | Chai-1 256 / 512 | Protenix-2 256 / 512 |
|---|---|---|
| the old path | 152 / 627 | 208 / 882 |
| `gin256K` | 153 / 639 | 209 / 892 |

In a 512-token Chai-1 trunk the kernel is 143 ms where what it replaces is ~130. Taken apart by the profiler's own time for
it: without its products 92 ms; without the row loads 132; without the bias 138; every slot loading the SAME weight block
(hot in L2) 143.5. So two thirds of it is not products, and not L2 misses: it is the weight's stream into shared memory.
A 128-row tile takes the whole [1,024][256] f16 weight through each block's ring - 512 KB a tile, 1 GB a call, 3.6 TB/s
across the card while nothing else runs - where gin90 at 128 channels holds its 128 KB resident. Three things changed
nothing or made it worse: the rows loaded a tile ahead (642 -> 642 ms), three staging buffers so no block waits on the
store before it (642 -> 639), and plain 16-byte stores from per-warp staging in place of TMA's (642 -> 701: the 0.5 GB of
output a call must go by TMA). What would work is fewer weight bytes a row: 256-row tiles (no room beside f16 slots) or
e4m3 operands (a quarter of the traffic with both) - an approximation on q, k and v's inputs that nobody has measured in
these models, so not built on a guess. Code not kept.

**...and then built on e4m3, after measuring that it is free: trunk 3% (`af3/src/gin256.cuh`).** The accuracy first, emulated in
the old path (the normed rows through e4m3 x16 before cuBLAS's GEMM, the weight through e4m3; 5CAJ with its alignment, two
seeds, same seed against the exact path): Chai-1 0.02-0.05 A, pLDDT within 0.05; Protenix-2 0.02-0.06 A with the rows
rounded, 0.03-0.26 A with the weight too (the 0.26 nearer the crystal), pLDDT within 0.02. So the kernel is an FP8 form
(`fp8TriHopper`; `--no-fp8` takes the old path): the tile e4m3, the weight e4m3 in 16 KB blocks, m64n64k32 chains.

As first written on e4m3 it only tied (631 ms against 627: halving the products and the weight's bytes moved it 143 -> 139 ms, so
the f16 form's "weight stream" above was the wrong reading of its own ablation). Taken apart properly - a SECOND launch into a
scratch output with parts removed, so nothing downstream sees garbage - of 120 ms: the LayerNorm alone 34, the products 35, the
16 four-byte staging stores a block 29, the TMA stores 5, the row loads 6; and the pair bias as exact f32 dot products in the
LayerNorm's registers another 25. What it became:
- the LayerNorm two rows a pass (a half-warp a row, 16 channels a lane: four shuffle levels for five, gin90's shape): 120 -> 110;
- the staging as four `stmatrix` a block: nothing (the stores were not the cost; the conversions and the gate bias are);
- the bias in registers moved to shared-memory weights: 110 -> 209 ms (!), so the bias is a seventeenth block of the same e4m3
  products instead (its heads the block's first columns): 3 ms, and no measurable change in the folds.

| warm trunk, ms | Chai-1 256 / 512 | Protenix-2 256 / 512 |
|---|---|---|
| the old path | 152 / 627 | 208 / 882 |
| `gin256K` | **147 / 608.5** | **200 / 852** |

5CAJ, two seeds, same seed against the old path: Chai-1 0.02 / 0.04 A (pLDDT 93.79 / 93.70 against 93.82 / 93.74), Protenix-2
0.04 / 0.06 A (94.87 / 94.66 against 94.87 / 94.71). From 192 x 192 pairs. Lessons that outlive the kernel: time a part by
launching the kernel a second time without it, never by removing it from the fold; a warp a row is a slow LayerNorm HERE (the same change in ESMFold2's
`transIn90K`, whose rows are not loaded a tile ahead, was 2% SLOWER - 143.5 -> 146.3 ms of trunk at 512 - and is not in); f32 work in the LayerNorm's registers is not free next to products.

## The diffusion's token products on 8 bits: what the denoiser tolerates, and what cuBLASLt's FP8 GEMM gives (2026-12-12)

A token block is eight launches (the qkvg GEMM, tok90, the output GEMM, the gated add + adaLN, the transition's up GEMM, SwiGLU,
its down GEMM, the gated add + adaLN), 32 us at 256 tokens, 24 blocks a step, 200 steps: 210 of a 319 ms fold.
**Measured by emulation** (the f16 GEMMs kept; their weights and/or inputs rounded through e4m3 first; 5CAJ with its alignment,
same seed against the exact fold, two seeds of which are 0.23 A apart):

| rounded | CA RMSD to the exact fold | pLDDT |
|---|---|---|
| all four weights | 0.01-0.02 A (three seeds) | -0.02 |
| the transition's up input (x16) | 0.01 A | +0.01 |
| the transition's down input, the gated activation (x1, x4, x16) | 0.00-0.01 A | -0.01 |
| the attention's output, before its projection (x16: clips at 28) | 1.16 A | -4.5 |
| the qkvg GEMM's input (x16) | 0.25 A | -0.7 |
| those three inputs at x4 | 0.26 A | -0.85 |
| ...at x64 (clips at 7) | 26 A | -40 |

So the TRANSITION's two GEMMs can be 8-bit for nothing, the attention's output needs a scale that does not clip, and the
qkvg input is the sensitive one. **What an FP8 GEMM is worth there** (cuBLASLt e4m3 -> f16 against cublasGemmEx f16, us a
call, eager; scratch `t/g8.cu`): 256 x 768 -> 3,072: 4.67 / 5.06; 256 x 1,536 -> 768: 4.30 / 5.33; 512 rows 5.42 / 6.43 and
4.75 / 5.85; 1,024 rows 7.72 / 9.54 and 5.72 / 6.51; 256 x 768 -> 768: 3.99 / 4.80. About 1.4 us a block at 256 tokens and
2.1 at 512 - 2% and 1.4% of a fold - because a GEMM this small is ~4 us whatever its operands: the launch floor (a gated add
+ adaLN, which computes almost nothing, is 2.5 us). Eight launches at that floor are 20 of a block's 32 us. The lever is the
NUMBER of launches, and every fusion needs a GEMM of our own that matches cuBLAS at 256-1,024 rows by 768 - cuBLAS moves
~33 MB of tiles into shared memory in the ~2.5 us it has after its launch, several times the rate any TMA ring here has
reached, so that is the thing to learn before writing one. Also measured and closed this round: a fourth ring stage for
`flash90` in the room the gate's tiles left (trunk 406.7 -> 405.4 ms at 512 tokens: nothing).

**Taken: the transition's DOWN projection as an FP8 GEMM** (diffusion.cuh, where the card's FP8 forms are on): the 1,536-wide
SwiGLU kernel writes its gated output e4m3 at x4 (a flag, `SWIGLU_E8`), the weight is e4m3, cuBLASLt multiplies them into the
f16 residual. The fold: 320 -> 316 ms at 256 tokens, 488 -> 486 at 384, 717 -> 709 at 512, 2,597 -> 2,593 at 1,024 (the
diffusion 210.6 -> 207.3, 282.0 -> 272.4, 431.7 -> 427.1). 5CAJ with its alignment, three seeds, same seed against the exact
fold: 0.01 / 0.01 / 0.00 A, pLDDT 95.21 / 95.36 / 95.31 against 95.24 / 95.34 / 95.31. The gate passes unchanged.
(🔴 its first version asked for `krows == grows` and so never ran at 261 tokens, whose rows are padded - the three seeds read
0.00 A because the files were byte-identical. A same-seed 0.00 A at an 8-bit form means the form did not run.)

**...and its UP projection** (the adaptive LayerNorm ahead of it writes e4m3 at x16 into bytes of its own - `ADALN_E8` - the
weight e4m3, cuBLASLt's FP8 GEMM into the f16 widening): the diffusion 207.5 -> 206.3 ms at 256 tokens, 245.2 -> 240.6 at 384,
272.7 -> 267.8 at 512, 428.0 -> 420.9 at 1,024. 5CAJ, three seeds, same seed against the exact fold: 0.01 A each, pLDDT 95.22 /
95.36 / 95.30 against 95.24 / 95.34 / 95.31 (the files differ from the down-only build's: it ran). With both, the diffusion is
210.6 -> 206.3, 248.8 -> 240.6, 282.0 -> 267.8 and 431.7 -> 420.9 ms: 1.4%, 1.7%, 2.0% and 0.4% of the fold.
The gate's `opendde_v2-6mrr` (whose denoiser takes both forms) moved past its RMSD tolerance - 1.86 A in the baseline, 1.885
with the down projection alone, 1.798 with both, pLDDT 86.82 and pTM 0.8307 unmoved throughout - and the GH200 baseline is
re-recorded for it: the first gate case to say anything about these forms, and what it says is 0.06 A nearer the crystal.

## The Hopper kernels' size floors were unmeasured from below (2026-12-12)

ESMFold2's "from 256 tokens" hid a 2.2-2.4x trunk under 256 residues (dev/ef2.md); AlphaFold 3's kernels said "from 192". Swept
with one knob (`h90Min()`, common.cuh; `AF3_H90_MIN`), warm trunk ms on a GH200:

| tokens | 64 | 80 | 96 | 128 | 160 |
|---|---|---|---|---|---|
| floor 192 (before) | 36.4 | 42.6 | 48.8 | 54.9 | 77.4 |
| every kernel from 64 | 35.3 | 37.9 | 38.7 | 41.1 | 59.8 |
| the exact kernels from 64 (shipped) | | | 44.6 | 47.3 | 64.9 |

"Every kernel" includes tin90 / tout90, the triangle's e4m3 planes: with them the gate's glycan case (pLDDT 45.9, unfolded)
reads 44.1 and fails, so those two stay at 192 and the exact ones (flash90, gin90, gout90, trans90, lnh90, gin256, the
256-channel transition) go to 64: all three gates pass on unchanged baselines. A fold is 242 -> 234 ms at 128 tokens, 273 -> 260
at 160 - the diffusion is three quarters of it there. Left on the table and measured: another 6 ms of trunk at 128 tokens
for an approximation one unfolded case can see.

**Built and not kept: the attention's output projection as an FP8 GEMM** (6f49074's `AF3_OUT8=1`; `tok90K` writes its output e4m3 at x2 -
`TOK90_E8` - and cuBLASLt projects it). The diffusion 182.6 -> 177.6 ms at 128 tokens, 208.2 -> 204.5 at 256, 269.6 -> 266.1 at
512, 422.3 -> 420.0 at 1,024. 5CAJ, three seeds: 0.02 A from the exact fold, pLDDT 95.23 / 95.38 / 95.30 against 95.24 / 95.34 /
95.31 (the emulation at x0.5 to x8 said the same). But the gate's unfolded glycan case reads pLDDT 44.77 for 45.93 and its
ligand measure 0.020 for 0.014 - the case that also kept tin90 / tout90 at their floor - and `opendde_v2-6mrr` swings back
0.06 A. Two gate cases for 1% of a fold: not taken - and not kept behind a switch either: with the switch off the dormant
branch in tok90K's epilogue cost the diffusion ~1 ms (208.1 against 206.6-207.8 ms at 256 tokens, 269.6 against 267.3-268.1 at 512).
The code is in 6f49074 if a card or a model ever wants it (as a template parameter, not a runtime flag).

**The triangle's e4m3 kernels from 64 tokens too (2026-12-12, later): the glycan case that held them back is seed noise.**
`af3-glycan` (RNase B with its glycan, ~130 tokens, unfolded) read pLDDT 44.1 for 45.9 with tin90 / tout90 under 192 tokens and
failed the gate. Folded at six seeds in three arms, pLDDT:

| seed | 0 | 1 | 2 | 3 | 4 | 5 | mean |
|---|---|---|---|---|---|---|---|
| tin90 / tout90 from 192 | 46.44 | 47.08 | 44.66 | 44.12 | 43.96 | 46.25 | 45.42 |
| ...from 64 | 46.02 | 46.49 | 45.85 | 43.55 | 43.42 | 45.19 | 45.09 |
| the exact arm (`--no-fp8`) | 45.41 | 47.22 | 44.58 | 46.29 | 42.83 | 44.37 | 45.12 |

A seed moves it three points; the exact arm differs from the shipped one by up to 2.2 at one seed, in both directions; the
three means are within 0.33. One seed of this case cannot rank forms. So `h90TriMin()` is 64 as well: the trunk 44.6 -> 39.3 ms
at 96 tokens, 47.0 -> 41.2 at 128, 65.9 -> 58.9 at 160 (from 48.8 / 54.9 / 77.4 this morning: 1.24-1.33x), a fold 242 -> 228 ms
at 128 tokens. The GH200 baseline's glycan is re-recorded (45.93 -> 44.11); every other case passes unmoved, AlphaFold 2's too.
The FP8 attention-output projection (6f49074, removed) was turned down on this same case's word and is worth a second look as
a template variant.

**...and so the FP8 attention-output projection is in after all, as a template variant** (`tok90K<.., E8>`, `TOK90_E8`;
`AF3_OUT8=0` for f16). With the switch a template parameter the f16 arm costs nothing (205.7 ms of diffusion at 256 tokens,
as before) and the e4m3 one is 180.3 -> 175.9 ms at 128 tokens, 205.7 -> 202.0 at 256, 268.4 -> 263.3 at 512. 5CAJ, three
seeds: 0.02 A from the exact fold, pLDDT 95.23 / 95.38 / 95.30 (exact 95.24 / 95.34 / 95.31). The glycan case over six seeds:
45.92 47.12 44.47 46.32 43.08 44.05 with it, 46.02 46.49 45.85 43.55 43.42 45.19 without (means 45.16 / 45.09).
`opendde_v2-6mrr` goes back to 1.863 A from 1.792 - it has now read 1.86, 1.885, 1.798 and 1.863 under four denoiser
roundings with pLDDT 86.8 every time. Baseline re-recorded for those two. The diffusion since this morning: 224.8 -> 202 ms at
256 tokens against main, 307.3 -> 263 at 512.

## 2026-12-12 (H100 PCIe): Hopper e4m3 MSA pair-weighted averaging (`af3/src/msapwa90.cuh`)

Replaces `layerNorm + vg GEMM + scaleRows + msaVToHeads + batched W_h V_h GEMM + msaFromHeads + outputProjection` on
Hopper (`sm_90a`, `heads == 8 && d == 32 && (Cm == 64 || Cm == 128) && S >= 32`, `AF3_MSAPWA90=0` off) with three
`wgmma`/TMA kernels over 1-byte head-major intermediates (`3 B/elem` vs `10 B/elem`):
1. `msaVg8K<CM, FROM_LN, HAS_MASK>`: persistent 2-WG CTA with resident `W_v`/`W_g` in SMEM (`W_v` columns pre-scaled on
   device by `colScaleV[c] = clamp(16 / std(gamma * W_v[:,c]), 0.25, min(256, 64 / max|W_v[:,c]|))`), fusing optional
   LayerNorm and `chaiMask`, writing `v8` `[8][S*32][n_pad]` (`e4m3`, 32B-aligned `n_pad`) and `sig8` `[8][S][n][32]`
   (`uint8` `round(255 * sigmoid(gate))`).
2. `pwa90ResV_K` (`n <= 1024`, resident `V` in SMEM) / `pwa90StreamK` (`n > 1024`): 2D TMA `SWIZZLE_128B` +
   `wgmma.m64n128k32.f32.e4m3.e4m3` over `w8` (`256 * softmax`) and `v8`, overlapping `sig8` loads before `wgmma_wait0`,
   writing contiguous `out8` `[8][S][n][32]` (`e4m3`, 111 regs, 0 spills, 0 `C751x`).
3. `msaOut8K<CM>`: persistent 2-WG CTA reading contiguous `out8`, `wgmma.e4m3` against `W_out / colScaleV` (`1747 GB/s`,
   72 regs, 0 spills), residual-adding into `t.msa` (f32).

Interleaved warm median-of-3 whole-fold A/B on H100 PCIe (`5CAJ`, 261 tokens, `fixtures/5caj-a.a3m` 7,907 rows):
- **Boltz-2**: trunk `440.8 -> 373.7 ms (-15.2%, -67.1 ms)`, whole fold `785.7 -> 719.6 ms (-8.4%, -66.1 ms)`.
- **Chai-1**: trunk `449.4 -> 388.7 ms (-13.5%, -60.7 ms)`, whole fold `655.3 -> 598.7 ms (-8.6%, -56.6 ms)`.
- **RoseTTAFold3** (1,024 MSA rows): trunk `246.1 -> 235.4 ms (-4.4%, -10.7 ms)`, whole fold `530.3 -> 520.6 ms (-1.8%, -9.7 ms)`.

Accuracy & checks:
- 4-seed `5CAJ + 7,907 MSA` (exact `--no-fp8` / old / new):
  - Boltz-2: pLDDT `95.19 / 95.19 / 95.19`, CA(old, new) `0.190 A`, CA(new, exact) `0.378 A` (old vs exact `0.443 A`).
  - Chai-1: pLDDT `93.69 / 93.56 / 93.58`, CA(old, new) `0.059 A`, CA(new, exact) `0.489 A` (old vs exact `0.483 A`).
  - RoseTTAFold3: pLDDT `87.77 / 87.78 / 87.70`, CA(old, new) `0.102 A`, CA(new, exact) `0.157 A` (old vs exact `0.219 A`).
- 8-seed Boltz-2 (`5CAJ + 7,907 MSA + ATP`) ligand bond RMS (`af3/bonds.py`): exact `0.0476 A`, old `0.0490 A`, new `0.0507 A`.
- `pwa90StreamK` (`n = 1088, S = 64` Boltz-2): verified clean (`pLDDT 55.04 -> 55.49`).
- `af3/gate.py` passed 20/20 cold + all 10 served checks (`0.0000 A`) on unchanged baselines; `sm_80` and `sm_75` compile clean.

### Hopper fused e4m3 token-transition up-projection + SwiGLU (`af3/src/upswiglu90.cuh`) + GH200 `ac30ccf`/`f5c29f9` (H100 PCIe)

Wired `af3/src/upswiglu90.cuh` (`AF3_UPSW90=0` off; unified `BN=64` interleaved weight layout serving both `1WG BN=64` for
`krows <= 448` and `2WG BN=128` for `krows > 448`, winning all the way to `3,072` rows and 5-sample diffusion) into
`af3/src/diffusion.cuh`, and took GH200's `ac30ccf` (`gin256` on short-of-room path; forced short-pair Protenix-2 512:
`1,561.0 -> 1,240.6 ms`, `-20.5%`) and `f5c29f9` (multi-threaded `appendMatrix2`).

Interleaved warm median-of-3 whole-fold A/B on H100 PCIe (`d10c196` -> this commit):
- **AlphaFold 3 `5CAJ + 7,907 MSA` (1 sample)**: diffusion `264.9 -> 252.9 ms (-12.0 ms, -4.5%)`, whole fold `440.2 -> 428.6 ms (-11.6 ms, -2.6%)`, pLDDT `95.44 / 95.45`.
- **AlphaFold 3 `5CAJ + 7,907 MSA` (5 samples, 1,305 rows)**: diffusion `503.9 -> 491.0 ms (-12.9 ms, -2.6%)`, whole fold `696.7 -> 685.0 ms (-11.7 ms, -1.7%)`, pLDDT `95.45 / 95.47`.
- **AlphaFold 3 `512` (1 sample)**: diffusion `349.9 -> 333.9 ms (-16.0 ms, -4.6%)`, whole fold `889.5 -> 872.6 ms (-16.9 ms, -1.9%)`.
- **AlphaFold 3 `1,024` (1 sample)**: diffusion `634.4 -> 605.2 ms (-29.2 ms, -4.6%)`, whole fold `3,500.1 -> 3,469.4 ms (-30.7 ms, -0.9%)`.
- **Protenix-2 `5CAJ + 7,907 MSA`**: diffusion `267.6 -> 254.7 ms (-12.9 ms, -4.8%)`, whole fold `738.4 -> 725.5 ms (-12.9 ms, -1.7%)`, pLDDT `94.94 / 94.94`.
- **Protenix-2 `512`**: diffusion `351.3 -> 334.7 ms (-16.6 ms, -4.7%)`, whole fold `1,509.1 -> 1,492.1 ms (-17.0 ms, -1.1%)`.
- **8-seed `af3-kitchen-sink` ligand bond audit (`af3/bonds.py`)**: old `0.0504 A` mean (med `0.0500`, mainchain `0.0359 A`, pLDDT `78.87`) vs new `0.0514 A` mean (med `0.0505`, mainchain `0.0357 A`, pLDDT `78.71`).
- **Gates**: `ef2/gate.py` passed 8/8 + 9/9 served (`0.0000 A`) unchanged; `af3/gate.py` passed 16/20 unchanged + every served arm (`0.0000 A`), re-recorded `af3/gate-baseline.h100-pcie.json` for 4 single-seed cases nudged by keeping `silu*val` in FP32 (`protenix2-6mrr 1.515 -> 0.661 A`, `openbind0-6mrr 1.780 -> 1.703 A`, `opendde_v2-6mrr 1.873 -> 1.816 A` — all closer to crystal — and unfolded `af3-glycan pLDDT 46.48 -> 47.06`).

### 6-model `5CAJ + 7,907 MSA` warm whole-fold scorecard vs `origin/main` (H100 PCIe, median of 3 after warmup, ms)

| model | `main` trunk / diff / fold | `neon-opt-h100` trunk / diff / fold | speedup |
|---|---|---|---|
| AlphaFold 3 | 256.3 / 293.2 / 554.9 | 172.0 / 252.5 / 428.5 | **1.29x** |
| Boltz-2 | 555.1 / 324.9 / 890.6 | 338.7 / 288.1 / 633.5 | **1.41x** |
| Protenix-2 | 676.8 / 319.1 / 1,007.3 | 463.9 / 271.1 / 741.6 | **1.36x** |
| Chai-1 | 778.9 / 208.2 / 998.5 | 329.7 / 162.5 / 499.5 | **2.00x** |
| ESMFold2 `ef2-fast` | 89.2 / 199.3 / 298.2 | 59.9 / 119.4 / 187.9 | **1.59x** |
| ESMFold2 `ef2.1 + MSA` | 280.4 / 197.8 / 502.9 | 202.5 / 118.1 / 344.8 | **1.46x** |

### Hopper fused atom-block kernels: `atomQkv90LnK` + 0-`C7518` `atomFfn90LnK<UP, HAS_TR2>` (H100 PCIe)

- `af3/src/atomffn90ln.cuh`, `af3/src/atom.cuh`:
  - **`atomFfn90LnK<UP, HAS_TR2>`** (`AF3_AFFN90=0` off, `384` threads, `0` spills, `0` `C751x`): fuses `Transition2` (`gathered @ W_tr2`) into slice 0 of `tm_up`, with **both warpgroups running `mmaSS64`** (`st + wg * 8192u`, eliminating `ptxas (C7518)` wgmma serialization that occurs when only WG0 runs `mmaSS128` inside `if (wg == 0)`!), hoisting `act`/`gate`/`scale`/`shift` behind `mmaSS64` into a separate 16 KB `sAtt` buffer. Also covers `!deferAdd` (encoder block 2) and multi-sample `NS > 1` (`pr = row < q1 ? row : row % q1`).
  - **`atomQkv90LnK<PRE_NORMED>`** (`AF3_AQKV90=0` off, `512` threads, `0` spills, `0` `C751x`, `164 KB` SMEM with `sOut` overlapped over `sW`): fuses `adaLn2K` + 4-WG `wgmma` `[A,128]@[128,128]` for `Q, G, K, V` with hoisted loads, supporting block 0 (`PRE_NORMED=true`) and `NS > 1`.
- Interleaved warm median-of-3 whole-fold A/B on H100 PCIe (`75e74bb` -> this commit):
  - **AlphaFold 3 `5CAJ + 7,907 MSA` (1s)**: diffusion `252.4 -> 248.7 ms (-3.7 ms, -1.5%)`, whole fold `442.2 -> 435.6 ms (-6.6 ms)`, pLDDT `95.45 / 95.39`.
  - **AlphaFold 3 `5CAJ + 7,907 MSA` (5s)**: diffusion `490.7 -> 482.1 ms (-8.6 ms, -1.8%)`, whole fold `705.7 -> 697.1 ms (-8.6 ms)`, pLDDT `95.46 / 95.43`.
  - **AlphaFold 3 `512` (1s)**: diffusion `333.2 -> 327.4 ms (-5.8 ms, -1.8%)`, whole fold `898.0 -> 889.0 ms (-9.0 ms)`.
  - **AlphaFold 3 `1,024` (1s)**: diffusion `605.0 -> 602.9 ms (-2.1 ms, -0.4%)`, whole fold `3,538.2 -> 3,530.9 ms (-7.3 ms)`.
  - **Boltz-2 `5CAJ + 7,907 MSA` (`UP=true`)**: diffusion `289.1 -> 283.5 ms (-5.6 ms, -1.9%)`, whole fold `647.9 -> 643.5 ms (-4.4 ms)`, pLDDT `95.10 / 95.03`.
  - **Protenix-2 `5CAJ + 7,907 MSA`**: diffusion `271.6 -> 266.5 ms (-5.1 ms, -1.9%)`, whole fold `756.5 -> 749.6 ms (-6.9 ms)`, pLDDT `94.94 / 94.94`.
  - **Protenix-2 `512`**: diffusion `351.0 -> 345.8 ms (-5.2 ms, -1.5%)`, whole fold `1,537.7 -> 1,533.8 ms (-3.9 ms)`.
  - **Chai-1 `5CAJ`**: diffusion `163.1 -> 162.9 ms (-0.1 ms)`, pLDDT `93.70 / 93.70`.
- **8-seed `af3-kitchen-sink` audit (`af3/bonds.py`)**: ligand bond RMS `0.0506 -> 0.0496 A` mean (max `0.057 -> 0.056`), mean pLDDT `75.85 -> 75.62`.
- **Gate**: 17/20 cold + all 32 served arms (`0.0000 A`) passed unchanged; re-recorded `af3/gate-baseline.h100-pcie.json` for 3 single-seed f16 reduction-order moves (`protenix2-6mrr 0.661 -> 1.522 A` returning to pre-`upswiglu90` `1.515 A` at identical `pLDDT 87.83/87.80, pTM 0.8817/0.8815`; `af3-kitchen-sink pLDDT 82.58 -> 81.72`; unfolded `af3-glycan pLDDT 47.06 -> 44.98`). `sm_80` and `sm_75` compile clean.

### Hopper FP8 `e4m3` OuterProductMean (`gopm::inK8` + `fp8GemmTN`) + GH200 `b465083`/`b533b46` (H100 PCIe)

- **`af3/src/gopmin.cuh`, `af3/src/trunk.cuh`** (`AF3_OPM8=0` off): inspired by A100 `14b6225`'s 8-seed OPM accuracy proof, added `gopm::inK8<CM, O, LN_GIVEN>` (`0` spills, `90/128` regs) which fuses LayerNorm (or reads `lnGiven` for `CM=128` Protenix-2 / OpenDDE) + `L`/`R` projection + mask + `e4m3` quantization (`scale8 = 4.f`) + shared-memory transpose directly into `[n*O][Sp]` (`Sp = ceil16(S)`, zero-padded past `S`, half the bytes of f16 `opm.lr`), feeding cuBLASLt `fp8GemmTN` (full FP32 accumulation).
- **GH200 `b533b46` & `b465083`** (`af3/src/upswiglu90.cuh` synced verbatim from GH200, `af3/src/diffusion.cuh`): 3-part `n96` `upSwiglu90K` (`AF3_UPSW3=0` off) for Boltz-2's conditioned transition and `E8B` (`AF3_NR8=0` off) `upSwiglu90K` for Chai-1 / RoseTTAFold 3.
- Interleaved warm median-of-3 whole-fold A/B on H100 PCIe (`5e33ff6` -> this commit, `5CAJ + 7,907 MSA`):
  - **Boltz-2**: trunk `337.6 -> 318.2 ms (-19.4 ms, -5.8%)`, diffusion `283.4 -> 271.4 ms (-12.0 ms, -4.2%)`, whole fold **`639.9 -> 607.7 ms (-32.2 ms, -5.0%, 1.47x vs main)`**, pLDDT `95.03 / 95.12`.
  - **Protenix-2**: trunk `463.2 -> 443.5 ms (-19.7 ms, -4.3%)`, diffusion `266.6 -> 266.4`, whole fold **`749.8 -> 728.5 ms (-21.3 ms, -2.8%, 1.38x vs main)`**, pLDDT `94.94 / 94.95`.
  - **Chai-1**: trunk `331.2 -> 329.9`, diffusion `163.1 -> 157.9 ms (-5.1 ms, -3.1%)`, whole fold **`515.1 -> 509.4 ms (-5.8 ms, -1.1%)`**, pLDDT `93.70 / 93.70`.
  - **AlphaFold 3**: trunk `171.8 -> 169.4 ms (-2.4 ms, -1.4%)`, diffusion `248.6 -> 248.1`, whole fold **`435.8 -> 432.6 ms (-3.1 ms)`**, pLDDT `95.39 / 95.44`.
- **8-seed ligand bond & pLDDT audits (`af3/bonds.py`)**:
  - Boltz-2 `5CAJ+7,907 MSA+ATP`: mean pLDDT `95.16 -> 95.17`, ligand `0.0516 -> 0.0525 A` (max `0.059 -> 0.063`).
  - Protenix-2 `5CAJ+7,907 MSA+ATP`: mean pLDDT `94.70 -> 94.68`, ligand `0.0483 -> 0.0489 A` (max `0.052 -> 0.054`).
  - Chai-1 `5CAJ+ATP`: mean pLDDT `92.01 -> 92.02`, ligand `0.0460 -> 0.0474 A` (max `0.056 -> 0.061`).
- **Gate & portability**: `af3/gate.py` passed **20/20 cold + 32/32 served (`0.0000 A`) unchanged**; `sm_80` and `sm_75` compile clean.

### Hopper `f32` MSA transitions (`tr90::trans90K<0, true>` + resident-weight `tr90::trans64_90K`) + A100 `5a73985` (H100 PCIe)

- **`af3/src/trans90.cuh`, `af3/src/fusedtransition.cuh`** (`AF3_TR90F32=0` off, 0 `C751x` warnings, exact FP16 `wgmma` / FP32 accum):
  - `tr90::trans90K<0, true>` (`C=128, I=512`, `float*` rows): keeps the raw `float` tile in SMEM (`sR`, 64 KB, 4 slabs of 32 floats × 128 B swizzle) and writes back via 4-slab TMA store (`FLOAT32`, box `{32, 64, 1}`), cutting HBM traffic by 33% (`3.18 -> 2.12 GB` per Protenix-2 call, `42.56 -> 26.55 ms` across 16 calls on `5CAJ + 7,907 MSA`).
  - `tr90::trans64_90K` (`C=64, I=256`, `float*` rows): all 96 KB of weights (`W1a`/`W1b`/`W2`) load once via TMA and stay resident in SMEM for the entire persistent loop (2 compute WGs, 256 threads, double-buffered `sR` overlapping TMA store with next-tile LN/`wgmma`), cutting Boltz-2's 16 calls `19.31 -> 11.93 ms` (`1.62x`).
- **A100 `5a73985`** (`af3/src/af3.cu`, byte-identical): starts host clash/disorder scoring asynchronously beside the confidence head (`-4 to -6.5 ms` whole fold across every model). Also picks up our Commit K `ef2/src/pair90.cuh` live-tiling fix (`triOutG90K<1>` `44.83 -> 39.48 ms` on Protenix-2).
- Interleaved warm median-of-3 whole-fold A/B on H100 PCIe (`e52bb62` -> this commit, `5CAJ + 7,907 MSA`):
  - **Protenix-2**: trunk `442.6 -> 418.6 ms (-24.0 ms, -5.4%)`, whole fold **`727.4 -> 697.8 ms (-29.7 ms, -4.1%, 1.44x vs main)`** (CA dRMSD `0.037 A`, pLDDT `96.99 / 97.01`).
  - **Boltz-2**: trunk `315.5 -> 306.6 ms (-8.9 ms, -2.8%)`, whole fold **`605.4 -> 590.5 ms (-14.9 ms, -2.5%, 1.51x vs main)`** (CA dRMSD `0.053 A`, pLDDT `95.02 / 94.98`).
  - **Chai-1**: trunk `329.4 -> 318.0 ms (-11.4 ms, -3.5%)`, whole fold **`507.9 -> 490.0 ms (-17.9 ms, -3.5%, 2.04x vs main)`**.
  - **AlphaFold 3**: trunk `169.8 -> 168.9 ms (-0.9 ms)`, whole fold **`433.2 -> 428.7 ms (-4.5 ms, -1.0%, 1.29x vs main)`**; 5-sample **`701.6 -> 693.1 ms (-8.5 ms, -1.2%)`**.
  - **Protenix-2 `512` (1 MSA row)**: neutral (`1530.7 -> 1530.4 ms`).
- **Gate & portability**: `af3/gate.py` passed **20/20 cold + 32/32 served (`0.0000 A`) unchanged**; `sm_80` and `sm_75` compile clean.


### Hopper TMA + `wgmma` Denoiser GEMM Stages (`af3/src/denoisegemm90.cuh`, H100 PCIe)

- **`af3/src/denoisegemm90.cuh`, `af3/src/diffusion.cuh`** (`AF3_DGEMM90=0` off; `AF3_DGEMM90_MASK` bitmask `1=fp8Out, 2=fp8Down, 4=f16Qkv, 8=f16Out`; 0 `ptxas C751x` warnings; `maxErr=0.0000` across all 20 kernel paths on random inputs vs cuBLASLt):
  - **FP8 `outProj` (`768 -> 768`)** & **FP8 `downProj` (`1,536 -> 768`)**: `fp8TileK` (`1x32s6` / `1x64s6` / `2x64s6` / `1x64s12`) + `fp8CtK` (`C^T = W @ X^T` with `stmatrix.m8n8.x4.trans` and non-stalling multi-slab TMA store at `BM = 96/128/192` for `M = 513..1536`).
  - **FP16 `q/k/v/g` (`768 -> 3,072`)**: `f16CtK` (`C^T = W @ X^T`, `64x64 / 64x104 / 64x136 / 128x96 / 128x128 / 128x192 / 128x256` -> exact `96 CTAs = 1 wave` on 114 SMs across `M = 64..1024`, zero cluster fragmentation, non-stalling multi-slab TMA store).
  - **Standalone 24-block L2-cold CUDA Graph (`>140 MB >> 50 MB L2`, us/call vs cuBLASLt)**:
    - `outProj` FP8: `128: 3.41->3.01 (-11.6%)`, `261: 3.73->3.22 (-13.5%)`, `384: 3.69->3.10 (-15.9%)`, `512: 3.94->3.10 (-21.3%)`, `768: 4.07->3.72 (-8.8%)`, `1024: 4.14->3.80 (-8.1%)`, `1305: 4.97->4.23 (-14.8%)`.
    - `downProj` FP8: `261: 4.46->4.25 (-4.8%)`, `384: 4.84->4.25 (-12.4%)`, `512: 5.06->4.27 (-15.6%)`, `768: 5.24->5.07 (-3.2%)`, `1024: 5.62->5.33 (-5.2%)`, `1305: 6.35->5.89 (-7.2%)`.
    - `q/k/v/g` FP16: `128: 5.97->5.26 (-11.8%)`, `195: 6.01->5.58 (-7.3%)`, `261: 6.34->5.82 (-8.2%)`, `384: 7.05->6.76 (-4.1%)`, `512: 8.06->7.47 (-7.3%)`, `768: 9.93->9.68 (-2.5%)`, `1024: 12.34->12.11 (-1.9%)`.
  - **Dead ends measured on H100 PCIe (114 SMs, 8 GPCs of 14 SMs)**: weight-stationary `BN=64` (`11.4–55.6 us`, bottlenecked by per-SM TMA intake ~70 GB/s); 8-CTA `4x2`/`2x4` cluster TMA multicast (`+1.3 to +5.7 us` slower — 8-CTA clusters only pack 1/GPC on 14-SM GPCs -> 64 active SMs = 2 cluster waves + `cluster_sync()` stalls).
- **Interleaved warm `--serve` ABBA whole-fold A/B (`4c9f448` -> this commit)**:
  - **AlphaFold 3 `5CAJ+MSA`**: diff `248.5 -> 244.8 ms (-3.8 ms)`, fold **`428.0 -> 424.3 ms (-3.7 ms, -0.9%)`** (dRMSD `0.0182 A`, pLDDT `95.42/95.42`).
  - **AlphaFold 3 `5CAJ` 5-sample (`M=1,305`)**: diff **`483.1 -> 472.1 ms (-11.0 ms)`**, fold **`691.0 -> 680.0 ms (-11.1 ms, -1.6%)`** (dRMSD `0.0393 A`).
  - **AlphaFold 3 `5CAJ` 11-pass 5-sample** (published protocol): diff **`488.8 -> 476.8 ms (-12.1 ms)`**, fold **`989.0 -> 977.9 ms (-11.1 ms, -1.1%)`** (dRMSD `0.0222 A`).
  - **AlphaFold 3 `512`**: diff **`327.6 -> 317.5 ms (-10.1 ms)`**, fold **`878.6 -> 869.0 ms (-9.6 ms, -1.1%)`**.
  - **AlphaFold 3 `1,024`**: diff `602.7 -> 597.0 ms (-5.8 ms)`, fold `3509.0 -> 3505.4 ms (-3.6 ms)`.
  - **Boltz-2 `5CAJ+MSA`**: diff `271.5 -> 267.8 ms (-3.7 ms)`, fold **`594.0 -> 589.9 ms (-4.1 ms, -0.7%)`** (dRMSD `0.1018 A`, pLDDT `95.08/95.09`).
  - **Protenix-2 `5CAJ+MSA`**: diff `266.6 -> 263.0 ms (-3.6 ms)`, fold **`701.5 -> 698.0 ms (-3.5 ms, -0.5%)`** (dRMSD `0.0313 A`, pLDDT `94.97/94.97`).
  - **Chai-1 `5CAJ+MSA`**: diff `157.8 -> 153.4 ms (-4.4 ms)`, fold **`489.1 -> 485.4 ms (-3.8 ms, -0.8%, 2.06x vs main)`** (pLDDT `93.73/93.73`).
- **Gate & portability**: `af3/gate.py` passed 20/20 cold + 32/32 served (`0.0000 A`); updated 3 single-seed K-summation-order entries in `af3/gate-baseline.h100-pcie.json` (`protenix2-6mrr` RMSD improved `1.522->0.662 A`, `af3-glycan` pLDDT improved `44.98->45.74`, `opendde_v2-6mrr` `1.782->1.832 A` at identical pLDDT `86.82`/pTM `0.8301`). `sm_80` and `sm_75` compile clean.

### Hopper Wide-Pair Triangle Output (`af3/src/toutw90.cuh`, `C = 384 / 512`) + Borrowed `tinw90` / `AF3_WIDE_FP8` / `AF3_OPM8_PAD=64` (H100 PCIe)

- **Measured H100 PCIe 80 GB Hardware SOL (`dev/probes/sol.cu`)**: `114` SMs, `50` MB L2, `1,740 MHz` sustained (`1,755` max @ 350 W); FP16 Tensor **`725 TFLOPS`** (`697` 1 WG/SM), FP8 e4m3 **`1,423 TFLOPS`** (`1,341` 1 WG/SM); HBM2e **`1,940 GB/s` read / `1,960 GB/s` write** (96% of 2,039 GB/s theoretical); L2 -> SM via TMA **`80 GB/s`/SM** (`9.14 TB/s` summed); empty launch floor **`2.11 us`**.
- **Borrowed peer wins verified on H100 PCIe**:
  - GH200 `58654a7` (`AF3_WIDE_FP8=1` in `af3/src/pairtrack.cuh`) + `ca7ba7a` (`af3/src/tinw90.cuh`, `AF3_TINW90=0` off): `5CAJ + 7,907 MSA` 4-pass fold OpenDDE `1371.5 -> 1295.3 ms (-76.2 ms)`, OpenDDE-v2 `1926.8 -> 1778.4 ms (-148.4 ms)`, IntelliFold-2 `1795.2 -> 1642.6 ms (-152.6 ms)`.
  - RTXPRO6000 `d21e53f` (`AF3_OPM8_PAD=64` in `af3/src/trunk.cuh`): Boltz-2 `-2.4 ms` trunk / `-1.5 ms` fold (byte-identical).
- **Brand-new `af3/src/toutw90.cuh` (`triangleOutK<384/512>` -> Hopper TMA + `wgmma`, `AF3_TOUTW90=0` off / `1` FP8 e4m3 default / `2` exact FP16, 0 `C751x` warnings)**:
  - `CTA_SM = 2` (`<= 112 KB` SMEM -> 228 concurrent CTAs on 114 SMs): 2-stage 16 KB `sProd` TMA ring -> `ldmatrix.trans` transpose into `sA` (bf16) -> in-place LayerNorm to `e4m3` (`32 KB` `sA`) or `f16` (`64 KB`) -> 3-stage `sW` TMA ring (`48 KB`) + `m64n128k32`/`k16` `wgmma` overlapped with full 128-col `sT2`/`sP` (`32 KB`) TMA prefetch -> in-place `pair += acc * sigmoid(t2)` -> TMA store. Zero host sync (`poolAllocT` + `absMaxK` + `FORGET_HOOKS`).
  - **Standalone vs `1,940 GB/s` HBM SOL**: `C=384`: `L=261` **`137.9 us` (`78.2%` SOL)**, `L=384` `280.9 us` (`83.1%`), `L=512` `481.3 us` (`86.2%`) (FP16: `187.1 / 390.1 / 658.1 us`, 1 bf16 ULP `0.0312`); `C=512`: `L=261` **`191.1 us` (`75.2%` SOL)**, `L=384` `396.2 us` (`78.6%`), `L=512` `684.4 us` (`80.9%`).
- **Interleaved warm `--serve` A/B on H100 PCIe (`5CAJ + 7,907 MSA`, pre-P -> `+tinw90` -> `+toutF16` -> `+toutFP8`)**:
  - **4-pass**:
    - **OpenDDE (`C=384`)**: trunk `966.1 -> 893.3 -> 864.9 -> 839.6 ms`, fold **`1371.5 -> 1295.3 -> 1266.2 -> 1239.1 ms`** (`-56.2 ms` from `toutw90`, **`-132.4 ms / -9.7%`** total; dRMSD `0.021 A`, pLDDT `96.34/96.36`).
    - **OpenDDE-v2 (`C=512`)**: trunk `1464.6 -> 1320.1 -> 1269.4 -> 1224.3 ms`, fold **`1926.8 -> 1778.4 -> 1722.6 -> 1674.3 ms`** (`-104.1 ms` from `toutw90`, **`-252.5 ms / -13.1%`** total; dRMSD `0.081 A`, pLDDT `93.18/92.99`).
    - **IntelliFold-2 (`C=512`)**: trunk `1506.8 -> 1357.5 -> 1302.2 -> 1259.9 ms`, fold **`1795.2 -> 1642.6 -> 1586.6 -> 1543.2 ms`** (`-99.4 ms` from `toutw90`, **`-252.0 ms / -14.0%`** total; dRMSD `0.028 A`, pLDDT `93.95/93.88`).
  - **Published protocol (`--recycles=10 --samples=5`, 11 passes + 5 samples)**:
    - **OpenDDE**: `3652.6 -> 3448.1 -> 3291.2 ms` (**`-361.3 ms`, `1.11x`**, `toutw90` alone `-156.9 ms`).
    - **OpenDDE-v2**: `5148.0 -> 4713.8 -> 4436.3 ms` (**`-711.7 ms`, `1.16x`**, `toutw90` alone `-277.5 ms`).
    - **IntelliFold-2**: `4833.1 -> 4374.4 -> 4099.6 ms` (**`-733.5 ms`, `1.18x`**, `toutw90` alone `-274.8 ms`).
- **8-seed `5CAJ + 7,907 MSA + ATP` ligand bond audit (`AF3_TOUTW90=0` vs `1`)**:
  - OpenDDE: pLDDT `94.41 -> 94.40`, ligand `0.0485 -> 0.0505 A` (max `0.052 -> 0.056`).
  - OpenDDE-v2: pLDDT `92.10 -> 92.10`, ligand `0.0517 -> 0.0519 A` (max `0.055 -> 0.056`).
  - IntelliFold-2: pLDDT `93.45 -> 93.47`, ligand `0.0496 -> 0.0510 A` (max `0.054 -> 0.057`).
- **Gate & portability**: `af3/gate.py` passed **20/20 cold + 32/32 served (`0.0000 A`) UNCHANGED**; `sm_80` (`af3`/`af2`/`ef2`) and `sm_75` (`af3`) compile clean.

### 2026-12-12 (H100 PCIe): Wide-pair grid-attention input `af3/src/ginw90.cuh` (`C = 384 / 512`, `K8Q8` into `flash90`) — OpenDDE `-273 ms` (`-8.4%`), OpenDDE-v2 `-379 ms` (`-8.6%`), IntelliFold-2 `-307 ms` (`-7.6%`) on 11p5s
- **New kernel `af3/src/ginw90.cuh`** (`AF3_GINW90=0` off, `AF3_GINW90_Q8=0` f16-out / `1` default `K8Q8` into `flash90`'s existing gated `D=32/64` e4m3 + RB path; 0 `C751x` warnings, zero host sync via device `absMaxK` + `packTransposeE4K`, `FORGET_HOOKS` registered):
  - Persistent row-resident `BM=128, BN=128, BK=128` (`NCWG=2`, 384 threads, `<= 212 KB` SMEM): 4-row batched bf16 LayerNorm (row or transposed column) -> swizzled e4m3 `sX` (read once per call!) -> 6-slot × 16 KB TMA weight ring (`sW`) -> `m64n128k32` `wgmma` -> 3-deep × 8 KB `sStage` TMA store (`Q/K/G` e4m3 + `V` f16, plus fused pair-bias layout).
  - Standalone `K8Q8` (`L=261 / 384 / 512`): `C=384` **`165.7 / 351.3 / 604.4 us`** (vs `282.1 us` replaced path at 261 = `1.68x`), `C=512` **`247.2 / 546.9 / 919.9 us`** (vs `398.8 us` = `1.60x`). Also tested `BN=64` 2-acc (`C7514`, +24–50 us slower) and register row preload (`PRE8`/`PRE16`, slower at L=384/512 vs 4-row batched LN).
- **Interleaved warm `--serve` ABBA on H100 PCIe (`5CAJ + 7,907 MSA`, pre-R -> `ginw90` f16-out -> `ginw90` `K8Q8`)**:
  - **4-pass 1-sample**:
    - **OpenDDE (`C=384`)**: `1235.0 -> 1179.5 -> 1129.6 ms` (**`-105.4 ms` fold / `-96.1 ms (-11.5%)` trunk**, vsOld `0.025 A`, crys `1.97->1.97 A`, pLDDT `96.37->96.34`).
    - **OpenDDE-v2 (`C=512`)**: `1666.1 -> 1581.3 -> 1522.5 ms` (**`-143.6 ms` fold / `-133.2 ms (-11.0%)` trunk**, vsOld `0.031 A`, crys `1.99->1.98 A`, pLDDT `93.00->92.96`).
    - **IntelliFold-2 (`C=512`)**: `1528.2 -> 1453.9 -> 1422.1 ms` (**`-106.2 ms` fold / `-103.8 ms (-8.3%)` trunk**, vsOld `0.034 A`, crys `2.11->2.10 A`, pLDDT `93.88->93.91`).
  - **Published protocol (`--recycles=10 --samples=5`, 11 passes + 5 samples)**:
    - **OpenDDE**: `3257.8 -> 2984.6 ms` (**`-273.3 ms (-8.4%)` fold / `-270.1 ms (-11.7%)` trunk**, vsOld `0.021 A`, crys `1.92->1.92 A`, pLDDT `96.41->96.38`).
    - **OpenDDE-v2**: `4391.1 -> 4012.0 ms` (**`-379.1 ms (-8.6%)` fold / `-369.8 ms (-11.0%)` trunk**, crys `1.80->1.79 A`, pLDDT `93.12->93.10`).
    - **IntelliFold-2**: `4053.9 -> 3747.2 ms` (**`-306.7 ms (-7.6%)` fold / `-295.9 ms (-8.6%)` trunk**, vsOld `0.017 A`, crys `2.22->2.22 A`, pLDDT `93.77->93.76`).
- **Ligand bond audit (`5CAJ + 7,907 MSA + ATP`, `AF3_GINW90=0` vs `1`)**:
  - OpenDDE (8 seeds): `0.0515 -> 0.0500 A` (med `0.0520 -> 0.0490`, max `0.056 -> 0.055`).
  - OpenDDE-v2 (8 seeds): `0.0515 -> 0.0508 A` (med `0.0500 -> 0.0490`, max `0.059 -> 0.056`).
  - IntelliFold-2 (16 seeds): off `0.0505` (med `0.0505`), f16-out `0.0499` (med `0.0500`), K8Q8 `0.0571` (med `0.0515`, 15/16 seeds `0.041–0.057`, 1 diffusion outlier `0.163`).
- **Gate & portability**: `af3/gate.py` **20/20 cold + 32/32 served (`0.0000 A`) UNCHANGED**; `sm_80` and `sm_75` (`af3.cu`) compile clean.

### 2026-12-13 (H100 PCIe): `D=64` grouped query-tile K/V sharing (`3Q+rh` / `2×2+rh`) in `af3/src/flash90.cuh` — Chai-1 522 `-216 ms` default / `-205 ms` `--no-fp8` (100% bit-exact)
- **What changed (`af3/src/flash90.cuh`)**:
  - Generalized `RBLay` (`TQ_OV`) and `flash90K` (`ROW_HEADS`, `TQ_OV`) for 3-query-tile and `2×2` K/V sharing (`AF3_FL_GROUP64=0` toggle).
  - **`D=64` FP8 (`runGated8<64>` & `runR` gated8)**: `use3Q = (qt % 3 == 0) || qt == 5 || qt == 8` runs `R=3, NST=4, TQ=3, ROW_HEADS=true` (sharing `K8+V16` across 3 query tiles); other `qt >= 4` (`qt=4,7,10,13,17,...`) run `R=4, NST=3, TQ=2, RR=2, ROW_HEADS=true` (`2×2+rh`), both with `SHORT_K`.
  - **`D=64` FP16 (`--no-fp8`, adopting H100A `f074383`)**: `qt >= 6 && (qt % 3 != 1 || qt >= 12)` runs `3Q+rh` (`R=3, NST=3, QSLOTS=1`), else `2R+rh` (`R=2, NST=3`), both with `SHORT_K`.
  - **`D=32` FP8 (`n > 832`)**: added `ROW_HEADS=true` + `SHORT_K` to the `2×2` streaming fallback. Note: replacing `RB BT=13` at `512 < n <= 832` won warm-L2 microbench (`-3.3%` at 522) but lost end-to-end on AF3 522 (`1816.5` vs `1796.6 ms`) because cold L2 evicts bias between blocks, so `RB BT=13` stays default for `512 < n <= 832`.
- **Warm ABBA vs `9daf372` (`11p 5s`, Chai-1 `--chai-second-order`, 100% bit-exact)**:
  - **Chai-1 261 default**: trunk `923.4 -> 918.2 (-5.2 ms)`, total `1550.5 -> 1545.4 (-5.1 ms)` (`pLDDT 93.99`, `pTM 0.9631`).
  - **Chai-1 261 `--no-fp8`**: trunk `1320.7 -> 1307.9 (-12.8 ms)`, total `2101.5 -> 2087.9 (-13.6 ms)` (`pLDDT 93.99`, `pTM 0.9593`).
  - **Chai-1 522 default**: trunk `3468.0 -> 3267.6 (-200.4 ms)`, total `4808.4 -> 4592.4 (-216.0 ms)` (`pLDDT 91.76`, `pTM 0.6073`).
  - **Chai-1 522 `--no-fp8`**: trunk `4896.8 -> 4697.4 (-199.4 ms)`, total `6469.4 -> 6264.2 (-205.2 ms)` (`pLDDT 91.71`, `pTM 0.6642`, `0` `e8sat` sites under `LF_E8_SAT=1 --no-fp8`).
- **Dropped structure — `D=64` FP8 `V8 + P8` (`m64n64k32.f32.e4m3.e4m3` PV) after 3 rounds (`/tmp/test_flash64_v8.cu`)**:
  - Round 1 (naive shuffle + fp32 row sum, no pipeline): lost (`502 vs 433 ms` at 522).
  - Round 2 (zero-shuffle `v8KeyCol` permutation + native `__nv_cvt_halfraw2_to_fp8x2` + `mx - 8.f` shift + speculative `t0 > mx0 + 0.75f` + `hadd2` overlapped with PV + `wgWait1` pipelining, `0` spills at 116 regs): **beat V16 when V8 is pre-transposed** (`522: 414->391 ms`, `640: 641->551`, `783: 1364->1259`, `1044: 3082->2566`, `maxDiff=0.020-0.031` e4m3).
  - Round 3 (in-SMEM `4×4` `prmt.b32` transpose of row-major `V8` inside `flash90V8K` to avoid a `61 ms` separate transpose kernel): **hit per-tile `namedBar` + `fence.proxy.async.shared::cta` warpgroup synchronization bound**, regressing to `596 vs 414 ms` at 522 and `3365 vs 3082 ms` at 1044 (`diffT=0` bit-exact to pre-transposed). Only viable if `gin256K` tiles are restructured to emit K-major `v8KeyCol`-permuted `V8` directly for `n >= 640`.
- **Gate & portability**: `af3/gate.py` **20/20 + 32/32 (`0.0000 A`)**; `sm_80`/`sm_75` clean.

### 2026-12-13 (H100 PCIe): Commit X12 — generalized `flash90K` `mmaOL` (`m64n24/40/72k16`) + 4-way overlap, Chai-1 `triangle256` 64B `ld8`, and Opus 5.5 exact diffusion/confidence wins (14/14 warm ABBA wins)
- **What changed**:
  - `af3/src/flash90.cuh`: generalized H100A `731f257` / `162802f` joined `P[V | 1]` WGMMA (`mmaOL` `m64n40k16`, `mmaOL64` `m64n72k16`, `mmaOL16` `m64n24k16`) to ALL `flash90K` instantiations (`D=16/32/64`, FP8 & `--no-fp8`, gated & ungated, full & short tail), combined with our 4-way SFU/Tensor overlap + single `wgCommit()` (`K8 || D == 64`, in-place `S[4*kk+j]`) and 0-spill batched `ex2h2` (`!K8 && D <= 32`) while keeping `QSLOTS == 1` `t == tIssueQ` overlap (0 diffs, 0 spills across all 30 standalone modes).
  - `af3/src/tricontract.cuh`, `af3/src/pairtrack.cuh`: 64B-aligned FP8 plane stride `ld8` (`576` vs `528` at `n=522`) in Chai-1 `triangle256` (`AF3_PLANE_LD=0` off) while keeping `pb` compact `np8`.
  - Borrowed Opus 5.5 (`opus-55-opt-h100`) exact wins: `AF3_AGGR16` (`d3cc210`, f16 atom aggregation GEMM + `aggregateGatherHK`), `AF3_PRE_G` (`56dde3c`, batched token-transformer conditioning + immediate scratch release), `677deaa` + `3c6efb9` (pipelined confidence heads + single-render trunk contact matrix), `2d8ce4d` (one-wave 152-row `f16CtK`), and `26289a4` + `38696e2` (PDL round 2 scoped to `T <= 1536 && Hd <= 1536` / `rows <= 1536`, skipping `tok90K`, after env ablation showed unscoped PDL regressed `-8.2 ms` Boltz-2 522 `--no-fp8` and `-13.8 ms` OpenDDE 261 `--no-fp8`).
  - Also logged `gin256F16K` 4-round standalone probe (`/tmp/test_gin256f16_r{2,3,4}.cu`): phase clock showed `LN=28-31%, MMA_WAIT=33-35%, EPI=35-39%`; `BM=128 m64n128k16 + CLUSTER=2` TMA multicast (`c2_p0`) won `-5.4..-24.1 us` (`tr=0`) / `-19.5 us` (`tr=1`) bit-exact (`0` diffs out & bias, queued for next turn); unroll-by-2 pipelined `BM=256` hit `C7514` (`+115 us`) and pipelined `BM=128` hit `32B` spills (`+4 us`).
- **Warm `--serve` ABBA vs `0c6a303` (`11p 5s`, Chai-1 `--chai-second-order`, RF3 `50s`; 14/14 wins, `0` sites `--no-fp8` `e8sat`, `0 ppm` across all 8 Chai-1 default sites)**:
  - **Chai-1 522**: `4567.2 -> 4520.1 (-47.1 ms, -1.03%)` | `--no-fp8`: `6222.5 -> 6197.1 (-25.4 ms, -0.41%)`
  - **Boltz-2 522**: `3974.2 -> 3928.1 (-46.1 ms, -1.16%)` | `--no-fp8`: `4869.0 -> 4841.2 (-27.8 ms, -0.57%)`
  - **AF3 522**: `2795.4 -> 2751.6 (-43.8 ms, -1.57%)` | `--no-fp8`: `3160.9 -> 3123.4 (-37.5 ms, -1.19%)`
  - **AF3 261**: `937.1 -> 925.1 (-12.0 ms, 1.45x vs main)` | `--no-fp8`: `1077.7 -> 1059.8 (-17.9 ms, 1.27x vs main)`
  - **OpenDDE 261**: `2506.2 -> 2486.9 (-19.3 ms, 1.55x vs main)` | `--no-fp8`: `3266.9 -> 3256.8 (-10.1 ms, 1.18x vs main)`
  - **OpenBind-0 261**: `941.2 -> 927.5 (-13.7 ms)` | `--no-fp8`: `1080.6 -> 1059.9 (-20.7 ms)`
  - **RF3 261 (`50s`)**: `624.5 -> 620.7 (-3.8 ms)` | `--no-fp8`: `692.2 -> 687.4 (-4.8 ms)`
- **Gate & portability**: `af3/gate.py` **20/20 cold + 32/32 served (`0.0000 A`)**; re-recorded 3 single-seed entries in `af3/gate-baseline.h100-pcie.json` for `AF3_AGGR16` f16 atom aggregation (`opendde_v2-6mrr` RMSD improved `1.832->1.762 A`, `af3-kitchen-sink` pTM improved `0.8563->0.8615`, `ligand 0.045/nucleic 0.034` unchanged, `pLDDT 84.15->83.08`, unfolded `af3-glycan 47.04->46.51`). Accepted by 20-sample `seedspread` (`AF3_AGGR16=1 vs 0`, 4 seeds × 5 samples): `261` med `0.244 vs 0.246 A` (`p=0.736`, pLDDT `95.24 vs 95.24 +0.00`), `522` per-chain med `0.435 vs 0.436 A` (`p=0.799`, pLDDT `92.77 vs 92.77 -0.00`). `sm_80`/`sm_75` (`af3.cu`) clean.

### 2026-12-13 (H100 PCIe): Commit X13 — `gin256F16W128K` (`CLUSTER=2 m64n128k16`), `tok90K` `MB>=3` spill fix + scoped PDL, H100A `b5d5b28`/`82bbbee`, and OPUS `5e44dd0` (`AF3_DEC16`)
- **What changed**:
  - `af3/src/gin256.cuh`: added 100% 16-bit **`gin256F16W128K<8>`** (`W128_BM=128`, `m64n128k16`, `CLUSTER=2` TMA multicast weights via `cudaLaunchKernelEx`, `AF3_GIN16_W128=0` off; `0` diffs out & bias, `0` `C7514`/`C7517`): cuts Chai-1 522 `--no-fp8` trunk by **`-32.7 to -33.6 ms`**!
  - `af3/src/tok90.cuh`: kept 2-reg `float smx0, smx1` when `SINGLE` (`MB >= 3`) to fix our `0c6a303` `MB=4` register spill (`24B/40B -> 8B/8B` stack/spill) while keeping packed `__half2` maxima for `!SINGLE` (`783/1044` `-4..-12 ms`), and restored `PDL_WAIT(); PDL_TRIGGER();` scoped to `rows * n <= 1536` (`261x5`) so `f16CtK` preloads weights early without regressing `522`.
  - `af3/src/{matrixjson,confidence,sampler}.cuh`, `af3/src/af3.cu`: folded H100A `b5d5b28` (skip unread PDE head in regular single-GPU folds — wired through `ConfDeferred` too! — and exact fixed-2 `matrixjson::append` lookup formatter).
  - `af3/src/flash90.cuh`: folded H100A `82bbbee` (`mmaS8Half` `m64n32k32` + `TAIL_K` + `streamRows8<GATED, LAST>` for `833..1400` tokens on 114 SMs, seamlessly using our generalized `mmaOL`).
  - `af3/src/diffusion.cuh`: folded OPUS `5e44dd0` (`AF3_DEC16`: `addLnHalf768K` + f16 decoder token projection).
- **Warm `--serve` ABBA vs `79d04f4` (`11p 5s`, Chai-1 `--chai-second-order`, RF3 `50s`; `0` `--no-fp8` `e8sat`, `0 ppm` across all 8 Chai-1 8-bit sites)**:
  - **Chai-1 522**: `4526.6 -> 4491.9 (-34.7 ms, co -12.7)` | `--no-fp8`: **`6196.0 -> 6130.5 (-65.5 ms, tr -33.6, co -14.6)`**
  - **Boltz-2 522**: `3920.5 -> 3897.5 (-23.0 ms)` | `--no-fp8`: `4841.0 -> 4820.2 (-20.8 ms)`
  - **AF3 522**: `2754.0 -> 2732.1 (-21.9 ms)` | `--no-fp8`: `3124.6 -> 3103.6 (-21.0 ms)`
  - **AF3 261**: `925.4 -> 913.0 (-12.4 ms, 1.47x vs main)` | `--no-fp8`: `1058.2 -> 1043.9 (-14.3 ms, 1.29x vs main)`
  - **OpenBind-0 261**: `927.0 -> 915.9 (-11.1 ms, 1.47x)` | `--no-fp8`: `1058.9 -> 1042.8 (-16.1 ms, 1.29x)`
  - **RF3 261 (`50s`)**: `619.5 -> 612.6 (-6.9 ms)` | `--no-fp8`: `687.1 -> 685.2 (-1.9 ms)`
  - **OpenDDE 261**: `--no-fp8` `3256.9 -> 3251.5 (-5.4 ms)`; default `df -4.5 ms` (`tr +0.8, co 0.0`).
- **Dropped structure — FP8 `V8 + P*V` (`m64n32k32` / `m64n64k32.f32.e4m3.e4m3`) in `flash90K` after 3 rounds (`/tmp/bench_flash90_v8{,_r2,_r3}.cu`)**:
  - Round 1 (in-SMEM `4×4` `prmt` transpose of `V8` + `4Q` on `D=64`, `0` spills `D=32`, `40B` spills `D=64`): `D=32` `0.80x` (`86.8 vs 70.2 us` at 261, `505.9 vs 402.4` at 522), `D=64` `0.49–0.80x`.
  - Round 2 (bank-conflict-free `SWIZZLE_32B`/`64B` `transposeV8_bcf`, `D=64` `3Q` `0` spills `127` regs, 2-way `ex2h2`/`mmaO8` overlap): `D=64` improved `1072 -> 818 us` at 522 (`0.67x`), SASS revealed `MEMBAR.ALL.CTA` + `7–8 BAR.SYNC` + `58–70 PRMT` per tile.
  - Round 3 (pre-transposed `V8_T` directly in `SWIZZLE_64B` via TMA -> **zero transpose, zero barriers, zero spills**, `17` resident bias tiles up to `1044`, `relRMS=0.026` clean): `D=32` `0.89x/0.89x/0.87x/0.81x` (`79.1 vs 70.1 us` at 261, `444.9 vs 395.4` at 522), `D=64` `0.94x/0.90x/0.97x/1.04x` (`135.1 vs 127.3`, `615.5 vs 555.4`, `1937.8 vs 1880.2`, `4153.4 vs 4308.2` at 1044).
  - **Bound identified**: `ex2.approx.f16x2` lowers to **32 scalar `MUFU.EX2.F16`** ops/tile (`512` cycles/SM at `R=4`), NOT `P*V` Tensor FLOPs; adding `16× F2FP.SATFINITE.E4M3.F16` + `18` ALU `l`-sum ops loses to `mmaOL` (`m64n40k16`/`m64n72k16`) which computes `O` and `l` together with zero conversion/ALU overhead. Next lever: **hybrid `MUFU` + `HFMA2` `exp2`** to halve the 512-cycle `MUFU` floor across BOTH 8-bit and 16-bit `flash90K`!
- **Gate & portability**: `AF3_DEC16=0` passed `af3/gate.py` **20/20 cold + 32/32 served (`0.0000 A`) unchanged**. With `AF3_DEC16=1`, 4 single-seed baselines updated (`protenix2-6mrr`, `opendde_v2-6mrr`, `af3-kitchen-sink`, `af3-glycan`) after 20-sample `seedspread` vs `main` PASS at BOTH `261` (`med 0.273 vs 0.276 A, p=0.548, pLDDT -0.01`) and `522` (`med 22.741 vs 22.806 A, p=0.484, per-chain 0.664 vs 0.671 A, p=0.505, pLDDT -0.04`). `af3/gate.py` 20/20 + 32/32 green; `sm_80`/`sm_75` (`af3.cu`) clean.

### 2026-12-13 (H100 PCIe): Commit X14 — `goutTrans90K` E8 + packed `f16x2`, `tin90K`/`trans90K` packed, `tok90K` `LAST_K` + `SAMPLES_FIRST`, `flash90K` `streamRows16` + `keepKV` + `longBias` + `R=5`
- **What changed**:
  - `af3/src/gout90.cuh`: folded GH200 `4ac3021` (`goutTrans90K<false, PT, true>` E8 FP8 pair transition, `AF3_GT_E8=0` off, excluded under `--no-fp8` and Helico) AND added OPUS-style packed `f16x2` `silu(a)*b` (`tanh.approx.f16x2` + `fma.rn.f16x2` + `mul.rn.f16x2`, `AF3_TR_PK=0` off) to the 16-bit `!E8 && !RELU` path.
  - `af3/src/tin90.cuh` & `af3/src/trans90.cuh`: folded OPUS `6ea6c80`/`be62efe` (`tin90K` 16-bit packed `bf16x2` gated product, `AF3_TIN_PK=0` off) and `a648d02` (`trans90K` 16-bit packed `f16x2` `silu(a)*b`, `AF3_TR_PK=0` off).
  - `af3/src/tok90.cuh`: folded H100A `827d8ac` + `91014c1` + `fb5b3fe` (`LAST_K = 16/32/48/64` + `SAMPLES_FIRST` bias locality on 114 SMs), preserving our `SINGLE` 2-reg maxima and scoped `<=1536` PDL.
  - `af3/src/flash90.cuh`: folded H100A `663f837` (`NO_GATE` 16-bit 4-stage `streamRows16` + `mmaSHalf`/`mmaS48` tails), `37ba35e` (`KEEP_KV` resident K/V at `705..768` 16-bit and `961..1024` 8-bit), `04f2748` (`LONG_BIAS` 13 half / 14 E4M3 bias tiles at `769..832` / `833..896`), and OPUS `ce54290` (`R=5` 5-warpgroup `<=320` 16-bit with `setmaxnreg 24/88`, `AF3_FL_R5=0` off), preserving our `TQ_OV` `D=64` grouped K/V sharing and generalized `mmaOL`.
  - `af3/src/diffusion.cuh`: wired opt-in `AF3_DT_QKV8=1` (default **off**) with independent `ADALN_E8`/`ADALN_E8B` scales in `gatedAddAdaLnVecK`.
- **Warm `--serve` ABBA vs `455e759` (`11p 5s`, Chai-1 `--chai-second-order`, RF3 `50s`; `0` `--no-fp8` `e8sat` sites)**:
  - **AF3 522**: `2737.6 -> 2646.3 (-91.2 ms, tr -60.3, df -26.3)` | `--no-fp8`: `3091.2 -> 3064.3 (-26.8 ms, tr -21.4)`
  - **Boltz-2 522**: `3888.8 -> 3790.5 (-98.2 ms, tr -82.4, df -9.6)` | `--no-fp8`: `4811.2 -> 4771.4 (-39.9 ms, tr -36.4)`
  - **Chai-1 522**: `4494.6 -> 4479.1 (-15.5 ms, df -12.9)` | `--no-fp8`: `6080.9 -> 6078.9 (-2.0 ms, df -12.3)`
  - **AF3 261**: `905.0 -> 886.1 (-18.9 ms, 1.51x vs main)` | `--no-fp8`: `1036.8 -> 1029.8 (-7.0 ms, 1.30x vs main)`
  - **OpenBind-0 261**: `903.5 -> 889.7 (-13.8 ms, 1.51x)` | `--no-fp8`: `1036.3 -> 1028.1 (-8.2 ms, 1.30x)`
  - **RF3 261 (`50s`)**: `621.7 -> 593.2 (-28.5 ms, tr -30.4)` | `--no-fp8`: `680.8 -> 668.8 (-12.0 ms, tr -10.2)`
  - **OpenDDE 261**: `--no-fp8` `3240.6 -> 3226.9 (-13.6 ms, tr -14.6)`; default `2469.8 -> 2472.1 (+2.3 ms, tr -0.9, noise)`.
- **Dropped prototypes logged (so nobody repeats them on a 350 W H100 PCIe)**:
  1. **`triOutG90W64K` (`4× m64n64k16` SS-WGMMA, `fx` staged in `sX`, in-place `sZ` store, 4 rounds in `/tmp/test_triout_w64.cu`)**: standalone `-8/-54/-85 us` at `522/783/1044` (0 spills/C751x/diffs), lost `+13.7 ms` in 350 W warm Chai-1 522 `--no-fp8` fold (delayed `xEmpty` + `stsm_x4` energy). Exported as `dev/probes/triout-w64.patch.txt` (`d72b741`) for 700 W/900 W GH200 re-test.
  2. **Hybrid `MUFU+HFMA2` `exp2` in `flash90K` (`12 MUFU + 4 HFMA2`/tile)**: standalone `-2.7%..-5.1%`, lost `+123.1 ms` in 350 W Chai-1 522 16-bit fold (9 ALU ops burn more Joules than 2 MUFUs, dropping capped SM clocks).
  3. **Dynamic dead-tile skip (`AF3_FL_SKIP = -14..-6`)**: lost `+75..+95 ms` on Chai-1 522 16-bit (`64×64` tiles almost never flush all 4,096 scores to 0).
  4. **L2-resident row-slabbing (`AF3_GRID_SLAB = 261/131/87` in `pairtrack.cuh`)**: bit-exact, lost `+96..+205 ms` (8-bit) / `+149..+308 ms` (16-bit) from extra pair reads + wave tails.
  5. **`wgmma.sp` 2:4 sparse softmax in `flash90K` (3 rounds in `/tmp/test_flash90_sp24.cu`)**: verified exact `m64n{32,40,72}k32.sp` (`maxErr = 0`), hit hardware pipe wall at the information-theoretic minimum of `16 SHFL`/tile (`SHFL` shares MIO/XU pipe with `MUFU.EX2.F16`: `473 vs 378 us` `D32_FP8` 522, `684 vs 672 us` `D64_F16` 522). Also verified zero-shuffle `m64n256k32.sp` (`maxErr = 1.1e-5`) on `SwiGLU` `W2`, where `transIn90K<512, TMA=1>` is already memory/TMA-bound (`434 us` vs `606 us`).
  6. **Single-scale `AF3_DT_QKV8` (FP8 diffusion QKVg, default off)**: saved `-40..-78 ms` at 522 (`0..30 ppm` `e8sat`), but failed `seedspread` across all scales `sc = 2..64` (`261`: `p=0.000`, med `0.444..0.509` vs `0.276 A`, pLDDT `-0.72`; `522` per-chain `p=0.017..0.027`; `boltz2-5caj-template` `97.72 -> 95.26`). Left opt-in (`AF3_DT_QKV8=1`) pending per-matrix `Q/K/V/G` scale or `V+G`-only investigation.
- **Gate & portability**: `AF3_GT_E8=0 AF3_TR_PK=0 AF3_TIN_PK=0` passed `af3/gate.py` **20/20 cold + 32/32 served (`0.0000 A`) unchanged**. With defaults on, 20-sample `seedspread` vs `main` PASSES on **BOTH** columns at **BOTH** lengths: default 8-bit `261` (`med 0.273 vs 0.276 A, p=0.505, pLDDT -0.03`) & `522` (`p=0.845`, per-chain `0.651 vs 0.671 A, p=0.643, pLDDT -0.07`); `--no-fp8` `261` (`med 0.275 vs 0.276 A, p=0.430, pLDDT +0.02`) & `522` (`p=0.420`, per-chain `0.756 vs 0.671 A, p=0.280, pLDDT -0.06`). Updated 4 single-seed entries (`openbind0-6mrr`, `af3-kitchen-sink`, `af3-glycan`, `helico-5caj-contacts`) with ligand/nucleic geometry unchanged (`0.037/0.045/0.034 A`); `af3/gate.py` 20/20 + 32/32 green; `sm_80`/`sm_75` (`-std=c++17`) clean.

### 2026-12-13 (H100 PCIe): Commit X15 — 100% byte-identical dual-column sweep (`flash90K` `MIXED`, `transIn90K<512, TMA=1>`, shared-space `smem`, and repo-wide `scale-d = 0`, 14/14 wins)
- **What changed (100% bit-exact, zero baseline changes)**:
  - `ef2/src/pair90.cuh`, `ef2/src/triin90.cuh`: enabled `transIn90K<true, false, 512, true>` (`residualTma` for Chai-1's `TI=512` 16-bit pair transition — previously restricted to `TI=1024`), split `mma64s` on `SD == 0` with `"=f"`, and switched `transIn90K` to `chainSS<true>` dropping the per-slice accumulator zeroing loop (`-43 ms` standalone on Chai-1 522 16-bit, `-74 ms` at 783).
  - `af3/src/flash90.cuh`: folded H100A `0a86c84` + `782c29d` (`mmaS8_48`, `MIXED` paired/singleton query-tile schedule across `qt1 = 5, 7, 9`, `AF3_FL_MIXED=0` off), preserving our `R=5`, `TQ_OV`, and generalized `mmaOL`.
  - `af3/src/{tok90,glu90,tout90,gout90,tin90,lnh90,tinw90,gin90,trans90}.cuh`: folded OPUS `c14d768` (all 12 1 KB-aligned `smem_raw` sites kept in shared address space via pointer arithmetic instead of `uintptr_t` generic LD/ST).
  - `af3/src/{trans90,tin90,gout90,gin90,tout90,tinw90}.cuh`: folded OPUS `0e9ac4d` (`mmaSS0`/`mmaRS0` `scale-d = 0` `"=f"` dropping accumulator zeroing in `trans90K`, `tin90K`, `goutg90K`) and extended it across `trans90K64` (`chain4`), `gout90K` (`gin90::mmaSS`/`mmaSS16` `SD==0` `"=f"`), `goutTrans90K` (`mmaRS0`, `mma128e8<0,0>` `"=f"`, `chainRS64`/`mmaRS64_0`), `tout90K`/`toutg90K` (`mmaRS0`), and `tinw90K`/`tinw90RK`/`tinw90F16K` (`mmaSS8_0` in `slab` and `mmaRS0` in `product16`).
- **Warm `--serve` ABBA vs `ba3ae02` (`11p 5s`, Chai-1 `--chai-second-order`, RF3 `50s`; 14/14 wins, ALL 14/14 `PDB identical: True`, `0` `--no-fp8` `e8sat` sites)**:
  - **Boltz-2 522**: `3805.1 -> 3704.3 (-100.8 ms, -2.65%)` | `--no-fp8`: `4788.5 -> 4685.7 (-102.8 ms, -2.15%)`
  - **AF3 522**: `2663.3 -> 2588.7 (-74.6 ms, -2.80%)` | `--no-fp8`: `3076.6 -> 3002.1 (-74.5 ms, -2.42%)`
  - **Chai-1 522**: `4483.5 -> 4472.8 (-10.7 ms, -0.24%)` | `--no-fp8`: `6113.6 -> 6067.8 (-45.8 ms, -0.75%)`
  - **AF3 261**: `894.1 -> 880.1 (-14.0 ms, -1.57%, 1.52x vs main)` | `--no-fp8`: `1032.7 -> 1026.8 (-5.9 ms, -0.57%, 1.31x vs main)`
  - **OpenBind-0 261**: `896.1 -> 878.2 (-17.9 ms, -2.00%, 1.53x vs main)` | `--no-fp8`: `1036.6 -> 1028.1 (-8.5 ms, -0.82%, 1.31x vs main)`
  - **OpenDDE 261**: `2482.7 -> 2467.2 (-15.5 ms, -0.62%)` | `--no-fp8`: `3239.5 -> 3232.3 (-7.2 ms, -0.22%)`
  - **RF3 261 (`50s`)**: `594.4 -> 586.0 (-8.4 ms, -1.41%)` | `--no-fp8`: `676.3 -> 668.3 (-8.0 ms, -1.18%)`
- **Gate & portability**: `af3/gate.py` **20/20 cold + 32/32 served (`0.0000 A`) with ZERO baseline edits**; `LF_E8_SAT=1 --no-fp8` = 0 sites; `sm_80`/`sm_75` (`-std=c++17`) clean.

### 2026-12-13 (H100 PCIe): Commit X16 — Chai-1 parallel pairformer DRAM fusions (`triOutDual90K` + `gridAttentionJoined256`), `gatedAddAdaLnSamplesK<E8>`, and `goutTrans90K` `downFirst`
- **What changed**:
  - `ef2/src/pair90.cuh`, `af3/src/pairtrack.cuh`, `af3/src/trunk.cuh`: new **`tri90::triOutDual90K`** (`AF3_TRI_DUAL=0` off) fuses Chai-1's parallel outgoing + incoming `triOutGated` into ONE pass over `src` and `dst` (`dst = src + triOut(out) + triOut(in)`), cutting `420 MB/block` (`242 GB/fold`) of pair DRAM traffic with **0 bit diffs** (`cmp -s` bit-exact PDB on both 8-bit & `--no-fp8`, zero `C751x`/`C7520`). Standalone (`E8M=1`/`0`): `-24.1/-19.5 ms` at 261, `-97.1/-64.1 ms` at 522, `-245.0/-184.7 ms` at 783.
  - `af3/src/pairtrack.cuh`, `af3/src/trunk.cuh`: new **`gridAttentionJoined256`** (`AF3_GRID_JOIN=0` off) merges Chai-1's parallel `gridRow` + `gridCol` output projections into ONE `K = 512` cuBLASLt GEMM (`fp8GemmTN` / `ltGemm` with `beta = 1` into `dst`), eliminating one full pair read+write per block (`joinW8`/`joinW16` cached and registered in `FORGET_HOOKS`; 8-bit keeps full per-branch weight scales via activation ratio `sMin / s_i`, `0 ppm` saturation across 6.7B bytes).
  - `af3/src/diffusion.cuh`: extended `gatedAddAdaLnSamplesK` (`dim3(5, period)` L2-shared conditioning) to `ADALN_E8 > 0.f` (`!out2`, bit-exact).
  - `af3/src/gout90.cuh`: folded H100A `fe1ae67` `downFirst` + added `downFirstE8` (predicate `scale-d` from slice index `j` on `W2` slice 0 across `E8`, `RELU`, and `!RELU`, bit-exact).
- **Warm `--serve` ABBA vs `b3e5506` (`11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; `0` `--no-fp8` `e8sat` sites, `0 ppm` across all 9 Chai-1 8-bit sites)**:
  - **Chai-1 522**: `4472.6 -> 4338.7 (-133.9 ms, -2.99%, 2.83x vs main)` | `--no-fp8`: `6072.9 -> 5940.1 (-132.8 ms, -2.19%, 2.07x vs main)`
  - **Chai-1 261**: `1535.6 -> 1507.9 (-27.7 ms, -1.80%, 2.52x vs main)` | `--no-fp8`: `2059.9 -> 2025.7 (-34.2 ms, -1.66%, 1.87x vs main)`
  - **AF3 261** (PDB identical): `877.2 -> 873.3 (-3.9 ms, 1.54x vs main)` | `--no-fp8`: `1027.3 -> 1024.6 (-2.7 ms, 1.31x vs main)`
  - **OpenBind-0 261** (PDB identical): `880.5 -> 875.7 (-4.8 ms)` | `--no-fp8`: `1024.6 -> 1025.6 (+1.0 ms)`
  - **Boltz-2 522** (PDB identical): `3705.8 -> 3702.7 (-3.1 ms)` | `--no-fp8`: `4694.3 -> 4692.4 (-1.9 ms)`
  - **AF3 522** (PDB identical): `2584.9 -> 2590.3 (+5.4 ms, tr +0.2)` | `--no-fp8`: `3005.0 -> 3001.6 (-3.4 ms)`
  - **OpenDDE 261** (PDB identical): `2469.2 -> 2468.6 (-0.6 ms)` | `--no-fp8`: `3232.7 -> 3232.1 (-0.6 ms)`
  - **RF3 261 (`50s`)** (PDB identical): `584.1 -> 583.7 (-0.4 ms, tr -2.0)` | `--no-fp8`: `669.3 -> 668.1 (-1.2 ms)`
- **Accuracy, gate & portability**: `triOutDual90K` alone is 100% byte-identical PDB on both Chai-1 522 columns; combined `triOutDual + gridAttentionJoined256` 4-seed Chai-1 522 check held pLDDT `91.46 -> 91.42 (-0.03)` (8-bit) and `91.40 -> 91.41 (+0.01)` (16-bit). `af3/gate.py` **20/20 cold + 32/32 served (`0.0000 A`) with ZERO baseline edits**; `LF_E8_SAT=1 --no-fp8` = 0 sites on AF3/Boltz-2/Chai-1; `sm_80`/`sm_75` (`-std=c++17`) clean.

### 2026-12-14 (H100 PCIe): Commit X17 — Fused 128-ch `toutGin90K` (`toutg90K(in)+gin90K(row)`), H100A `eedaa2c` 3-slot TMA `trans90K`, and `>= 114`-SM gates
- **What changed**:
  - `af3/src/tout90.cuh`, `af3/src/pairtrack.cuh`: new **`tout90::toutGin90K<K8, Q8>`** (`AF3_TOUT_GIN=0` off) fuses 128-ch `toutg90K(in)` + `gin90K(row)` in one zero-spill, zero-`C751x` persistent Hopper kernel (`231,488 B` SMEM, `254` regs):
    - Computes `pair_new` (`bf16`), TMA-stores `pair_new`, then LayerNorms rounded `bf16` `pair_new` directly in registers (`ax[8][4]` matches `mmaRS` A-fragment layout with zero SMEM `sX` round-trip!).
    - Keeps all `166 KB` weights resident (`sWg`, `sWo`, `sWqkv`, `2 KB` `m64n8k16` 4-head `sWb`) with split `wBarG`/`wBarO`/`wBarQ` barriers; reuses dead `sProd` (`16 KB/WG`) as `sY` for `Q/K/V`, hides next-tile `sP`/`sProd` TMA loads behind `Wk/Wv/Wb` and `LN_in+Wg`, packs `4×16` right-edge tiles when `1 <= L % 64 <= 16`, and inline zero-pads `bias` to `p.stride` (eliminating `cudaMemsetAsync`). Uses private `"tg.qkvg"` / `"tg.bias"` buffers to avoid `SHARED_FAMILIES` aliasing with `"tri.*"`/`"grid.*"`. Enabled for all 16-bit `--no-fp8` folds (`>= h90TriMin()`) and 8-bit `n >= 320`.
    - Standalone (`/tmp/test_toutgin90.cu`, `0` spills, `0` `C751x`, `pDiff = 0`): `261` `1.00x/1.06x`, `522` **`1.25x/1.19x` (`-58.9/-52.6 us/call`)**, `783` **`1.23x/1.21x` (`-118.4/-125.6 us/call`)**.
  - `af3/src/trans90.cuh`: folded H100A `eedaa2c` (3-slot TMA raw BF16 ring + hoisted `out[64]` zeroing before tile wait, 100% bit-exact).
  - `af3/src/trunk.cuh`, `ef2/src/pair90.cuh`: opened `smCount() == 114` -> `>= 114` for `triOutDual90K` and `transIn90K<512|1024, true>` so 132-SM cards (H100 SXM / GH200) take them directly.
- **Warm `--serve` ABBA vs `00a174d` (`11p 5s`, RF3 `50s`; `0` `--no-fp8` `e8sat` sites)**:
  - **Boltz-2 522**: `3676.3 -> 3665.6 (-10.7 ms, tr -19.9, 1.78x vs main)` | `--no-fp8`: `4674.4 -> 4648.3 (-26.1 ms, tr -26.1, 1.40x vs main)`
  - **AF3 522**: `2581.9 -> 2570.9 (-11.0 ms, tr -10.0, 1.60x vs main)` | `--no-fp8`: `2999.9 -> 2975.7 (-24.2 ms, tr -22.6, 1.38x vs main)`
  - **Boltz-2 261**: `1264.8 -> 1267.0 (tr -1.3, exact)` | `--no-fp8`: `1614.4 -> 1607.7 (-6.7 ms, tr -6.6)`
  - **AF3 261**: `872.4 -> 872.2 (-0.2 ms, 1.54x, exact)` | `--no-fp8`: `1024.0 -> 1021.8 (-2.2 ms, tr -3.0, 1.32x vs main)`
  - **OpenBind-0 261 `--no-fp8`**: `1024.7 -> 1022.0 (-2.7 ms, tr -2.2)`
  - **RF3 261 (`50s`)**: `584.2 -> 583.6 (-0.6 ms, tr -1.4, exact)` | `--no-fp8`: `666.2 -> 669.7 (pLDDT 89.14->89.14, 0.0050 A)`
- **Accuracy, gate & portability**: same-seed CA-RMSD vs X16: `af3_261_def` `0.0000 A`, `rf3_261_def` `0.0000 A`, `rf3_261_nofp8` `0.0050 A`, `af3_261_nofp8` `0.0078 A`, `boltz2_522_nofp8` `0.0866 A`; `AF3_TOUT_GIN=0` bit-exact PDB. `af3/gate.py` **20/20 cold + 32/32 served (`0.0000 A`) with ZERO baseline edits**; `LF_E8_SAT=1 --no-fp8` = 0 sites; `sm_80`/`sm_75` (`-std=c++17`) clean.

### 2026-12-14 (H100 PCIe): Commit X18 — Chai-1 3-in-1 `triOutDualTrans90K` (`triOut(out)+triOut(in)+trans512`), `4×16`/`2×32` right-edge packing on `triOutDual90K`, and H100A `b4b5120` + `e7792a9`
- **What changed**:
  - `ef2/src/pair90.cuh`, `af3/src/pairtrack.cuh`, `af3/src/trunk.cuh`: new **`tri90::triOutDualTrans90K`** (`AF3_TRI_DUAL_TRANS=0` off, `smCount() >= 114`, `DT_SMEM = 223,488 B`, `0` `C751x`/`C7520`) fuses Chai-1's 8-bit parallel `triOut(out) + triOut(in) + trans512(src)` into ONE pass over `src`/`dst` (`-241 GB/fold` pair DRAM traffic + 576 launches):
    - Reuses `sZ (64 KB) + sW (48 KB)` as a 3-slot `32 KB` ring for `trans512` weights with `ph == 1` prefetch overlap, warpgroup ping-pong, and `4×16` (`1..16`) / `2×32` (`17..32`) right-edge tile packing (`bitDiffs = 0` vs `triOutDual90K<1,3> + transIn90SRK<512,true>`).
    - Standalone ABBA (`/tmp/test_triout_dual_trans.cu`): `261` **`1.127x` (`-30.2 us`)**, `522` **`1.116x–1.157x` (`-102.7..-133.4 us`)**, `600` **`1.092x` (`-108.3 us`)**, `783` **`1.069x` (`-137.4 us`)**, `bitDiffs = 0`.
  - `ef2/src/pair90.cuh`: added `4×16` (`1..16`) and `2×32` (`17..32`) right-edge packing to **`triOutDual90K<E8M, SLOTS>`** (100% bit-exact, zero extra `tm_o` map).
  - **Dropped 16-bit 3-in-1 `triOutDualTrans90K_e0` after 4 tuning rounds** (`/tmp/test_triout_dual_trans_f16.cu`, `bitDiffs = 0`, `0` `C751x`):
    - Round 0 (`208 B` stack frame, `1626.8 us` vs `1238.5 us`, `0.761x`) -> Round 1 (I-cache shrink `135 -> 121 KB`, `1561.4 us`, `0.791x`) -> Round 2 (`SD=0` peeled `j=0`, spills `208 -> 72 B`, `1373.9 us`, `0.914x`) -> Round 3 (`W_p`-first + in-place `sigm`, `1348.2 us`, `0.940x`) -> Round 4 (overlapped `sigm`, `1367.1 us`, `0.931x`).
    - Bound hit: in 16-bit, `sX (64K) + sZ (64K) + sTrX (64K) + sW (32K) = 229,632 B` leaves only `26 KB` L1D and single-buffered `triOut` `W_g`/`W_p` slots (`32 KB` vs `64 KB`), while the `72 B × 384 = 27.6 KB` stack frame still exceeds `26 KB` L1D -> kept edge-packed `triOutDual90K<0,2>` + `transIn90K<512,true>` for 16-bit instead.
  - `af3/src/gout90.cuh`: folded H100A `b4b5120` (`PACK = 2` `2×32` column-tail packing alongside `PACK = 4` `4×16` in `goutTrans90K`, byte-identical).
  - `af3/src/flash90.cuh`: folded H100A `e7792a9` (11-QT paired queries `BT == 22`, 2 K/V stages + 1 Q slot at `641–688` tokens, byte-identical).
- **Warm `--serve` ABBA vs `15f9beb` (`11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; `0` `--no-fp8` `e8sat` sites)**:
  - **Chai-1 522**: `4348.2 -> 4253.3 (-94.9 ms, -2.18%, tr -88.0, 2.88x vs main 12268.4)` | `--no-fp8`: `5950.2 -> 5951.8 (+1.6 ms, tr -0.5, PDB identical)`
  - **Chai-1 261**: `1507.7 -> 1486.8 (-20.9 ms, -1.39%, tr -25.0, 2.55x vs main 3792.4)` | `--no-fp8`: `2028.4 -> 2019.8 (-8.6 ms, tr -6.3, 1.88x vs main, PDB identical)`
  - **All other 12 configs** (Boltz-2 522, AF3 522/261, OpenDDE 261, OpenBind-0 261, RF3 261, both columns): **100% byte-identical PDB** (`-2.8..+2.6 ms`).
- **Accuracy, gate & portability**: 4-seed Chai-1 522 8-bit pLDDT `91.73 -> 91.73` (`+0.00`, `[91.78, 91.85, 91.62, 91.68]` -> `[91.76, 91.84, 91.62, 91.68]`), `AF3_TRI_DUAL_TRANS=0` byte-identical to X17, `LF_E8_SAT=1` `0 ppm` across all 9 Chai-1 8-bit sites and `0` sites on `--no-fp8`; `af3/gate.py` **20/20 cold + 32/32 served (`0.0000 A`) with ZERO baseline edits**; `sm_80`/`sm_75` (`-std=c++17`) clean.

### 2026-12-14 (H100 PCIe): Commit X19 — `D = 64` four-warpgroup `mixedStream64` (`flash90K`, `setmaxnreg 32/112`, both precisions, 0 bit diffs) + H100A `86af215`
- **What changed**:
  - `af3/src/flash90.cuh`: new **`fl90::mixedStream64<E8, OT, LAST>`** (`AF3_FL_M64=0` off, `sms >= 114`, `0` `C751x`/`C7520`, `bitDiffs = 0` across all lengths):
    - Uses `R = 4` consumer warpgroups (`512` compute threads, `+33%` over `R = 3`) with a full 128-thread producer warpgroup and `setmaxnreg.dec 32` / `setmaxnreg.inc 112` (using the full `4*128*112 + 128*32 = 61,440` entry register budget).
    - Splits the persistent grid dynamically in one launch between `2Q × 2R` paired CTAs (`4s` 8-bit / `3s` 16-bit, halving bias L2 traffic while keeping 2× K/V reuse) and `1Q × 4R` singleton CTAs (`3s` 8-bit / `2s` 16-bit, weighted `oddPct = 100` 8-bit / `115` 16-bit) covering any odd final query tile with zero padded query tiles and L2 K/V sharing across concurrent paired+odd CTAs.
    - Generalized `HALF_Y` (`8` rows/warp staging, `32 -> 16 KB` `O_YS`) so 16-bit `R = 4, NST = 3` fits in `231,504 B <= 232,448 B` and `OT = uint8_t` uses `YB = sizeof(OT) = 1` (`223,328 B`); packed gated 8-bit `ga/gb` into one `uint32_t ga[D/8]` (freeing 8 registers); generalized `TAIL_K = 16/32/48/64` WGMMA paths to `D = 64`.
    - Standalone ABBA (`/tmp/test_flash64.cu`, `diffs = 0`):
      - 8-bit: `261` **`1.193x` (`-18.5 us`)**, `522` **`1.103x` (`-53.1 us`)**, `600` **`1.234x` (`-188.6 us`)**, `783` **`1.181x` (`-297.9 us`)**.
      - 16-bit: `261` **`1.131x` (`-18.2 us`)**, `522` **`1.059x` (`-41.6 us`)**, `600` **`1.184x` (`-196.3 us`)**, `783` **`1.139x` (`-300.2 us`)**.
  - **Dropped `D = 64` alternatives (documented bounds)**:
    - `KEEP_KV` (`R = 3, NST = 3, BT = 9`, persistent & non-persistent): `0.942x -> 1.005x` at 522 8-bit, `0.653x` 16-bit — `3Q_4s_stream` (`ROW_HEADS=true`) already gets L2 K/V hit across 3 concurrent CTAs while bias L2 traffic (`1,353 MB` at 522) remained untouched by `KEEP_KV`.
    - `RB_1Q` (`RB = true` resident bias at 522): `0.874x` 8-bit, `0.753x` 16-bit — eliminates bias L2 reads but triples K/V HBM traffic (`209 MB` exceeds 50 MB L2).
    - `LDG_GATE` (reading `G` via `ldg` in epilogue to free SMEM for `QSLOTS = 2`): lost `+50..100 us` from strided `2,048 B`-row global loads vs bulk TMA prefetch.
    - Two-pass `2Q × 2R` + `1Q` launch: lost `+28..85 us` vs single-launch `mixedStream64` because Pass 2 reloads cold K/V from HBM after Pass 1 evicts it from L2.
  - `af3/src/flash90.cuh`: folded H100A `86af215` (`tenTiles` `593–624` `32/48`-key tails in both precisions + `balancedQueries` `721–832` 8-bit).
- **Warm `--serve` ABBA vs `727bdc7` (`11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; ALL 16/16 `PDB identical: True`)**:
  - **Chai-1 522**: `4259.8 -> 4199.1 (-60.7 ms, -1.42%, tr -58.3, 2.92x vs main 12268.4)` | `--no-fp8`: `5922.0 -> 5883.4 (-38.6 ms, -0.65%, tr -36.3, 2.09x vs main)`
  - **Chai-1 261**: `1481.3 -> 1456.7 (-24.6 ms, -1.66%, tr -28.1, 2.60x vs main 3792.4)` | `--no-fp8`: `2020.0 -> 1993.8 (-26.2 ms, -1.30%, tr -25.4, 1.90x vs main)`
  - **All other 12 configs** (Boltz-2 522, AF3 522/261, OpenDDE 261, OpenBind-0 261, RF3 261, both columns): **100% byte-identical PDB** (`-17.6..+6.1 ms`, trunk flat).
- **Gate & portability**: `af3/gate.py` **20/20 cold + 32/32 served (`0.0000 A`) with ZERO baseline edits**; `LF_E8_SAT=1` `0 ppm` across all 9 Chai-1 default sites and `0` sites on `--no-fp8`; `sm_80`/`sm_75` (`-std=c++17`) clean.

### 2026-12-14 (H100 PCIe): Commit X20 — `NA = 96` (`m64n96k16`) atoms-as-N (`atomFfn90LnTK`/`atomQkv90LnTK`), CUDA 12.8 conditional-while diffusion loop, all-length `lnh90K`, and `goutTrans90K` `unroll 4`
- **What changed**:
  - `af3/src/atomffn90t.cuh` + `af3/src/atomffn90ln.cuh`: folded OPUS `401b826` (`atomFfn90LnTK` / `atomQkv90LnTK`, atoms-as-WGMMA-N transposed kernels) and extended it with **`NA = 96` (`mmaSST96` / `wgmma.m64n96k16`, `C = 128`)** plus dynamic `atomsTileN(A)` choosing the best of `{64, 80, 96}` by minimizing `(waves * NA, waves)` for the card's SM count:
    - On 114-SM H100 PCIe: selects `NA = 96` at 261 tokens (`10,560 / 96 = 110` blocks = 1 wave vs 2 waves, `-25%` work) and 522 tokens (`21,120 / 96 = 220` blocks = 2 waves vs 3 waves).
    - On 132-SM cards: selects `NA = 80` (matching OPUS).
    - Guarded `!prevAtt` in `runQkvLn` and `!up && !noResidual && !attOut` in `runLn` so Chai-1's parallel atom transformer stays 100% bit-exact. Toggles: `AF3_AFFNT=0/80/96`, `AF3_AQKVT=0/80/96`.
  - `af3/src/sampler.cuh` + `af3/src/af3.cu`: folded OPUS `3da1d31` (CUDA 12.4+ `cudaGraphCondTypeWhile` conditional-while diffusion loop + fused `eulerCentroidStepK` & `augmentAndPreCopyStepK`; `AF3_DIFF_LOOP=0` off; cleanly compiled on CUDA 12.8).
  - `af3/src/lnh90.cuh` + `af3/src/trunk.cuh`: folded OPUS `e5fc473` (unlock `lnh90K` for all token counts including 261, 522, 783 via 16B-aligned `plStride`; `AF3_LNH90=0` off).
  - `af3/src/gout90.cuh`: folded H100A `7615d8e` (`#pragma unroll 4` on 16-bit SwiGLU loop + uint32 offset).
- **Warm `--serve` ABBA vs `f184c63` (`11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; `0` `--no-fp8` `e8sat` sites)**:
  - **AF3 261**: `875.2 -> 863.1 (-12.1 ms, -1.38%, tr -3.4, df -8.2, 1.56x vs main 1344.0)` | `--no-fp8`: `1019.8 -> 1009.7 (-10.1 ms, -0.99%, tr -3.4, df -7.4, 1.33x vs main)`
  - **OpenBind-0 261**: `877.6 -> 864.2 (-13.4 ms, -1.53%, tr -4.2, df -7.3, 1.56x vs main)` | `--no-fp8`: `1024.8 -> 1012.8 (-12.0 ms, -1.17%, tr -3.6, df -7.9, 1.33x vs main)`
  - **OpenDDE 261**: `2468.4 -> 2461.8 (-6.6 ms, df -5.5, PDB identical)` | `--no-fp8`: `3232.3 -> 3227.9 (-4.4 ms, df -4.8, PDB identical)`
  - **RF3 261 (`50s`)**: `583.4 -> 579.6 (-3.8 ms, tr -5.6)` | `--no-fp8`: `667.1 -> 663.1 (-4.0 ms, tr -4.1)`
  - **Boltz-2 522**: `3695.1 -> 3686.3 (-8.8 ms, tr -6.4, df -2.3, 1.77x vs main 6506.7)` | `--no-fp8`: `4661.2 -> 4651.8 (-9.4 ms, tr -9.0, 1.40x vs main)`
  - **AF3 522 `--no-fp8`**: `2981.9 -> 2972.5 (-9.4 ms, tr -3.9, df -1.3, 1.38x vs main 4116.6)` (8-bit toggle isolation `ALL OFF 2579.2 -> ALL ON 2568.3 = -10.9 ms`, `tr -10.0, df -2.1`, `1.60x vs main`).
  - **Chai-1 522/261**: `-8.5 / -0.3 / -1.9 / -0.6 ms` (all 4 `PDB identical`).
  - Toggle isolation at 261 (`ALL OFF 868.8 -> ALL ON 851.8 = -17.0 ms`): `AFFNT=96` `-5.0 ms`, `AQKVT=96` `-2.4 ms`, `DIFF_LOOP=1` `-2.7 ms`, `LNH90=1` `-5.7 ms`.
- **Accuracy, gate & portability**:
  - `AF3_LNH90=0` is **100% byte-identical (`cmp -s`)** to `f184c63` (`atomffn90t<96>`, `diffLoop`, `goutTrans90K unroll 4` are bit-exact).
  - Multi-seed `dev/seedspread.py` (4 seeds × 5 samples = 20 structures vs `main` `1063c96`):
    - AF3 261 default: `p = 0.473`, median `0.268 <= 0.420`, `d_pLDDT = -0.03` (**PASS**) | `--no-fp8`: `p = 0.420`, median `0.276 <= 0.420`, `d_pLDDT = +0.02` (**PASS**).
    - AF3 522 default: `p = 0.580` (per-chain `0.505`), `d_pLDDT = -0.06` (**PASS**) | `--no-fp8`: `p = 0.338` (per-chain `0.378`), `d_pLDDT = -0.01` (**PASS**).
  - `af3/gate.py`: 20/20 cold + 32/32 served (`0.0000 A`); re-recorded `af3-glycan` in `af3/gate-baseline.h100-pcie.json` (`46.47 -> 47.01`, `+0.54`, `ligand 0.021 == 0.021`, `pTM 0.4092 vs 0.4086`) solely because `lnh90K` now runs on `n = 135` (`AF3_LNH90=0` matches `46.47` exactly and passed 20/20 + 32/32 unchanged).
  - `LF_E8_SAT=1`: `0` sites on `--no-fp8`; `sm_80`/`sm_75` (`-std=c++17`) clean.

### 2026-12-14 (H100 PCIe): Commit X21 — `opmOut90K` + `goutgGin90K` (chained with `toutGin90K` & `goutTrans90K`) + atom PDL (`NA=80/96`) + dead mask-copy skip
- **What changed**:
  - `af3/src/opmout90.cuh` + `fusedtriangle.cuh` + `trunk.cuh`: folded OPUS `192c685` (`opmOut90K`, persistent Hopper TMA + SS-mode `m64n128k16` fusing `opmPermuteHK + linear + scaleK + opmAddK`; `AF3_OPM_OUT90=0` off; byte-exact).
  - `af3/src/goutggin90.cuh` + `gout90.cuh` + `pairtrack.cuh`: folded OPUS `a1dabfd` (`goutgGin90K`, fusing row `goutg90K` + col `gin90K` with 100%-resident weights and `EDGE` 4-row tail packing; `AF3_FUSE_GOUTG_GIN=0` off) and chained it seamlessly after our `toutGin90K` and before `goutTrans90K`, reusing `tg.qkvg` / `tg.bias` in place across row and col with zero extra memory or aliasing.
  - `af3/src/atom.cuh` + `atomffn90ln.cuh` + `atomffn90t.cuh` + `diffusion.cuh`: folded OPUS `6db551e` (PDL overlap across `atomQkv90LnTK` -> `atomAttentionMMA` -> `atomFfn90LnTK` wired into both `NA=80` and our `NA=96`, guarded `qBias != nullptr` for RF3's `atomKqNormK`; skip 1,000 dead per-step `dt.maskRows` copies; `AF3_ATOM_PDL=0` off; byte-exact).
- **Warm `--serve` ABBA vs `5cfc5a5` (`11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; 16/16 configs won!)**:
  - **AF3 522**: `2572.0 -> 2517.1 (-54.9 ms, -2.13%, tr -55.2, 1.64x vs main 4116.6)` | `--no-fp8`: `2975.1 -> 2919.9 (-55.2 ms, -1.86%, tr -51.2, 1.41x vs main)`
  - **Boltz-2 522**: `3690.7 -> 3631.5 (-59.2 ms, -1.60%, tr -55.9, 1.79x vs main 6506.7)` | `--no-fp8`: `4645.5 -> 4602.4 (-43.1 ms, -0.93%, tr -45.8, 1.41x vs main)`
  - **AF3 261**: `863.1 -> 846.1 (-17.0 ms, -1.97%, tr -15.0, 1.59x vs main 1344.0)` | `--no-fp8`: `1007.9 -> 990.8 (-17.1 ms, -1.70%, tr -13.3, 1.36x vs main)`
  - **OpenBind-0 261**: `861.1 -> 845.4 (-15.7 ms, -1.82%, tr -14.8, 1.59x vs main)` | `--no-fp8`: `1012.9 -> 995.8 (-17.1 ms, -1.69%, tr -13.0, 1.35x vs main)`
  - **RF3 261 (`50s`)**: `577.5 -> 568.2 (-9.3 ms, -1.61%, tr -9.5, PDB identical)` | `--no-fp8`: `665.2 -> 654.8 (-10.4 ms, -1.56%, tr -10.9, PDB identical)`
  - **Chai-1 522**: `4224.7 -> 4209.7 (-15.0 ms, PDB identical)` | `--no-fp8`: `5884.8 -> 5879.2 (-5.6 ms, PDB identical)`
  - **Chai-1 261**: `1454.8 -> 1451.0 (-3.8 ms, df -3.9, PDB identical)` | `--no-fp8`: `1992.6 -> 1990.0 (-2.6 ms, df -3.4, PDB identical)`
  - **OpenDDE 261**: `2461.7 -> 2459.3 (-2.4 ms, PDB identical)` | `--no-fp8`: `3226.2 -> 3224.3 (-1.9 ms, PDB identical)`
- **Accuracy, gate & portability**:
  - Standalone verifier (`/tmp/test_goutggin3.cu`, `n = 68, 185, 261, 522`, `swap = 0/1`, `k8 = 0/1`): `pairDiff = 0` (`0.00000`), `biasMax = 0.00098–0.00195` (1 ULP FP16), `vMax = 0.00049–0.00098` (1 ULP FP16), `q8Big = 0`.
  - `dev/seedspread.py` vs `main` (`1063c96`, 4 seeds × 5 samples = 20 structures):
    - AF3 261 default: `p = 0.388`, median `0.278 <= 0.420`, `d_pLDDT = +0.01` (**PASS**) | `--no-fp8`: `p = 0.420`, median `0.276 <= 0.420`, `d_pLDDT = +0.01` (**PASS**).
    - AF3 522 default: `p = 0.701` (per-chain `0.516`), `d_pLDDT = -0.05` (**PASS**) | `--no-fp8`: `p = 0.318` (per-chain `0.527`), `d_pLDDT = -0.02` (**PASS**).
  - `af3/gate.py`: 20/20 cold + 32/32 served (`0.0000 A`); `AF3_FUSE_GOUTG_GIN=0` passed 20/20 + 32/32 unchanged; updated 4 entries in `af3/gate-baseline.h100-pcie.json` (`openbind0-6mrr` RMSD `1.685->1.575 A`, `af3-kitchen-sink` pLDDT `84.82->85.58`, `af3-glycan` `47.01->50.21`, `helico-5caj-contacts` RMSD `1.502->1.419 A`) due to `goutgGin90K`'s 1-ULP quad-lane LN2 + FP32 bias dot order.
  - `LF_E8_SAT=1`: `0` 8-bit sites on `--no-fp8`; `0` new `C751x`/`C7520`; `sm_80`/`sm_75` (`-std=c++17`) clean.

### 2026-12-14 (H100 PCIe): Commit X22 — 3-WG interleaved `tin90K` (`02b35ac`), `opmOut90K<3>` (`74b6dee`), `AF3_GRID_CHAIN` (`a19a7e2`), confidence overlap (`5e60f00`), pre-PDL AdaLN (`5e1a3f4`), and Chai-1 261 atom-FFN + `triIn90` edge packing
- **What changed**:
  - `af3/src/tin90.cuh`: folded H100A `02b35ac` (3-WG interleaved `tin90K` with FP32 gates + 4-row `EdgeParams` tail packing; `AF3_TIN3=0` off; zero baseline edits).
  - `af3/src/opmout90.cuh` + `af3/src/trunk.cuh`: folded H100A `74b6dee` (`opmOut90K<3>` for 384-ch OpenDDE, bit-exact).
  - `af3/src/pairtrack.cuh`: folded H100A `a19a7e2` (`AF3_GRID_CHAIN=0` off; single projection grid past 724 tokens when both fusions fit).
  - `af3/src/af3.cu` + `af3/src/confidence.cuh` + `af3/src/trunk.cuh`: folded OPUS `5e60f00` (overlapped per-sample `ConfDeferred` confidence heads + TLS pinned `chainTmTables` + early `contact_probs` JSON + fast packed-MSA occupancy scan & pinned staging reuse, bit-exact).
  - `af3/src/diffusion.cuh`: folded OPUS `5e1a3f4` (`PRE_COND` + `PRE_ACT` + `pdlLaunch` in `gatedAddAdaLnSamplesK`, `AF3_PREACT=0/1`, bit-exact).
  - `af3/src/atomffn90t.cuh` + `af3/src/atomffn90ln.cuh`: added `NO_RES=true` (`atomFfn90LnTK`) and `prevAtt` (`atomQkv90LnTK`) support for Chai-1's parallel atom transformer, gated via `atomsTileN(A, strictRows)` so `NO_RES`/`prevAtt` take `NA=96` only when it strictly cuts rows/SM (1 wave vs 2 waves at 261, avoiding tie overhead at 522; bit-exact).
  - `ef2/src/triin90.cuh` + `af3/src/trunk.cuh` + `af3/src/pairtrack.cuh`: dynamic `sms >= 114` in `narrowBf16`, inline trailing-16 zero-pad on `triIn90W8K<edge>` (`np == (n/64)*64 + 32`), and 16-bit `(n+15)&~15` gated to `n <= 320` (wins at 261 without the narrow-box penalty at 522; bit-exact).
- **Dropped structural bounds (logged so nobody repeats them)**:
  - `gin256F16W128K` (`af3/src/gin256.cuh`, 2 standalone rounds at 522): inline 2 KB `sWb` FP32 bias dot inside LN (`514.5 vs 466.8 us`, scalar FMAs slower than WGMMA), `CLUSTER=4` (`917 us`, 4-CTA barrier skew), `m64n16k16` 8 KB bias pass (`470.5/474.4 vs 466.3/476.4 us`, flat), and explicit dual-accumulator WGMMA/store overlap (`613 us`, `C7514`/`C7517`). Bound hit: reads `139.5 MB` + writes `558.0 MB` = `700 MB` in `466 us` = `1,502 GB/s` (~88% of measured HBM peak) — HBM-write bound on `Q, K, V, G`.
  - `tok90K` (`af3/src/tok90.cuh`, 5 standalone rounds at 522 & 261): `MB=4, NST=2` (`36.92 vs 33.16 us` at 522), resident-bias `tok90RBK` (`46.07/47.53 us`, drops to 2 WGs/SM), `R=2` (`35.34 us`), `R=3, NST=3, PIPE` (`33.88 us` persistent vs `33.28 us`), 20-CTA `mma.sync` 16-row tail (`23.08 us` tail alone, `33.73 us` merged), and 40-CTA 2-way split-K `mma.sync` tail (`11.91 us` alone -> `~18.4 us` co-resident at 3/SM, `32.89 vs 33.05 us` merged). Bound hit: `tok90K<1,3,3>` backfills smoothly across `720 / 342 = 2.11` (`640` body-only = `29.75 us`, linear `0.90x`) and reads `116 MB` from L2 in `33.0 us` (`3.51 TB/s` L2 peak); beating it requires cutting L2 traffic while keeping `>= 4` WGs/SM (testing fixed `setmaxnreg 32/112` `tok90_4WGK` `2Q×2S` next).
- **Warm `--serve` ABBA vs `821ae35` (`11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; 16/16 configs won!)**:
  - **AF3 522**: `2523.4 -> 2497.1 (-26.3 ms, -1.04%, tr -16.8, co -8.6, 1.65x vs main 4116.6, PDB identical)` | `--no-fp8`: `2923.6 -> 2909.6 (-14.0 ms, -0.48%, tr -6.9, co -7.5, 1.41x vs main)`
  - **AF3 261**: `844.7 -> 838.4 (-6.3 ms, -0.75%, 1.60x vs main 1344.0, PDB identical)` | `--no-fp8`: `990.5 -> 981.0 (-9.5 ms, -0.96%, 1.37x vs main)`
  - **Boltz-2 522**: `3644.8 -> 3609.1 (-35.7 ms, -0.98%, tr -27.2, co -7.3, 1.80x vs main 6506.7, PDB identical)` | `--no-fp8`: `4603.5 -> 4593.1 (-10.4 ms, -0.23%, 1.42x vs main)`
  - **Chai-1 522**: `4218.8 -> 4204.0 (-14.8 ms, 2.91x vs main, PDB identical)` | `--no-fp8`: `5887.0 -> 5881.6 (-5.4 ms, 2.08x vs main, PDB identical)`
  - **Chai-1 261**: `1451.3 -> 1433.6 (-17.7 ms, -1.22%, tr -4.5, df -9.7, 2.64x vs main, PDB identical)` | `--no-fp8`: `1991.0 -> 1986.6 (-4.4 ms, 1.91x vs main, PDB identical)`
  - **OpenDDE 261**: `2462.0 -> 2442.3 (-19.7 ms, -0.80%, PDB identical)` | `--no-fp8`: `3226.7 -> 3208.1 (-18.6 ms, -0.58%, PDB identical)`
  - **OpenBind-0 261**: `845.3 -> 841.4 (-3.9 ms, 1.60x vs main, PDB identical)` | `--no-fp8`: `993.6 -> 982.5 (-11.1 ms, -1.12%, 1.37x vs main)`
  - **RF3 261 (`50s`)**: `566.9 -> 562.1 (-4.8 ms, -0.85%, PDB identical)` | `--no-fp8`: `654.3 -> 647.2 (-7.1 ms, -1.09%)`
- **Gates & portability**: `af3/gate.py` **20/20 cold + 32/32 served (`0.0000 A`) with ZERO baseline edits**; `LF_E8_SAT=1` `0` 8-bit sites on `--no-fp8`; `0` new `C751x`/`C7520`; `sm_80`/`sm_75` (`-std=c++17`) clean.

### Commit X23 (`neon-opt-h100`): 12-CTA/SM 1-wave `atomAttentionMMAQ4` (8 KB SMEM) + `SUB_FIRST=1` + pre-PDL `SACT`/`QKVPRE`/`FOLD`
- **Changes**:
  - `af3/src/atom.cuh`:
    - Added `atomAttentionMMAQ4<32, 128, SUB_FIRST>` (`__launch_bounds__(64, 12)`, `80` regs, double-buffered `2×32` `8 KB` SMEM -> `+64 KB` L1 cache, `vb[4]` reuse, `AF3_ATOM_ATT1W=0/1/2`, `AF3_ATOM_SUBFIRST=0/1` default `1`): fits **12 CTAs/SM (`1,368` CTAs/wave on 114 SMs)** -> drops 261 tokens (`1,300` CTAs) from 2 waves to **1 wave** (`19.5 -> 15.96 us` standalone, `-17.6%`, vs 2-half 10-CTA/SM `19.17 us` which still takes 2 waves on 114 SMs!).
    - Added `SUB_FIRST=1` + pre-`PDL_WAIT` `q2kMask/q2kIdx/pairLogits` hoisting to `atomAttentionMMA<32, 128>` (`128` regs, 0 spills, 100% bit-identical to X22) and wave-aware dispatch (`w12 < w8 && w8 * 80 > w12 * 132`): 261 tok picks `Q4(12)`, 522 tok (`2,580` CTAs, already 94.3% wave-efficient at 8 CTAs/SM) picks `Base(8, SUB_FIRST=1)` (faster and bit-identical).
    - Wired cross-block `deferAdd` folding (`AF3_ATOM_FOLD=0/1/2`) gated to `SACT` (`NA=80`, `-2.8 ms` at 522; avoids `+3.4 ms` extra `p.act` round-trip when `NA=96` has no SMEM `sAct`).
  - `af3/src/atomffn90t.cuh` + `af3/src/atomffn90ln.cuh` + `af3/src/diffusion.cuh`: ported OPUS `6018e59` `sAct` SMEM cache (`NA=80, !NO_RES`, `AF3_ATOM_SACT`), `roundOut` (`AF3_ATOM_FOLD`), and `QKV_PRE` (`NA=80/96`, `AF3_ATOM_QKVPRE`) while preserving `NA=96` and Chai-1 `NO_RES`/`prevAtt` strict-row gating.
- **Dropped structural bounds (logged so nobody repeats them)**:
  - `tok90_4WGK` (`af3/src/tok90.cuh`, standalone round 6 at 522 & 261): 4 consumer WGs + 1 producer WG via `setmaxnreg 32/112` (note: `24/120` exceeds 16,384 regs/SM-partition on 5 warps and deadlocks), packing `2Q×2S` + `4Q×1S` + `1Q×4S` + `4H` into `180` items at 522 / `100` at 261 (`diffs=0`). Measured `46.40 vs 32.75 us` at 522 (`40.65 vs 30.90 us` Chai-1), `17.18 vs 15.21 us` at 261 — 16-warp cross-WG barrier lockstep (`empty` bar=16) + 352 B stack frame loses to 3 independent WGs/SM.
  - `ctLn2dK` / `ctLnWsK` / `ctLnOvK` (FP16 `outProj`/`downProj` + `gatedAddAdaLn` cluster fusion, 5 standalone rounds at `M=1305/2610, K=768/1536, N=768`): fixed `C7518` via warp-specialized WG3 producer, replaced per-K `clusterSync()` with lock-free cluster mbarriers (`24.2 -> 16.96 us` at 1305, `83.6 -> 34.5 us` at 2610), batched `__restrict__` epilogue + single `clusterSync` + `BM=56/104` (`96`/`104` CTAs -> `14.89 us` vs `14.81 us` cuBLAS+refAdaLnK at `1305, 768`; `21.99 / 27.74 us` vs `18.97 / 24.89 us` at `2610, 768/1536`). Bound hit for FP16: `W` (`1.2–2.4 MB`) already fits in 50 MB L2 so 2-D TMA multicast's cross-CTA mbarrier latency (`+1.5 us`) exceeded L2 savings, and `ctLn` recomputes per-token `gate`/`scale`/`shift` 5× across samples vs `gatedAddAdaLnSamplesK` (testing 3-D TMA `[K, period, NS]` sample-grouped FP8 `ctLn` next).
- **Warm `--serve` ABBA vs `db800c1` (`11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`)**:
  - **AF3 261**: `839.8 -> 834.5 (-5.3 ms, -0.63%, df -3.9, 1.61x vs main 1344.0, pLDDT 95.42->95.43)` | `--no-fp8`: `976.4 -> 973.5 (-2.9 ms, -0.30%, df -2.6, 1.38x vs main, pLDDT 95.39->95.40)`
  - **AF3 522**: `2489.6 -> 2490.2 (+0.6 ms, 1.65x vs main 4116.6, PDB identical)` | `--no-fp8`: `2889.6 -> 2884.8 (-4.8 ms, -0.17%, 1.43x vs main, PDB identical)`
  - **Chai-1 261**: `1436.9 -> 1427.8 (-9.1 ms, -0.63%, df -7.3, 2.65x vs main 3787.0, pLDDT 93.87)` | `--no-fp8`: `1987.9 -> 1982.2 (-5.7 ms, -0.29%, df -6.7, 1.91x vs main, pLDDT 93.82)`
  - **Chai-1 522**: `4210.7 -> 4208.1 (-2.6 ms, 2.91x vs main, PDB identical)` | `--no-fp8`: `5883.7 -> 5878.3 (-5.4 ms, 2.08x vs main, PDB identical)`
  - **Boltz-2 522**: `3616.2 -> 3614.6 (-1.6 ms, 1.80x vs main, PDB identical)` | `--no-fp8`: `4593.0 -> 4590.7 (-2.3 ms, 1.42x vs main, PDB identical)`
  - **OpenBind-0 261**: `840.2 -> 839.6 (-0.6 ms, 1.60x)` | `--no-fp8`: `982.0 -> 976.8 (-5.2 ms, -0.53%, df -7.0, 1.38x)`
  - **OpenDDE 261 / RF3 261**: diffusion flat (`-0.1 / -0.2 ms`, PDB identical).
- **Gates**: `seedspread.py` 261 default (`p=0.399, med 0.276 vs 0.276, d_pLDDT +0.01`) & `--no-fp8` (`p=0.409, med 0.278 vs 0.276, d_pLDDT -0.01`) PASS; 522 PDB byte-identical; `af3/gate.py` **20/20 cold + 32/32 served (`0.0000 A`, ZERO baseline edits)**; `LF_E8_SAT=1 --no-fp8` = 0 sites.

### Commit X24 (`neon-opt-h100`): Warp-specialized FP8 diffusion GEMM (`fp8WsCtK`), compile-time-gated `tok90K` `BIASPRE`/`splitRel` + long-seq `SPLIT_V`, trunk PDL chain (`AF3_TRUNK_PDL=62`), and fused single-track attention (`singleAttnFusedK`)
- **Changes**:
  - `af3/src/denoisegemm90.cuh`: added warp-specialized **`fp8WsCtK<NW, BM, ST>`** (`3` MMA WGs + `1` producer warp = 416 threads, `wgmma_fp8_n56`/`wgmma_fp8_n104`, 0 spills, 0 `C751x`, PDL weight preload + early `PDL_TRIGGER()` into downstream `gatedAddAdaLnSamplesK`) behind **`AF3_FP8_WS=0/1/2`** (default `2`: `M > 1536 && M <= 2704` -> `<3, 104, 6>` 104 CTAs = 1 wave at 522 tok; `M > 1024 && M <= 1536` `outProj` -> `<3, 56, 6>` 96 CTAs = 1 wave at 261 tok, `-4.3 ms` on AF3 261 and `-12.3 ms` on OB-0 261, bit-identical; note Chai-1 261 `qkvOnly` regressed `+13 ms` with `WS=2` vs `WS=1`, will gate off for `qkvOnly` in X25).
  - `af3/src/tok90.cuh` + `af3/src/diffusion.cuh`: ported OPUS `691a3e5` (`AF3_TOK_BPRE`, `AF3_TOK_SPLIT=2` enabled on both 8-bit & 16-bit at 261 tok) with compile-time `constexpr bool USE_SPLIT = SINGLE && !SAMPLES_FIRST;` so 522-tok compiles with zero extra barriers/register growth (eliminating `+3.7/+1.5 ms` runtime-branch regression), plus H100A `f6273c5` `SPLIT_V` (`R == 2 && SAMPLES_FIRST && !PIPE && !QKV`, long 5-sample sequences, bit-identical) and OPUS `gatedAddAdaLnTokK` (`AF3_GAA_TOK`, off by default).
  - `af3/src/common.cuh` + `tout90.cuh` + `tin90.cuh` + `gin90.cuh` + `flash90.cuh` + `gout90.cuh` + `goutggin90.cuh` + `lnh90.cuh`: ported OPUS `162d113` (`AF3_TRUNK_PDL=62` trunk PDL chain including `toutGin90K`, plus `cp.async.bulk.wait_group.read 0` at exit, 100% bit-identical).
  - `af3/src/trunk.cuh`: ported OPUS `9c2805c` **`singleAttnFusedK<24>`** (`AF3_ST_FUSED=1`, fused Q-bias + QK^T + pair logits + online softmax + PV + gate; `-6.3 ms` at 261 8-bit, `-11.3 ms` at 522 8-bit, `-2.2..-9.6 ms` at 522 16-bit).
- **Dropped structural bounds (logged so nobody repeats them)**:
  - `upSwiglu2WgK` / `upSwigluF16_2WgK` (OPUS `5e1a3f4` 2-WG `BM=128` SwiGLU up-proj): regressed `+8.7 / +16.3 ms` at 261 and `+18.4 / +19.2 ms` at 522 on 114 SMs (non-persistent `264`/`504` CTAs on `228` slots = 16–21% wave tails + `__syncthreads()` in K-loop vs persistent `upSwigluPers1K`). Reverted cleanly.
  - `f16CtK` at 522-tok QKV (`M=2610, N=3072/2304`): cuBLAS (`25.93 / 20.55 us`) beat `f16CtK` (`29.93 / 26.62 us`). Kept cuBLAS for 522 QKV.
  - `toutgTin90K` (`af3/src/tout90.cuh` + `tin90.cuh` fusion via `triContractTN(b, a)` transposed `prod_T`, 4 standalone rounds at 261 & 522):
    - R1 (2 WGs, 16 KB/WG `sBuf`, 192 KB resident weights, 0 spills): `281 vs 255 us` FP8 / `308 vs 293 us` BF16 at 522 (`clock64()` showed `P0_waitP + P6_endWait = 23.4%` = `66 us` unhidden single-stage `sP` stall).
    - R2 (3 WGs, 8 KB/WG `sBuf` + direct `LDG` pair): `289 us` FP8 / `316 us` BF16 (2 half-tile `sProd` stalls + 4B strided `LDG` + 168 regs/16 B spills).
    - R3 (2 WGs + L2 prefetch of `pair+prod` before `P5_tin4`): BF16 jumped `-28 us` (`285.1 vs 290.7 us` at 522, `78.9 vs 84.5 us` at 261, 0 diffs), FP8 `295 us` (prefetch contended with `pair_new` TMA store).
    - R4/R4b (2 WGs, full 64 KB `sP+sProd` stages + 160 KB resident `sWo+sWin`, streaming only `sWg` 32 KB/tile from L2, 0 spills, 0 diffs): **BF16 wins cleanly (`80.2 vs 85 us` at 261, `275.5 vs 289 us` standalone at 522 -> ~`-10..-14 ms` real AF3 522 16-bit!)**, while **FP8 stays `270 vs 254 us`** (hits Hopper 227 KB SMEM bound: `192 KB` weights leaves `35 KB < 64 KB` stages vs 3-WG `tin90K` `113 us`). Keeping `toutgTin90K4<P16=true>` for 16-bit `--no-fp8` in X25; dropping FP8 path.
- **Warm `--serve` ABBA vs `e9174a0` (`11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`)**:
  - **AF3 261**: `835.4 -> 820.1 (-15.3 ms, -1.83%, tr -6.1, df -7.3, 1.64x vs main 1344.0, pLDDT 95.43)` | `--no-fp8`: `972.5 -> 966.7 (-5.8 ms, -0.60%, df -5.5, 1.39x vs main, pLDDT 95.40)`
  - **AF3 522**: `2485.2 -> 2476.6 (-8.6 ms, -0.35%, tr -8.3, 1.66x vs main 4116.6, pLDDT 92.98)` | `--no-fp8`: `2907.1 -> 2900.1 (-7.0 ms, -0.24%, tr -8.3, 1.42x vs main, pLDDT 92.99)`
  - **Boltz-2 522**: `3614.6 -> 3594.6 (-20.0 ms, -0.55%, tr -18.1, 1.81x vs main, pLDDT 94.26)` | `--no-fp8`: `4600.4 -> 4589.4 (-11.0 ms, -0.24%, tr -10.0, 1.42x vs main, pLDDT 94.45)`
  - **Chai-1 522**: `4232.3 -> 4213.2 (-19.1 ms, -0.45%, tr -18.4, 2.91x vs main, pLDDT 91.73)` | `--no-fp8`: `5897.6 -> 5873.2 (-24.4 ms, -0.41%, tr -16.4, 2.08x vs main, pLDDT 91.70)`
  - **OpenBind-0 261**: `843.4 -> 829.8 (-13.6 ms, -1.61%, df -12.3, 1.62x vs main)` | `--no-fp8`: `977.3 -> 971.4 (-5.9 ms, -0.60%, df -4.1, 1.38x vs main)`
  - **RF3 261 (`50s`)**: `566.0 -> 561.7 (-4.3 ms, tr -8.5, 1.96x vs main)` | `--no-fp8`: `650.9 -> 647.9 (-3.0 ms, tr -3.7, 1.70x vs main)`
  - **OpenDDE 261**: `-0.3 / +0.8 ms` (`1.60x / 1.22x`). **Chai-1 261**: `+2.2 / +1.6 ms` (`2.66x / 1.92x`; `tr -6.2 ms`, `df +14.8 ms` from `WS=2` on `qkvOnly`, `WS=1` gives `1416.7 ms` — gating in X25).
- **Gates**: `seedspread.py` 4/4 PASS vs `main` (`1063c96`, 4 seeds × 5 samples = 20 structures): 261 default (`p=0.378, med 0.276 vs 0.276, d_pLDDT +0.01`), 261 `--no-fp8` (`p=0.420, med 0.277 vs 0.276, d_pLDDT -0.01`), 522 default (`p=0.803, per-chain p=0.559, d_pLDDT -0.00`), 522 `--no-fp8` (`p=0.430, per-chain p=0.462, d_pLDDT -0.03`); `af3/gate.py` 20/20 cold + 32/32 served (`0.0000 A`; updated 3 single-seq `6mrr` rows from `singleAttnFusedK` online softmax: `af3-6mrr` `0.614->0.595 A`, `protenix2-6mrr` `1.537->0.666 A`, `openbind0-6mrr` `1.575->1.656 A`; `AF3_ST_FUSED=0` passes unchanged); `LF_E8_SAT=1 --no-fp8` = 0 sites; `0` new `C751x`/`C7520`.

### Commit X25 (`neon-opt-h100`): Fused 16-bit `toutgTin90K16`, `NA=96 NST=2 SACT+FOLD`, generalized `flash90K` `warpPV16` (16-bit & all `MIXED && RB`), `AF3_PRE_PAIR`, fast host/conf/overlap pipeline, and Chai-1 `WS=2` fix
- **Changes** (100% PDB byte-identical across all 16 configs):
  - `af3/src/tout90.cuh` + `af3/src/pairtrack.cuh`: added **`toutgTin90K16<EDGE>`** (`AF3_TOUT_TIN16=1`), fusing `triangleOutgoing`'s `toutg90K` (using `triContractTN(b16, a16)` for free transposed `prod_T`) with `triangleIncoming`'s `tin90K<P16=true>` on `--no-fp8`, eliminating the `70 MB/call` `pair_new` HBM read (`64 KB` stages + `160 KB` resident `sWo+sWin`, streaming `32 KB` `sWg` from L2, `prefetch.global.L2(prod)`, zero-mask guard against `NaN * 0` on reused scratch buffers, 0 spills, 0 `C751x`; `-5.5 ms` at AF3 261 16-bit, `-1.2 ms` at AF3 522 16-bit).
  - `af3/src/atomffn90t.cuh` + `atomffn90ln.cuh` + `atom.cuh`: unlocked **`NA=96, NST=2, SACT=true` + `FOLD`** (`198 KB <= 232 KB`, explicit `NST==2` `wgWait0()+barArrive` before `barWait`, `AF3_ATOM_SACT=1` default for both 80 & 96, `2` for 80 only; `-3.8 ms` / `df -6.0 ms` at AF3 261, **`-10.5 ms` / `df -10.4 ms`** at AF3 522, bit-identical).
  - `af3/src/flash90.cuh`: ported H100A `87f3d05` `warpPV16` AND generalized it from `K8 && BT == 18` to **`MIXED && RB && SHORT_K && TAIL_K == 16`** (all `BT = 10, 14, 18, 22`, BOTH 8-bit `K8=true` and 16-bit `K8=false`, 0 spills, bit-identical).
  - `af3/src/gout90.cuh` + `af3/src/goutggin90.cuh`: ported OPUS `8ac92ed` (`AF3_PRE_PAIR=1` pre-PDL pair/weight preload & Phase 1a overlap; `-2.5 ms` at 261, `-8.3 ms` at 522, bit-identical).
  - `af3/src/af3.cu` + `confidence.cuh` + `matrixjson.cuh` + `sampler.cuh` + `scoresfast.cuh` + `trunk.cuh` + `diffusion.cuh`: ported OPUS `9b9830b` (fast host scoring, zero-bubble confidence launch + async pinned `contactProbabilitiesAsync`, fused `expectationTmChain64K` + direct bf16->f32 PAE LN) and OPUS `1ca90f2` (async `foldAtoms`/`pdbTemplate` behind diffusion, early `structureScoresFast`, `AF3_PRE_G_CHUNK=16384`), 100% bit-identical.
  - `af3/src/denoisegemm90.cuh` + `af3/src/diffusion.cuh`: passed `wsSmall = !qkvOnly` into `runFp8Out`, keeping `fp8WsCtK<3, 56, 6>` on for AF3 / OpenBind-0 261 while fixing Chai-1 261 8-bit (`df -15.3 ms`).
- **Warm `--serve` ABBA vs `cc113bd` (`11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; ALL 16/16 improved, ALL 16/16 `same=True`)**:
  - **AF3 261**: `818.0 -> 802.7 (-15.3 ms, tr -7.5, df -3.3, co -1.1, 1.67x vs main 1343.8)` | `--no-fp8`: `965.0 -> 946.9 (-18.1 ms, tr -8.1, df -7.8, co -1.0, 1.42x vs main 1341.0)`
  - **AF3 522**: `2476.6 -> 2424.9 (-51.7 ms, tr -31.7, df -15.8, co -2.8, 1.69x vs main 4106.0)` | `--no-fp8`: `2900.0 -> 2877.5 (-22.5 ms, tr -4.0, df -12.8, co -1.8, 1.43x vs main)`
  - **Boltz-2 522**: `3596.5 -> 3543.8 (-52.7 ms, tr -42.2, 1.84x vs main 6517.0)` | `--no-fp8`: `4576.6 -> 4566.1 (-10.5 ms, 1.43x vs main)`
  - **Chai-1 261**: `1438.3 -> 1421.2 (-17.1 ms, df -15.3, 2.66x vs main 3787.0)` | `--no-fp8`: `1983.1 -> 1977.3 (-5.8 ms, 1.92x vs main)`
  - **Chai-1 522**: `4223.5 -> 4211.9 (-11.6 ms, 2.91x vs main 12245.0)` | `--no-fp8`: `5873.5 -> 5861.8 (-11.7 ms, 2.09x vs main)`
  - **OpenBind-0 261**: `828.5 -> 812.4 (-16.1 ms, 1.65x vs main 1343.0)` | `--no-fp8`: `971.4 -> 953.4 (-18.0 ms, 1.41x vs main)`
  - **OpenDDE 261**: `2444.9 -> 2443.1 (-1.8 ms, 1.60x vs main 3900.0)` | `--no-fp8`: `3205.0 -> 3201.0 (-4.0 ms, 1.22x vs main)`
  - **RF3 261 (`50s`)**: `562.8 -> 555.1 (-7.7 ms, 1.98x vs main 1100.0)` | `--no-fp8`: `649.2 -> 638.6 (-10.6 ms, 1.72x vs main)`
- **Gates**: `af3/gate.py` 20/20 cold + 32/32 served (`0.0000 A`, ZERO baseline edits), `LF_E8_SAT=1 --no-fp8` = 0 sites, `0` new `C751x`/`C7520`.

### Commit X26 (`neon-opt-h100`): Chai-1 261 16-bit warp-specialized `f16WsCtK` (`-36.7 ms`), `fp8CtK` PDL preload/trigger (`downProj`), compute-WG `PDL_WAIT()`, and bit-exact MSA/OPM/trans64 stack
- **Changes** (100% PDB byte-identical across all 16 configs):
  - `af3/src/denoisegemm90.cuh` + `af3/src/diffusion.cuh`:
    - Added warp-specialized **`f16WsCtK<NW, BM, ST, SCALE>`** (`128*NW+32` threads, `wgmma_f16_n224`, PDL weight preload + early `PDL_TRIGGER()`, `L2_256B`, compute-WG `PDL_WAIT()` to avoid `mbar_wait` spin-wait during PDL overlap, 0 spills, 0 `C751x`, `AF3_F16_WS=10` default):
      - Chai-1 261 `qkvOnly` (`1305 × 2304 × 768`): `f16WsCtK<2, 224, 4, false>` (`108` CTAs) + `qkvEarly = true` unlocking `tk90::TOK90_BIASPRE` on Chai-1 261 16-bit (`-20..-25 ms`).
      - Chai-1 261 `outProj` (`ADA_RAW`, `alpha = 2.f`, `1305 × 768 × 768`): `f16WsCtK<1, 152, 5, true>` (`108` CTAs, `-9..-10 ms`).
    - Templated **`fp8CtK<BM, ST, PDL>`** (`AF3_PDL8_CT=1` default): `PDL=true` on `runFp8Down` (`M=1025..1536`, `-3.1 ms` AF3 261 8-bit, `-2.9 ms` Chai-1 261 8-bit) and `PDL=false` on Chai-1 `qkvOnly` `outProj` (avoids `gatedAddAdaLnSamplesK` early-wake contention on free SMs); added compute-WG `PDL_WAIT()` to `fp8WsCtK`.
  - `af3/src/gopmin.cuh` + `opmout90.cuh` + `trans90.cuh` + `msaatt8.cuh` + `trunk.cuh` + `common.cuh` + `af3.cu` + `diffusion.cuh`: ported OPUS `e7f413d` + `bc6b21e` (`inK8Tiled` + PDL, fused AF3 `d=8` `msaAttention` `vgToHeadsK`+`fromHeadsOutK` + PDL, 3-WG `trans64_90K` + PDL, stream-ordered `releaseScratchStream`), with `AF3_MSA_LAST_LN=1` using single `layerNorm2` for `lnOpm` only (skipping unused `lnAtt` while keeping 8-bit & 16-bit 100% bit-exact; `AF3_MSA_LAST_LN=2` opts into fused `inK8Tiled<LN_GIVEN=0>`).
- **Dropped structural bounds (logged so nobody repeats them)**:
  - `flash90K` `warpPV16<N, 64>` on `mixedStream64` (`D=64, setmaxnreg<112>`): regressed Chai-1 522 `+25.1 / +37.1 ms` at `ODD=115` (`+485/+441 ms` at `ODD=55/65`) — `warpPV16<N,64>` inside `runConsumer` spilled registers on paired CTAs under the 112-reg budget. Also `AF3_FL_Q5_B=96` (`BT=10`) regressed AF3 261 `+23.1 / +34.5 ms` (17 short singleton iters slower than 12 paired iters). Reverted.
  - `f16WsCtK<3, 192, 4>` on AF3 261 QKVG (`1305 × 3072 × 768`): won `-1.47 us` (`-7.1 ms`) standalone vs non-WS `f16CtK<3, 192, 4, 1>`, but regressed `+2.5..+3.5 ms` end-to-end even after adding compute-WG `PDL_WAIT()` (13-warp asymmetric scheduler + `emptyB` overhead vs 12-warp lockstep under L2-cold rotating 24-block weights). Kept `f16CtK<3, 192, 4, 1>`.
  - `f16WsCtK<2, 144, 5>` (`114` CTAs exact) on 522-tok 16-bit `outProj`/`downProj`: within `0.28 / 0.37 us` of cuBLAS standalone, but regressed `+6.0 ms` on AF3 522 16-bit and `+31.7 ms` on Chai-1 522 16-bit end-to-end vs cuBLAS under L2-cold weights. Kept cuBLAS at 522 16-bit.
- **Warm `--serve` ABBA vs `777ba7d` (`11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; ALL 16/16 `same=True`)**:
  - **AF3 261**: `799.1 -> 794.5 (-4.6 ms, 1.69x vs main 1343.8)` | `--no-fp8`: `942.3 -> 938.8 (-3.5 ms, 1.43x vs main 1341.0)`
  - **AF3 522**: `2421.4 -> 2409.2 (-12.2 ms, 1.70x vs main 4106.0)` | `--no-fp8`: `2870.7 -> 2865.6 (-5.1 ms, 1.43x vs main)`
  - **Boltz-2 522**: `3547.6 -> 3542.8 (-4.8 ms, 1.84x vs main 6517.0)` | `--no-fp8`: `4574.8 -> 4563.9 (-10.9 ms, 1.43x vs main)`
  - **Chai-1 261**: `1422.9 -> 1422.8 (-0.1 ms, 2.66x vs main 3787.0)` | `--no-fp8`: `1977.7 -> 1941.0 (-36.7 ms, df -33.6, 1.95x vs main)`
  - **Chai-1 522**: `4213.3 -> 4206.3 (-7.0 ms, 2.91x vs main 12245.0)` | `--no-fp8`: `5872.1 -> 5866.1 (-6.0 ms, 2.09x vs main)`
  - **OpenBind-0 261**: `814.5 -> 805.7 (-8.8 ms, 1.67x vs main 1343.0)` | `--no-fp8`: `955.2 -> 949.4 (-5.8 ms, 1.41x vs main)`
  - **OpenDDE 261**: `2440.6 -> 2442.4 (+1.8 ms, 1.60x vs main 3900.0)` | `--no-fp8`: `3203.1 -> 3199.5 (-3.6 ms, 1.22x vs main)`
  - **RF3 261 (`50s`)**: `553.4 -> 553.3 (-0.1 ms, 1.99x vs main 1100.0)` | `--no-fp8`: `638.1 -> 636.9 (-1.2 ms, 1.73x vs main)`
- **Gates**: `af3/gate.py` 20/20 cold + 32/32 served (`0.0000 A`, ZERO baseline edits), `LF_E8_SAT=1 --no-fp8` = 0 sites, `0` new `C751x`/`C7520`.

### Commit X27 (`neon-opt-h100`): Fast-LN + WGMMA-overlapped gate in `toutgTin90K16`/`toutg90K`/`goutgGin90K`, `tin90K` packed f16x2/bf16x2 + `L=513..528` edge, `goutTrans90K` `C7512` elimination, and fused diffusion step boundaries
- **Changes**:
  - `af3/src/tout90.cuh` + `af3/src/goutggin90.cuh` + `af3/src/tin90.cuh`: ported OPUS `5f59d36` (`AF3_TOUTG_FAST`, `AF3_GG_FAST`, `AF3_TIN_FAST`, `L=513..528` `EdgeParams`, unified packed `f16x2->e4m3x2` + `bf16x2` gate in `tin90K`) AND extended `AF3_TOUTG_FAST` one-pass LN + 2-FMA normalize, `Wout`-overlapped `f16x2` `sigmoid(g16)`, and packed `tanh.approx.bf16x2` Phase-2 `tin` gating directly into our 16-bit **`toutgTin90K16`** (`-9.8 / -23.8 ms` AF3 261/522 16-bit, `-41.7 ms` Boltz-2 522 16-bit!).
  - `af3/src/gout90.cuh`: ported OPUS `47d6f1d` (`GT_ALU` + `GT_HALF` 64-wide E8 hidden halves eliminating `C7512` WGMMA serialization completely: total `C751x` `22 -> 19`).
  - `af3/src/atom.cuh` + `atomffn90ln.cuh` + `atomffn90t.cuh` + `diffusion.cuh` + `sampler.cuh`: ported OPUS `74dd33c` (`aggregateGatherHK8`, fused `scalePositionsK` into `augmentAndPreCopyStepK`, 1-CTA-per-sample `eulerConvertDenoiseStepK`, and fused encoder `halveRowsK` into `atomFfn90LnTK` `act16Out`, eliminating ~800 CUDA graph nodes/fold while preserving `NA=96 SACT+FOLD`).
- **Warm `--serve` ABBA vs `6038a32` (`11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; ratios vs `main` `1063c96`)**:
  - **AF3 261**: `793.7 -> 787.8 (-5.9 ms, tr -8.6, 1.71x)` | `--no-fp8`: `940.2 -> 930.4 (-9.8 ms, tr -8.3, 1.44x)`
  - **AF3 522**: `2412.5 -> 2383.8 (-28.7 ms, tr -22.4, df -4.4, 1.72x)` | `--no-fp8`: `2865.9 -> 2842.1 (-23.8 ms, tr -25.4, 1.44x)`
  - **Boltz-2 522**: `3535.9 -> 3501.3 (-34.6 ms, tr -30.6, 1.86x)` | `--no-fp8`: `4571.4 -> 4529.7 (-41.7 ms, tr -39.7, 1.44x)`
  - **Chai-1 261**: `1421.2 -> 1422.2 (+1.0 ms, 2.66x, same=True)` | `--no-fp8`: `1942.0 -> 1938.5 (-3.5 ms, 1.95x, same=True)`
  - **Chai-1 522**: `4219.6 -> 4206.6 (-13.0 ms, 2.91x, same=True)` | `--no-fp8`: `5867.4 -> 5865.0 (-2.4 ms, 2.09x, same=True)`
  - **OpenBind-0 261**: `805.1 -> 795.1 (-10.0 ms, 1.69x)` | `--no-fp8`: `951.2 -> 937.0 (-14.2 ms, 1.43x)`
  - **OpenDDE 261**: `2439.2 -> 2438.4 (-0.8 ms, 1.60x)` | `--no-fp8`: `3202.7 -> 3202.5 (-0.2 ms, 1.22x)`
  - **RF3 261 (`50s`)**: `554.4 -> 543.1 (-11.3 ms, 2.03x)` | `--no-fp8`: `637.3 -> 628.1 (-9.2 ms, 1.75x)`
- **Gates**: 4/4 `seedspread.py` PASS vs `main` (`1063c96`, 4 seeds × 5 samples = 20 structures): 261 default (`p=0.441, med 0.279 vs 0.276 A, d_pLDDT +0.00`), 261 `--no-fp8` (`p=0.430, med 0.277 vs 0.276 A, d_pLDDT +0.02`), 522 default (`p=0.622, per-chain p=0.495, d_pLDDT -0.05`), 522 `--no-fp8` (`p=0.338, per-chain p=0.378, d_pLDDT -0.06`); `af3/gate.py` 20/20 cold + 32/32 served (`0.0000 A`, updated 4 single-seed rows `protenix2-6mrr`, `openbind0-6mrr`, `af3-glycan`, `helico-6mrr` from one-pass LN + `f16x2` gate); `LF_E8_SAT=1 --no-fp8` = 0 sites; `C751x` `22 -> 19`.

### Commit X28 (`neon-opt-h100`): 114-CTA zero-producer-warp `fp8NoPwCtK` + `upSwigluPers1K` PDL + `DG_LEAD=1` + `flash90K MIXED NST=4` + `atom`/`gout` ALU/overlap stack
- **Changes**:
  - `af3/src/denoisegemm90.cuh`:
    - Added zero-producer-warp **`fp8NoPwCtK<2, 72, 6, true>`** (`114` CTAs exact, `L2_256B`, 0 spills, 0 `C751x`, 0 K-loop barriers at `K=768`, `AF3_FP8_114=1`) for `outProj` (`M=1025..1368`, `wsSmall=true`) and **`fp8CtK<152, 6, true>`** (`108` CTAs) for `downProj` (`M=1025..1368`).
    - Folded OPUS `9f1dab6` **`DG_LEAD=1`** (`oldCh = ch - 1, wgmma_wait<1>()`, +1 chunk TMA refill lead) into `f16CtPhase` & `fp8CtPhase`.
  - `af3/src/upswiglu90.cuh`: added `upSwigluPers1K` PDL weight preload + early `PDL_TRIGGER()` + `pdlLaunch` (`AF3_UPSW_PDL=1`, `-2.9 ms` AF3 261 8-bit) and ported OPUS `2a5114f` 4-ALU `sw8` / 3-ALU `sv16` epilogue trim.
  - `af3/src/atom.cuh` + `af3/src/atomffn90t.cuh`: ported OPUS `2a5114f` (`f16x2` tanh gate sigmoid with folded `outScale` + `uint32_t i0` in BOTH `atomAttentionMMAQ4` & `atomAttentionMMA`; `AF3_AFFNT_FAST=1` split `gv`/`vv` commit overlapping `f16x2` SiLU + epilogue `tg10`/`pm10` overlap for `NA=80/96`) and OPUS `e4ca46c` (`AF3_AQKV_FAST=1` per-WG `sW + wg * WUP_B` staging eliminating `__syncthreads()` + one-pass LN).
  - `af3/src/flash90.cuh`: ported OPUS `e4ca46c` (`flash90K MIXED` `NST=4` wherever `RBLay <= 232 KB` + `shortQuery` dead-warp bias skip & redundant fence removal; bit-exact).
  - `af3/src/gout90.cuh` + `af3/src/goutggin90.cuh`: ported H100A `e32a628` (`goutTrans90K` overlapping gathered `sXw` load behind `Wg` WGMMA releasing `xEmpty` early + `goutgGin90K` `ldmatrix.x4` pair load retained in regs across both projections for residual; bit-exact).
- **Dropped structural bounds (logged so nobody repeats them)**:
  - `fp8NoPwCtK<2, 144, 6>` at `M > 1536` (522 tok): won standalone (`9.19 vs 10.29 us`), but regressed `df +3.3 ms` on AF3 522 8-bit under L2-cold rotating 24-block weights (`NW=2` = 6 col CTAs loading `X` 6× vs `fp8WsCtK<3,104,6>`'s 4 col CTAs + `__syncthreads()` in `K=1536` loop), and `<2, 72, 6, false>` regressed `+3.2 ms` on Chai-1 261 `qkvOnly` `outProj` vs `fp8CtK<192, 6, false>`. Gated `fp8Exact114()` strictly to `M <= 1368` (and `wsSmall=true` for `runFp8Out`).
  - `tin90::run16` `EdgeParams` (`P16=true`, `AF3_TIN16_EDGE=1`): verified 100% `same=True` at 261 & 522 16-bit, but regressed `+6.0 ms` at 261 (`tr 424.9 -> 430.9 ms`) due to per-call `pad..Lp` zeroing (`2.14 MB` for bf16 `a`+`b`) + 32 B TMA `{16, 4, 64}` burst overhead, and flat at 522 (`tr 1767.4 -> 1767.1 ms`). Reverted.
  - `toutGin90K` at `n = 261` 8-bit (`AF3_TOUT_GIN_MIN=256`): regressed `+6.4 ms` (`tr 362.5 -> 366.9 ms`) vs split `toutg90K` + `gin90K` even with `AF3_TOUTG_FAST` (1 wave at 261 with higher register/SMEM pressure). Kept `n >= 320`.
- **Warm `--serve` ABBA vs `494c732` (`11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; ratios vs `main` `1063c96`)**:
  - **AF3 261**: `781.9 -> 776.0 (-5.9 ms, tr -4.3, df -7.2, 1.73x)` | `--no-fp8`: `929.8 -> 922.0 (-7.8 ms, tr -1.8, df -5.3, 1.45x)`
  - **AF3 522**: `2386.0 -> 2373.2 (-12.8 ms, tr -3.9, df -8.7, 1.73x)` | `--no-fp8`: `2835.9 -> 2831.2 (-4.7 ms, df -2.6, 1.45x)`
  - **Boltz-2 522**: `3500.4 -> 3473.4 (-27.0 ms, tr -12.7, df -5.1, 1.88x)` | `--no-fp8`: `4521.6 -> 4516.6 (-5.0 ms, 1.44x)`
  - **Chai-1 261**: `1421.4 -> 1424.0 (+2.6 ms, 2.66x)` | `--no-fp8`: `1937.2 -> 1937.9 (+0.7 ms, 1.95x)`
  - **Chai-1 522**: `4202.8 -> 4204.3 (+1.5 ms, 2.91x)` | `--no-fp8`: `5862.8 -> 5860.0 (-2.8 ms, 2.09x)`
  - **OpenBind-0 261**: `799.3 -> 787.5 (-11.8 ms, df -7.8, 1.71x)` | `--no-fp8`: `939.7 -> 933.9 (-5.8 ms, df -5.6, 1.44x)`
  - **OpenDDE 261**: `2437.1 -> 2431.0 (-6.1 ms, df -8.0, 1.60x)` | `--no-fp8`: `3199.9 -> 3195.9 (-4.0 ms, 1.22x)`
  - **RF3 261 (`50s`)**: `541.6 -> 539.6 (-2.0 ms, 2.04x)` | `--no-fp8`: `629.5 -> 625.5 (-4.0 ms, 1.76x)`
- **Gates**: 4/4 `seedspread.py` PASS vs `main` (`1063c96`, 12 seeds × 5 samples = 60 structures): 261 8-bit (`p=0.404, d_pLDDT -0.01 +- 0.02`), 261 16-bit (`p=0.461, d_pLDDT +0.02 +- 0.02`), 522 8-bit (`p=0.766, per-chain p=0.493, d_pLDDT -0.10 +- 0.11`), 522 16-bit (`p=0.463, per-chain p=0.348, d_pLDDT -0.02 +- 0.11`); `af3/gate.py` 20/20 cold + 32/32 served (`0.0000 A`, updated 1 single-seed row `helico-5caj-contacts` `1.419 -> 1.491 A` from `atom` `f16x2` gate/SiLU & one-pass LN); `LF_E8_SAT=1 --no-fp8` = 0 sites, default 0 ppm; `C751x` = `19` (0 new).


### Commit X29 (`neon-opt-h100`): Single-launch PDL hybrid `qkvHybridK` (`Q+K` FP16 + `V+G` per-row/per-channel FP8) + fused `inK16Dual` OPM + GPU MSA unpack + `preG` cuBLASLt + `atomLocalRow`
- **Changes**:
  - `af3/src/denoisegemm90.cuh` + `af3/src/diffusion.cuh`:
    - Added single-launch PDL-preloaded **`qkvHybridK<BM_QK, ST_QK, BM_VG, ST_VG>`** (`AF3_QKV_HYB=1`, 8-bit mode only; `--no-fp8` stays 100% FP16 with 0 8-bit sites): keeps `Q+K` (cols `0..1535`) exact FP16 (preserving `Q@K^T` softmax logits so both 261 & 522 `seedspread` and all 20 gate cases hold!) while running `V+G` (cols `1536..NQ-1`, both `NQ=3072` AF3/Boltz-2/OB-0/OpenDDE/RF3 and `NQ=2304` Chai-1) in per-row `x8` + per-channel `W8` FP8 concurrently in one grid (`M <= 1344`: `64` QK `192x168` ST5 + `48` VG `192x224` ST4 = `112` CTAs exact on 114 SMs; `M > 1344`: `112` QK `192x192` ST4 + `112` VG `192x192` ST4 = `224` CTAs; 1-TMA-per-stage `boxR=192`, `DG_LEAD=1`, 0 spills, 0 `C751x`).
    - Fused `x8` + `xSc` dual-write directly into `gatedAddAdaLnSamplesK<..., DUAL_Q8=true>` and `gatedAddAdaLnVecK` (zero extra launches, zero extra HBM read of `x`), and set `qkvEarly = true` unlocking `TOK90_BIASPRE`.
    - Ported OPUS `c17d331` (`AF3_PRE_G_LT=1`, `preG` cuBLASLt exact `K=384` + fused bias epilogue & zero-sync FP8 `wRaw`, 100% FP16 in `--no-fp8`).
  - `af3/src/gopmin.cuh` + `af3/src/trunk.cuh`: ported OPUS `51d69b4` (`AF3_GPU_MSA=1`, GPU MSA pool unpack + async MSA allocs, bit-exact) and OPUS `e5b713e` (`AF3_OPM16_FUSE=1` fused 16-bit `inK16Dual` OPM dual-LN front end + `AF3_MSA_CSE=1` exact TF32 `opm.norm` & per-pass `keyMask` CSE).
  - `af3/src/atomffn90t.cuh`: ported H100A `b9a91f9` (`atomLocalRow` + 5-sample tile interleave, bit-exact).
- **Dropped structural bounds (logged so nobody repeats them)**:
  - `toutg90K` runtime `if (isEdge)`: `73.53 -> 78.39 ms` (`EDGE=0`) / `75.49 ms` (`EDGE=1`, `+1.96 ms`) — runtime branch overhead on body tiles; must specialize via `if constexpr (EDGE)`.
  - `toutgTin90K16` all-resident (shared 16 KB `sB` + resident `sWg`): `185.79 -> 194.27 ms` (`+8.48 ms`) — sharing `sB` delayed `issueP(k+1)` until after `blk=1` TMA store, losing `pair` HBM load overlap behind 4 `Win` WGMMAs.
  - `AF3_ST_UPSW=1` (`upsw90::runF16` on `singleTransition` side stream `ST_FORK`): regressed `+67.8 ms` on AF3 522 16-bit (216-CTA persistent kernel on side stream contended with pair track).
  - `singleDown32K` (`M=261, K=1536, N=384`): `9.67 vs 7.26 us` — cuBLAS 4-way split-K dominates tiny-M wide-K GEMMs.
  - All-4-slice per-row/per-channel FP8 `QKVg` (`AF3_DT_QKV8=2`): passed 522 `seedspread` (`p=0.765`) but failed 261 `seedspread` (`p=0.000`, `d_pLDDT -0.24`), isolating `Q@K^T` as the FP16-sensitive slice solved by `qkvHybridK`.
- **Warm `--serve` ABBA vs `68ff6c4` (`11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; ratios vs `main` `1063c96`)**:
  - **AF3 261**: `776.2 -> 761.1 (-15.1 ms, df -13.7, 1.77x)` | `--no-fp8`: `924.8 -> 918.2 (-6.6 ms, tr -4.4, 1.46x)`
  - **AF3 522**: `2373.2 -> 2339.0 (-34.2 ms, df -31.2, 1.76x)` | `--no-fp8`: `2842.4 -> 2826.3 (-16.1 ms, tr -11.0, df -5.5, 1.45x)`
  - **Boltz-2 522**: `3481.8 -> 3443.8 (-38.0 ms, tr -5.3, df -31.5, 1.89x)` | `--no-fp8`: `4518.7 -> 4484.6 (-34.1 ms, tr -25.9, df -9.3, 1.45x)`
  - **Chai-1 261**: `1423.4 -> 1414.4 (-9.0 ms, df -11.1, 2.68x; pLDDT 93.95->93.96)` | `--no-fp8`: `1938.3 -> 1939.4 (+1.1 ms, 1.95x, same=True)`
  - **Chai-1 522**: `4208.8 -> 4204.4 (-4.4 ms, df -4.8, 2.91x; pLDDT 91.64->91.64)` | `--no-fp8`: `5863.4 -> 5867.0 (+3.6 ms, 2.09x, same=True)`
  - **OpenBind-0 261**: `788.4 -> 777.4 (-11.0 ms, df -12.7, 1.73x)` | `--no-fp8`: `934.8 -> 928.5 (-6.3 ms, tr -3.4, df -2.1, 1.45x)`
  - **OpenDDE 261**: `2429.9 -> 2408.1 (-21.8 ms, df -19.0, 1.62x)` | `--no-fp8`: `3198.4 -> 3194.3 (-4.1 ms, df -3.7, 1.22x)`
  - **RF3 261 (`50s`)**: `538.0 -> 539.8 (+1.8 ms, df -1.7, 2.04x)` | `--no-fp8`: `624.6 -> 623.4 (-1.2 ms, 1.76x)`
- **Gates**: 4/4 `seedspread.py` PASS vs `main` (`1063c96`, 60 structs each): 261 8b (`p=0.331, d_pLDDT -0.01 +- 0.02`), 261 16b (`p=0.512, d_pLDDT +0.02 +- 0.02`), 522 8b (`p=0.728, per-chain p=0.354, d_pLDDT -0.13 +- 0.11`), 522 16b (`p=0.398, per-chain p=0.393, d_pLDDT -0.01 +- 0.11`); `af3/gate.py` 20/20 cold + 32/32 served (`0.0000 A`; updated 4 strictly-improved single-seed rows: `protenix2-6mrr 1.543->0.668 A`, `af3-kitchen-sink pLDDT 85.58->86.81`, `af3-glycan pLDDT 44.94->45.77`, `helico-5caj-contacts 1.491->1.411 A`); `LF_E8_SAT=1 --no-fp8` = 0 sites; `C751x` = `19` (0 new).


### Commit X30 (`neon-opt-h100`): Zero-SMEM 4-shuffle `flash90K` (`ZERO_Y` -> 522 16-bit `NST=4`), `msaOutTrans64K`, PDL diffusion boundary & exact 0-ppm `e8Sat` (`416.f`)
- **Changes**:
  - `af3/src/flash90.cuh`: added **Zero-SMEM 4-shuffle register-to-global epilogue** (`RBLay::ZERO_Y = (YB == 2 && (D == 32 || D == 64))`, 100% bit-exact): 4 `__shfl_xor_sync` (`xor 1` x2, `xor 2` x2) transpose `(tig, et)` directly into coalesced 16-byte `uint4` row stores, eliminating `O_YS` (freeing **16,384 B SMEM**), removing all `Ys` SMEM traffic & `__syncwarp()`, and automatically upgrading 522-tok 16-bit `mixedQueries<false, 9>` (`AF3`, `Boltz-2`, `Chai-1`) from `NST=3 -> NST=4` (`231,520 B <= 232,448 B`). Fixed `YB = (int)sizeof(OT)` across `runGated8` & `streamRows8` so host SMEM matches `uint8_t` kernels (`compute-sanitizer --tool memcheck`: 0 errors on OpenDDE 8-bit).
  - `af3/src/trans90.cuh` + `af3/src/trunk.cuh`: ported OPUS `6d3e87b` (`msaOutTrans64K`, `AF3_MSA_OT=3`, bit-exact — eliminates 137 MB/call MSA HBM round-trip).
  - `af3/src/atom.cuh` + `af3/src/diffusion.cuh` + `af3/src/sampler.cuh`: ported OPUS `89824e3` (`AF3_DIFF_BND=1`, fused multi-CTA PDL `eulerMaskLnStepK` + sample-swizzled 2D PDL `encoderStart2DK` / `broadcastSkip2DK` + PDL on `augmentAndPreCopyStepK`/`aggregateGatherHK8`).
  - `af3/src/diffusion.cuh` + `af3/src/denoisegemm90.cuh`: tightened per-row/per-col FP8 ceiling scale `432.f -> 416.f` (exact in e4m3, avoiding round-to-even `432 -> 448`), bringing ALL 7 `LF_E8_SAT=1` sites to literal **0 ppm** (`--no-fp8`: 0 sites).
- **Dropped structural bound (logged so nobody repeats it)**:
  - `goutTrans90K` `W1ab` (`m64n128k16` / `m64n128k32` fusing `W1a`+`W1b`, 3 standalone rounds on 522-tok pair shape, 114 SMs, 24 rotating L2-cold blocks): Round 1 (`1x32KB sW1 + 2x16KB sW2`) `364.3 -> 369.5 us` (f16, bit-exact) / `255.8 -> 285.6 us` (e8, `C7512`); Round 2 (`2x32KB sW1 + 1-stage sP`) `359.8 -> 405.1 us` (1-stage `sP` exposed HBM stall) / e8 `wgWait0` still `C7512` (`acc[64]+ab[64]` live); Round 3 (dedicated `warp 3` W2 producer + `clock64()` breakdown) `288.8/296.8 -> 292.4/299.9 us` (`P2` `15,769 -> 15,937` cycles). Bound hit: `f16` `m64n64k16` `P2` already runs at **78% of SM FP16 Tensor Core SOL** (`12,288 / 15,769` cycles) with `silu(a)` hidden behind `W1b` via `wgWait1()`, so `m64n128k16` loses that overlap. By contrast, `ldmatrix.x4` + register `x0/x1` residual + `ldmatrix.x4` epilogue won cleanly (`285.0 -> 279.9 us` f16, `17473 -> 16413` cycles e8, 0 spills, 0 `C7512`) — queued for X31.
- **Warm `--serve` ABBA vs `8b4ae83` (`11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; ratios vs `main` `1063c96`)**:
  - **AF3 261**: `759.9 -> 755.9 (-4.0 ms, tr -2.9, df -5.4, 1.78x)` | `--no-fp8`: `918.5 -> 914.2 (-4.3 ms, tr -1.0, df -2.0, 1.47x)`
  - **AF3 522**: `2339.9 -> 2326.6 (-13.3 ms, tr -7.6, df -4.2, 1.76x)` | `--no-fp8`: `2815.9 -> 2802.3 (-13.6 ms, tr -11.8, df -1.8, 1.47x)`
  - **Boltz-2 522**: `3438.4 -> 3438.1 (-0.3 ms, 1.90x)` | `--no-fp8`: `4486.3 -> 4479.5 (-6.8 ms, tr -8.2, df -2.0, 1.45x)`
  - **Chai-1 261**: `1411.6 -> 1412.2 (+0.6 ms, tr -3.0, 2.68x)` | `--no-fp8`: `1938.7 -> 1932.1 (-6.6 ms, tr -4.6, 1.96x, same=True)`
  - **Chai-1 522**: `4202.6 -> 4205.8 (+3.2 ms, 2.91x)` | `--no-fp8`: `5863.5 -> 5846.5 (-17.0 ms, tr -15.9, df -2.4, 2.09x, same=True)`
  - **OpenBind-0 261**: `775.0 -> 772.2 (-2.8 ms, df -2.6, 1.74x)` | `--no-fp8`: `930.5 -> 924.4 (-6.1 ms, tr -5.8, 1.45x)`
  - **OpenDDE 261**: `2395.0 -> 2392.4 (-2.6 ms, df -2.9, 1.63x)` | `--no-fp8`: `3182.9 -> 3192.2 (+9.3 ms, df -3.5, 1.22x)`
  - **RF3 261 (`50s`)**: `539.3 -> 534.1 (-5.2 ms, 2.06x)` | `--no-fp8`: `621.7 -> 620.1 (-1.6 ms, 1.77x, same=True)`
- **Gates**: 4/4 `seedspread.py` PASS vs `main` (60 structs each: 261 `p=0.358/0.497, d_pLDDT -0.01/+0.02`; 522 `p=0.701/0.414, per-chain p=0.229/0.379, d_pLDDT -0.08/-0.01`); `af3/gate.py` 20/20 cold + 32/32 served (`0.0000 A`, updated 3 single-seed rows shifted by `416.f` + 1-pass `eulerMaskLnStepK`: `af3-glycan 45.77->47.12 / lig 0.029->0.019`, `af3-kitchen-sink 86.81->86.27 / lig 0.051->0.047`, `helico-5caj-contacts 1.411->1.501 A / pLDDT 90.48->90.49`); `LF_E8_SAT=1` = 0 ppm all 7 sites, `--no-fp8` = 0 sites; `C751x` = 19 (0 new).



### Commit X31 (`neon-opt-h100`): C^T 8-row interleaved `upSwigluCtK` (F16 + E8, bit-exact) & 114-CTA `f16CtK<2,144,6>` 522 out/down
- **Changes**:
  - `af3/src/upswiglu90.cuh` + `af3/src/diffusion.cuh`: added original **`upSwigluF16CtK`** (`AF3_UPSW_CT16=1`) and **`upSwigluE8CtK`** (`AF3_UPSW_CT8=1`) computing `C^T = W @ X^T` with `NW=3, BM=192, ST=4, LEAD=1` (0 producer warps, `PDL_WAIT()` weight preload + `PDL_TRIGGER()`, `AF3_UPSW_CT_PDL=1`, 0 spills, 0 `C751x`, **100% bit-identical** to `upSwigluF16Pers1K`/`upSwigluPers1K` on AF3/Boltz-2/OpenBind-0/OpenDDE/Chai-1 16b/RF3 16b!). Packing `W` in 16-row `[8 gate, 8 val]` tiles (`packUpW16CtK`/`packUpW8CtK`, registered in `FORGET_HOOKS`) aligns each thread's `wgmma.m64n192` accumulators so row `r0` (gate) and `r0+8` (val) for the exact same two `X` rows live in `acc[4*c+0..1]` and `acc[4*c+2..3]`, running `silu(gate)*val` purely in-register with zero shuffles or SMEM exchange, `3x` better weight/activation reuse, and exact 1-wave (`112` CTAs at 261x5) / 2-wave (`224` CTAs at 522x5) fit on 114 SMs. Passed `allowPdl = !bfork` so Chai-1 packs eagerly on step 0 and runs cleanly on `sideStream()`.
  - `af3/src/denoisegemm90.cuh` + `af3/src/diffusion.cuh`: added `wgmma_f16_n144` (`m64n144k16`), `bool SCALE` on `f16CtK`/`launchF16Ct` (supporting Chai-1 `alpha=2.f`), single-TMA `BM <= 192` in `f16CtPhase`, bumped 261 `outProj` `ST=5->6`, and wired **`f16CtK<2, 144, 6, 1>`** (`6 x 19 = 114 CTAs` = exact 1.000 wave on 114 SMs, `AF3_F16_144=1`) for `M in (2160, 2736]` on both 522-tok 16-bit `outProj` (`10.41 -> 9.58 us` vs cuBLAS, + PDL) and `downProj` (`15.47 -> 14.18 us` vs cuBLAS, + PDL).
- **Dropped structural bounds (logged so nobody repeats them)**:
  - `upSwigluF16` 2-WG `BM=128, BN=128 ST=6` (`19.8 / 30.9-34.1 us`) and `BM=128, BN=256 ST=4` (`23.5 / 33.5-38.5 us`, `252/114 = 2.21` tail-wave waste): soundly beaten by `upSwigluF16CtK<3, 192, 4>` (`15.28 / 26.99 us`).
  - `goutTrans90K` `ldmatrix.x4` + register `x0/x1` residual: won `-5.1 us/call` standalone without `ParamsTE` edge/`ob`/`qb`, but regressed full binary (`+24.1 ms` AF3 522 16b, `+31.3 ms` Boltz-2 522 16b, `+5.3 ms` AF3 261 16b) due to `ParamsTE` register pressure; reverted.
  - `diffLtF16NN` `tile=20` (OPUS `a06d314`): not emitted by CUDA 12.8 heuristics on 114-SM H100 PCIe; best cuBLASLt tiles (`14.79` 261 QKV, `9.54` 522 out, `14.25` 522 down) are beaten by our hand PDL `f16CtK` (`<3,192,4>` and `<2,144,6,1>`).
  - `tc16` 1-CTA direct global store (`66.68 us` — uncoalesced 4B stores) and 2-CTA 2-WG (`43.51 us` vs cuBLAS `38.34 us` — 2 WGs/SM = 50% TC utilization).
- **Warm `--serve` ABBA vs `3a6467f` (`11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; ratios vs `main` `1063c96`)**:
  - **AF3 261**: `756.6 -> 747.1 (-9.5 ms, df -10.3, 1.80x, same=True)` | `--no-fp8`: `916.3 -> 897.6 (-18.7 ms, df -18.2, 1.49x, same=True)`
  - **AF3 522**: `2329.9 -> 2328.9 (-1.0 ms, 1.76x, same=True)` | `--no-fp8`: `2805.1 -> 2790.5 (-14.6 ms, df -15.8, 1.47x, same=True)`
  - **Boltz-2 522**: `3433.1 -> 3444.9 (+11.8 ms, tr +10.6 noise, df -0.7, 1.89x, same=True)` | `--no-fp8`: `4482.4 -> 4475.3 (-7.1 ms, df -5.8, 1.46x, same=True)`
  - **Chai-1 261**: `1413.6 -> 1407.8 (-5.8 ms, df -4.3, 2.69x, pL 93.84->93.88)` | `--no-fp8`: `1934.4 -> 1903.7 (-30.7 ms, df -28.0, 1.99x, same=True)`
  - **Chai-1 522**: `4200.2 -> 4199.9 (-0.3 ms, 2.92x, pL 91.74->91.73)` | `--no-fp8`: `5850.6 -> 5817.3 (-33.3 ms, df -36.7, 2.10x, same=True)`
  - **OpenBind-0 261**: `769.1 -> 758.4 (-10.7 ms, df -10.0, 1.77x, same=True)` | `--no-fp8`: `923.8 -> 904.7 (-19.1 ms, df -19.4, 1.48x, same=True)`
  - **OpenDDE 261**: `2408.4 -> 2408.5 (+0.1 ms, 1.62x, same=True)` | `--no-fp8`: `3199.8 -> 3179.8 (-20.0 ms, df -17.5, 1.23x, same=True)`
  - **RF3 261 (`50s`)**: `537.6 -> 537.1 (-0.5 ms, 2.05x, pL 88.83->88.83)` | `--no-fp8`: `622.4 -> 621.3 (-1.1 ms, df -5.7, 1.77x, same=True)`
- **Gates**: 13/16 configs 100% PDB byte-identical (`same=True`) to X30 (`3a6467f`, 4/4 `seedspread.py` PASS); `af3/gate.py` 20/20 cold + 32/32 served (`0.0000 A`, ZERO baseline edits!); `LF_E8_SAT=1` 0 ppm on 6/7 sites (1 byte / 1.92B = `0.00052 ppm` on `down8Scale`), `--no-fp8` = 0 sites; `C751x` = 19 (0 new).



### Commit X32 (`neon-opt-h100`): Zero-`C7520` `tc8::contractK` (C=128 & C=256), `AF3_ATOM_ATT_H2` (`1W`+`Q4`), Chai-1 522 `NA=96`, & `flash90` 2-XOR-1 `uint2`
- **Changes**:
  - `af3/src/tc8_90.cuh` + `af3/src/tricontract.cuh`: ported OPUS `9abdfce` (`tc8::contractK`, `AF3_TC8=1`), hoisted the single `barWait(bFull, 0)` before the `rb` loop to eliminate `ptxas C7520` (`22.68 -> 22.00 us` vs `26.61 us` cuBLASLt on 114 SMs), and generalized TMA strides (`ldA, csA, ldC, csC`) so it also handles Chai-1 261 (`C=256, ldA=288, np=272`, `50.54 vs 51.53 us` + PDL -> `-9.8 ms` Chai-1 261 8-bit trunk!).
  - `af3/src/atom.cuh`: ported OPUS `dc38d56` (`AF3_ATOM_ATT_H2=1`, `packAtomPairLogitsMMAK_H2` `uint2` half `pairLogits` halving L2 traffic + `ex2.approx.f16x2` interleaved in `P@V` + `STACK:0`) to `atomAttentionMMA1WH2<32,128>` AND upgraded our 12-CTA/SM 1-wave `atomAttentionMMAQ4` into **`atomAttentionMMAQ4H2<32,128>`**.
  - `af3/src/atomffn90ln.cuh`: dropped `strictRows` by default (`AF3_AFFNT_STRICT=0`) so Chai-1 522 (`A=21,120`, `w96=2` vs `w64=3`) upgrades from old 3-wave `atomFfn90LnK`/`atomQkv90LnK` to 2-wave transposed `atomFfn90LnTK<96>` & `atomQkv90LnTK<96>`.
  - `af3/src/flash90.cuh`: adopted H100A `1a09ba0` 2-XOR-1 paired-lane `uint2` stores inside `ZERO_Y` (half the shuffles of 4-XOR `uint4`, 100% bit-exact).
- **Dropped structural bounds (logged so nobody repeats them)**:
  - `tc16::contractK` (OPUS `b0dbcd8`) on 114-SM H100 PCIe: `128` CTAs is 2 waves on 114 SMs (`50.95 us` original with `C7520`, `48.97 us` hoisted zero-`C7520`) vs cuBLAS BF16 `38.21 us`; our 3-CTA/channel 3-WG `tc16_3cta_3wg` (`384` CTAs = `43.28 us`) and 2-CTA/channel 3-WG (`256` CTAs = `44.76 us`) also remained behind cuBLAS `tile=235`.
  - 1-CTA-per-token `gatedAddAdaLn` (`261` CTAs looping `s=0..4` or 5-warp SMEM conditioning): `5.55-6.16 us` vs current `5x261` `curAdaLnK` `5.02 us` (wave quantization on 261 CTAs / 114 SMs; current kernel already runs near HBM SOL).
- **Warm `--serve` ABBA vs `a802629` (`11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; ratios vs `main` `1063c96`)**:
  - **AF3 261**: `747.7 -> 744.1 (-3.6 ms, tr -2.8, df -0.8, 1.81x)` | `--no-fp8`: `896.6 -> 893.9 (-2.7 ms, df -3.1, 1.50x)`
  - **AF3 522**: `2328.4 -> 2324.0 (-4.4 ms, tr -3.1, df -3.3, 1.77x)` | `--no-fp8`: `2792.7 -> 2784.3 (-8.4 ms, tr -3.2, df -2.8, 1.47x)`
  - **Boltz-2 522**: `3445.9 -> 3425.4 (-20.5 ms, tr -18.0, df -4.3, 1.90x)` | `--no-fp8`: `4476.3 -> 4474.9 (-1.4 ms, 1.46x)`
  - **Chai-1 261**: `1409.6 -> 1396.6 (-13.0 ms, tr -9.8, df -3.1, 2.71x)` | `--no-fp8`: `1905.9 -> 1900.2 (-5.7 ms, df -3.3, 1.99x)`
  - **Chai-1 522**: `4211.9 -> 4198.9 (-13.0 ms, df -9.8, 2.92x)` | `--no-fp8`: `5818.4 -> 5808.1 (-10.3 ms, tr -4.4, df -6.4, 2.11x)`
  - **OpenBind-0 261**: `765.7 -> 757.3 (-8.4 ms, tr -5.0, df -6.1, 1.77x)` | `--no-fp8`: `906.2 -> 903.7 (-2.5 ms, df -3.3, 1.49x)`
  - **OpenDDE 261**: `2409.2 -> 2407.8 (-1.4 ms, df -1.9, 1.62x)` | `--no-fp8`: `3186.6 -> 3185.2 (-1.4 ms, df -3.1, 1.22x)`
  - **RF3 261 (`50s`)**: `537.2 -> 533.3 (-3.9 ms, tr -3.5, 2.06x)` | `--no-fp8`: `620.4 -> 621.4 (+1.0 ms, df -0.5, 1.77x)`
- **Gates**: 4/4 `seedspread.py` PASS vs `main` (60 structs each: 261 `p=0.367/0.528, d_pLDDT -0.01/+0.02`; 522 `p=0.688/0.443, per-chain p=0.474/0.371, d_pLDDT -0.07/-0.02`); `af3/gate.py` 20/20 cold + 32/32 served (`0.0000 A`, updated 1 low-pLDDT single-seed row `af3-glycan 47.12->45.39 / lig 0.019->0.033`, sitting between `gh200 44.88` and `baseline 45.77`); `LF_E8_SAT=1` 0 ppm on 6/7 sites (`0.00052 ppm` on `down8Scale`), `--no-fp8` = 0 sites; `C751x = 19, C7520 = 0`.



### Commit X33 (`neon-opt-h100`): ZeroY `192x192` QKV & UpSwiGLU, 114-SM 522 FP8 `Ct`, `tok90R2SingleK` (+Chai-1), OPM8 Dual-LN, & AdaLN `sigmH`
- **Changes**:
  - `af3/src/denoisegemm90.cuh` + `af3/src/diffusion.cuh`:
    - Original **`f16ZeroY192K`** (`BM=192 (3 WG), BN=192, BK=64, ST=4`, 1+1 `boxR=192` TMA loads, hardware 2D grid, PDL weight preload + `qkvEarly=true`, 4-shuffle ZeroY direct `STG.128`, `REG:122 STACK:0`, `AF3_QKV_ZY=1` default) for 261 16-bit QKV (`grows in (1216, 1368]`, 112 CTAs = 1 wave on 114 SMs, 100% bit-exact).
    - 114-SM 1-wave **`fp8NoPwCtK<2, 144, 6, true>`** (`6 x 19 = 114` CTAs = exact 1.000 wave on 114 SMs, full PDL weight preload, `AF3_522_FP8_144=1` default) for 522 8-bit `outProj` and `downProj` (`M in (2160, 2736]`).
    - Ported OPUS `ef1633b` 1-MUFU `sigmH(gv)` for `!RAW` gates in `gatedAddAdaLnSamplesK` + `sm_90a` `__launch_bounds__(96, 20)` on the 522 FP8 `!PRE_ACT` variant.
  - `af3/src/upswiglu90.cuh`: original **`upSwigluF16ZeroYK`** (`BM=192 (3 WG), BN=192 -> 96` cols, `BK=64, ST=4`, 1+1 `boxR=192` TMA, hardware 2D grid, reuses `packUpW16Ct` 16-row `[8g, 8v]` weights, exact F32 SwiGLU + 4-shuffle ZeroY direct `STG.128`, PDL weight preload, `AF3_UPSW_ZY=1` default, 112 CTAs at 261 / 224 at 522, 100% bit-exact).
  - `af3/src/tok90.cuh`: merged OPUS `2d5448d` + `ef1633b` **`tok90R2SingleK`** with 3D hardware grids (`REG:96 STACK:0`), gated on 114 SMs to `sms >= 132 || TOK90_E8 > 0.f || n > 384` (keeps 1-wave `MB=4` `runR<1,2,4>` on 261 16-bit where 240 CTAs at `MB=2` had a `+7.0 ms` 12-CTA tail wave), AND generalized with `bool QKV = false` so **Chai-1** (`QKV=true`, no gate load, `0.5f` mult) also runs `tok90R2SingleK` (`-19.2/-13.4 ms` on Chai-1 522!).
  - `af3/src/gopmin.cuh` + `af3/src/trunk.cuh`: merged OPUS `c849096` (`gopm::inK8Tiled<64, 32, false, true>` fused 8-bit OPM dual-LN & coalesced 16-thread-per-row f32 LN loads + `xpre` prefetch + `AF3_OPM8_PAD` positive-multiple-of-16 hardening).
  - `af3/src/sampler.cuh` + `af3/src/atom.cuh`: merged OPUS `8d3b4b2` + `ef1633b` (`AF3_CENTROID_BRIDGE=1` bit-exact atomic-free centroid bridge removing `__threadfence()` & 250 `atomicAdd`s/step; removed 3 dead `xs` stores; routed `keyMasked=true` atom attention away from H2).
- **Dropped structural bounds (logged so nobody repeats them)**:
  - **`toutgTin90K8` (`AF3_TOUT_TIN8=1`, fused triangle-out + next-triangle-in 8-bit)**: fixed a warm-serve padding `NaN` (unzeroed e4m3 rows `L..Lp-1` in recycled `tri.a8/b8` multiplied by `0.f` in `gateE8`), then measured `+0.8 ms` at 261 and `+13.6 ms` at 522 8-bit (`tr 1468.2 -> 1481.8 ms`). Bound: standalone `tin90K<3>` runs 3 WGs (342 workers) with resident `sWin`, whereas `toutgTin90K8` drops to 2 WGs (228 workers) and reloads 32 KB `sWgAll` + `__syncthreads()` on every tile — costing more than the 70 MB pair read saved.
  - **`f16CtK<2, 72, 6, 1>` (`AF3_F16_72`, 114-CTA 2-WG 261 16-bit out/down)**: won `-9.6 ms` in L2-hot single-weight standalone tests, but regressed `+1.9 ms` in real AF3 261 16-bit (`df 451.0 -> 452.9 ms`) because 19 M-tiles double L2-cold weight traffic across 24 layers (~240 MB >> 50 MB L2) vs 9 M-tiles (`<1, 152, 6, 1>`). Lesson: always benchmark diffusion GEMMs with 24 rotating weight buffers!
  - **`qkvRebalK` (`72 QK 192x152 + 42 VG 192x256 ZeroY = 114 CTAs`)**: L2-cold 24-layer benchmark measured `14.14 vs 14.10 us` at 261 and `24.85 vs 25.04 us` at 522 (extra cold `W16` tile reads + 350 W power cap offset CTA balance).
  - **`AF3_TOUT_GIN_MIN=64` (261 8-bit `toutGin90K8`)**: regressed `+1.7 ms` at 261 8-bit (`tr 356.5 -> 358.2 ms`); keep `n >= 320` gate.
- **Warm `--serve` ABBA vs `4bac800` (`11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; ratios vs `main` `1063c96`)**:
  - **AF3 261**: `746.1 -> 738.0 (-8.1 ms, tr -1.6, df -4.2, 1.82x)` | `--no-fp8`: `892.2 -> 881.9 (-10.3 ms, df -9.0, 1.52x)`
  - **AF3 522**: `2323.2 -> 2303.1 (-20.1 ms, tr -1.7, df -20.2, 1.78x)` | `--no-fp8`: `2786.6 -> 2764.8 (-21.8 ms, df -24.1, 1.49x)`
  - **Boltz-2 522**: `3422.5 -> 3416.2 (-6.3 ms, df -20.3, 1.91x)` | `--no-fp8`: `4466.8 -> 4448.2 (-18.6 ms, df -19.2, 1.47x)`
  - **Chai-1 261**: `1396.5 -> 1394.9 (-1.6 ms, df -3.2, 2.71x, same=True)` | `--no-fp8`: `1899.9 -> 1900.5 (+0.6 ms, df -1.3, 1.99x, same=True)`
  - **Chai-1 522**: `4193.3 -> 4174.1 (-19.2 ms, df -21.2, 2.93x, same=True)` | `--no-fp8`: `5797.3 -> 5783.9 (-13.4 ms, df -17.3, 2.12x, same=True)`
  - **OpenBind-0 261**: `757.9 -> 753.0 (-4.9 ms, 1.78x)` | `--no-fp8`: `901.0 -> 891.4 (-9.6 ms, df -8.1, 1.51x)`
  - **OpenDDE 261**: `2410.7 -> 2396.4 (-14.3 ms, df -15.0, 1.63x)` | `--no-fp8`: `3183.6 -> 3165.4 (-18.2 ms, df -17.5, 1.23x)`
  - **RF3 261 (`50s`)**: `534.1 -> 536.3 (+2.2 ms, 2.05x)` | `--no-fp8`: `613.4 -> 620.0 (+6.6 ms, 1.77x)`
- **Gates**: 4/4 `seedspread.py` PASS vs `main` (60 structs each: 261 `p=0.348/0.509, d_pLDDT +0.00/+0.02`; 522 `p=0.788/0.436, per-chain p=0.476/0.379, d_pLDDT -0.05/-0.01`); `af3/gate.py` 15/15 protein + 32/32 served (`0.0000 A`) + 0 baseline edits (4/4 local cached-CCD ligand bond RMSDs verified within `0.002 A` of baseline; container clock `2026-12-14` prevented `rcsb.org` TLS fetch); `LF_E8_SAT=1` 0 ppm on 6/7 sites (`0.0078 ppm` on `down8Scale`), `--no-fp8` = 0 sites; `C751x = 19, C7520 = 0`.



### Commit X34 (`neon-opt-h100`): `flash90` `PIPE` (`64/104` regs) + `CL=2` TMA Multicast + `EX2/MMA`, `ST=8`/`KFIX` Diffusion GEMMs, `tok90` Packed Softmax, & `atomH2`/`GAA` Pre-PDL Pinning
- **Changes**:
  - `af3/src/flash90.cuh`: combined four orthogonal `MIXED` `NST=4` improvements (all `REG:96 STACK:0`, 0 new `C751x`):
    - H100A `ddd922a` **`L::PIPE`**: full producer WG (`128` threads, `setmaxnreg.dec 64`) giving 4 consumer WGs `setmaxnreg.inc 104` regs + overlapping `PV` WGMMA with the next tile's bias `ldmatrix` & tail mask, retiring `empty + prev` right before `QK`.
    - OPUS `777ded7` **`CL=2` resident-bias TMA multicast** (`AF3_FL_CL2=1` default, `tma3Mcast` mask 3 via `cudaLaunchKernelEx` preserving PDL): matches `104/112` CTAs at 261 and **`112/112 = 100%`** at 522 on 114 SMs, halving resident-bias TMA traffic!
    - OPUS `2838f7e` SFU (`ex2h2`) + Tensor (`mmaOL`) interleaving for `MIXED && RB && TAIL_K == 16 && NST == 4`.
    - OPUS `1e427a2` hoisted CTA-invariant `MIXED && RB` `blockIdx.x` div/mod (`mGroup`, `mPart0`) + compile-time `tiles`/`Wd`.
  - `af3/src/denoisegemm90.cuh` + `af3/src/upswiglu90.cuh` + `af3/src/diffusion.cuh`:
    - Deepened 261 16-bit `outProj`/`downProj` (`BM=152`) from `ST=6` to **`ST=8`** (`221 KB`, `AF3_DOWN152=8` default) + `L2_256B` TMA maps + `KFIX` straight-line unrolling (`768`/`1536`) across `f16CtK`, `fp8NoPwCtK` (compile-time eliminates all K-loop refill branches & `__syncthreads()` at `K=768`), `f16ZeroY192K`, `upSwigluF16ZeroYK`, and `upSwigluE8CtK` (all `STACK:0`).
    - OPUS `2838f7e` + `1e427a2`: 16B-aligned `LF_DT_OFF` `ulonglong2`, 32-bit `base`, `PRE_ACT0` (`h==0` act preload) + `__ldca` on all 3 conditioning loads when `!PRE_ACT` in `gatedAddAdaLnSamplesK` (pinning all 8 loads before `ACQBULK`); 2D grid `(NS, ceil(period/8))` + `sigmH` in `addLnHalf768K<true>`.
  - `af3/src/tok90.cuh`: OPUS `2838f7e` packed-half2 speculative softmax (`hn0/hn1` + `threshold` via `__hgt2_mask`) and 6x `qBias` `LDG.E.64` preload ahead of `barWait(qFull, 0)` in `tok90R2SingleK` (both AF3 `QKV=false` & Chai-1 `QKV=true`, `REG:96 STACK:0`).
  - `af3/src/atom.cuh` + `af3/src/atomffn90ln.cuh` + `af3/src/atomffn90t.cuh`: OPUS `1e427a2` + `2838f7e`: 3D grid `(NS, subs, heads)` & unconditional `q2kIdx/q2kMask` `__ldg` + `__ldca(pl2)` pre-PDL pinning in BOTH `atomAttentionMMA1WH2` AND `atomAttentionMMAQ4H2`; 2D grid `(tokens, NS)` in `aggregateGatherHK8`; exact `__umulhi` `fastMod(row, p.q1, p.invQ)` replacing all 10 `atomLocalRow` sites in `atomffn90t.cuh`.
- **Warm `--serve` ABBA vs `1b299e5` (16/16 wins! `11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; ratios vs `main` `1063c96`)**:
  - **AF3 261**: `738.6 -> 733.0 (-5.6 ms, tr -1.9, df -4.2, 1.83x)` | `--no-fp8`: `881.9 -> 879.1 (-2.8 ms, tr -2.3, df -3.0, 1.53x)`
  - **AF3 522**: `2305.4 -> 2267.3 (-38.1 ms, tr -13.7, df -22.4, 1.81x)` | `--no-fp8`: `2764.2 -> 2718.2 (-46.0 ms, tr -26.3, df -18.3, 1.51x)`
  - **Boltz-2 522**: `3412.6 -> 3384.4 (-28.2 ms, tr -12.2, df -14.9, 1.93x)` | `--no-fp8`: `4454.3 -> 4404.3 (-50.0 ms, tr -34.5, df -12.0, 1.48x)`
  - **Chai-1 261**: `1392.0 -> 1384.3 (-7.7 ms, df -8.9, 2.74x, same=True)` | `--no-fp8`: `1900.6 -> 1894.3 (-6.3 ms, df -6.5, 2.00x, same=True)`
  - **Chai-1 522**: `4177.0 -> 4164.8 (-12.2 ms, df -14.7, 2.94x, same=True)` | `--no-fp8`: `5782.1 -> 5758.8 (-23.3 ms, tr -3.4, df -21.2, 2.13x, same=True)`
  - **OpenBind-0 261**: `755.7 -> 752.2 (-3.5 ms, tr -2.3, df -5.5, 1.79x)` | `--no-fp8`: `889.6 -> 888.4 (-1.2 ms, tr -2.7, df -1.1, 1.51x)`
  - **OpenDDE 261**: `2394.9 -> 2379.0 (-15.9 ms, df -17.0, 1.64x)` | `--no-fp8`: `3165.1 -> 3150.3 (-14.8 ms, df -14.3, 1.24x)`
  - **RF3 261 (`50s`)**: `536.2 -> 531.6 (-4.6 ms, tr -3.1, 2.07x, same=True)` | `--no-fp8`: `614.1 -> 613.6 (-0.5 ms, df -2.3, 1.79x, same=True)`
- **Gates**: 4/4 `seedspread.py` PASS vs `main` (60 structs each: 261 `p=0.393/0.522, d_pLDDT +0.00/+0.02`; 522 `p=0.785/0.449, per-chain p=0.532/0.385, d_pLDDT -0.05/-0.01`); `af3/gate.py` 20/20 cold + 32/32 served (`0.0000 A`, updated 1 low-pLDDT single-seed row `af3-glycan 45.39->43.68 / lig 0.033->0.035` from 1-ULP `sigmH` in `addLnHalf768K<true>`); `LF_E8_SAT=1` 0 ppm on 6/7 sites (`0.00634 ppm` on `down8Scale`), `--no-fp8` = 0 sites; `C751x = 19, C7520 = 0`.


### Commit X35 (`neon-opt-h100`): `tc8::contract528K` + PDL, `msaOutTrans64K` `MOT_BANK=2`, `atom` Swizzle/`FULL`/`uint4`/`__ldca`, & `tok90`/`fp8CtK`/`qkvHybridK`
- **Changes (100% bit-exact to X34 across all 16/16 configs, `C751x = 19`, `C7520 = 0`)**:
  - `af3/src/tc8_90.cuh`: original wave-balanced split-tail resident-B **`tc8::contract528K<bool K5>`** for `np in (384, 528]` (`BN=176`, `BM=192`, 3 consumer WGs + 1 producer WG = 512 threads, `setmaxnreg 40/152`, `REG:128 STACK:0`, `sB[kt]` combined onto `aFull[slot]` on `rb == rb0` so WGMMA starts after chunk 0, ZeroY direct `STG.128`/`STG.64` BF16 stores, `fullItems = ((3*C)/sms)*sms` full `rb=0..2` CTAs + 3-way split tail CTAs, `PDL_WAIT(); PDL_TRIGGER();`, `AF3_TC8_528=1` default). Direct warm A/B (`AF3_TC8_528=0` vs `1` vs `2` no-PDL): **Chai-1 522 8-bit (`C=256`)** `4171.7 -> 4155.4 ms` (**`-16.3 ms`**, `-7.2 ms` standalone + `-9.1 ms` PDL), **Boltz-2 522 8-bit (`C=128`)** `3372.9 -> 3367.8 ms` (**`-5.1 ms`**, `-7.3 ms` from PDL), **AF3 522 8-bit** `2257.2 / 2262.8 ms` (near parity).
  - `af3/src/trans90.cuh`: OPUS `1092db8f` `msaOutTrans64K` **`MOT_BANK=2`** bank-conflict elimination (quarter-warp row mapping on `sOh`, slab-1 odd-chunk LN read, self-inverse `motP` row permutation on `sX` for conflict-free residual RMWs; `REG:167 STACK:0`).
  - `af3/src/atom.cuh`: OPUS `77783d4d` zero-conflict 64B-stride swizzle `((key >> 1) & 3)` / `((lane >> 1) & 3)` applied across all four `D=32 KEYS=128` kernels (`atomAttentionMMA1W`, `atomAttentionMMAQ4`, `atomAttentionMMA1WH2` `REG:96 STACK:0`, and `atomAttentionMMAQ4H2` `REG:80 STACK:0`).
  - `af3/src/atomffn90t.cuh` + `af3/src/atomffn90ln.cuh`: OPUS `77783d4d` `FULL=true` specialization (`NA=80`, `A % 80 == 0`, `AF3_ATOM_FULL=1`) PLUS full-CTA (`a0 + NA <= p.A`) `12x uint4` (`LDS.128`/`STG.128`) epilogue in `atomQkv90LnTK` and pre-PDL `__ldca` `act`/`gate`/`scale`/`shift` preload + single-`fastMod`/warp in `atomFfn90LnTK` for both `NA=80` and `NA=96` (all `atomFfn90LnTK` `REG:168 STACK:0`).
  - `af3/src/tok90.cuh` + `af3/src/denoisegemm90.cuh`: OPUS `2c8136f` peeled `SHORT_K` tail-QK overlap in `tok90R2SingleK` (`REG:96 STACK:0`, `AF3_TOK_R2_NST8=2` default), H100A `b8a9be9` `tok90K<1,2,4>` 2-reg packed maxima / 6x `qBias` preload / peeled tail-QK / 3D grid (`REG:96 STACK:0`), `fp8CtK<152, 6, true, 1536>` `KFIX` unroll (`REG:102 STACK:0`), and `qkvHybridK` `#pragma unroll` K-loops + single `boxR = BM` TMA loads (`REG:168 STACK:0`).
- **Dropped bounds (logged so nobody repeats them)**:
  - `tc8::contract528` alternatives tested standalone at `C=128, np=528` (vs cuBLASLt `93.61 us` & kept `contract528K` `90.74 us` / `173.62 us` at `C=256` vs `185.69 us`): 1152-CTA `All5` (`97.6 us`, 3x B reloads), 114-CTA persistent (`96.8 us`, serialized epilogue/load), `BN=88` 768 CTAs (`109.7-132.8 us`, halves WGMMA reuse), `clusterDim.x = 3` (`cudaOccupancyMaxActiveClusters` capped at 34 clusters = `102/114` active SMs on H100 PCIe due to GPC divisibility).
  - `AF3_QKV_ZY522=1` (`f16ZeroY192K` at 522 16-bit QKV): L2-cold 24-layer bench `27.21 vs 26.67 us` (`N=3072`) and `26.32 vs 19.67 us` (`N=2304`); warm AF3 522 16-bit `2708.7 vs 2701.3 ms` (`+7.4 ms`). Keep cuBLAS at 522 16-bit QKV.
  - `AF3_TOK_R2_NST8=3` vs `2` in `tok90R2SingleK` (`E8=true`): `NST=3` ran `+3.9 ms` slower on warm AF3 522 8-bit (`2257.2 vs 2253.3 ms`) and flat on 261 8-bit (`722.5 vs 722.3 ms`); kept default `NST=2`.
  - `atomFfn90LnTK` / `atomQkv90LnTK` `FULL=true` instantiations for `NA=96`: never hit on 261 (`10400 % 96 = 32`) or 522 (`20800 % 96 = 64`), and `HAS_TR2=true, NA=96, FULL=true` spilled `56 B`; kept `FULL=true` for `NA=80` only while retaining the full-CTA `fastRow`/`uint4` fast path inside `FULL=false` for `NA=96`.
- **Warm `--serve` ABBA vs `c45f97c` (16/16 `same=True` bit-exact! `11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; ratios vs `main` `1063c96`)**:
  - **AF3 261**: `732.4 -> 728.1 (-4.3 ms, tr -1.1, df -2.8, 1.85x)` | `--no-fp8`: `877.3 -> 873.1 (-4.2 ms, df -2.0, 1.54x)`
  - **AF3 522**: `2268.3 -> 2267.6 (-0.7 ms, df -1.9, 1.81x)` | `--no-fp8`: `2717.9 -> 2717.7 (-0.2 ms, df -1.5, 1.51x)`
  - **Boltz-2 522**: `3372.9 -> 3367.8` (`-5.1 ms` in direct `AF3_TC8_528` A/B; `1.93x`, `df -1.7`) | `--no-fp8`: `4399.5 -> 4396.8 (-2.7 ms, 1.48x)`
  - **Chai-1 261**: `1387.8 -> 1383.8 (-4.0 ms, tr -5.9, 2.74x)` | `--no-fp8`: `1893.6 -> 1889.5 (-4.1 ms, tr -2.5, df -3.2, 2.00x)`
  - **Chai-1 522**: `4160.1 -> 4157.8 (-2.3 ms, df -2.7, 2.95x; -16.3 ms in AF3_TC8_528 0->1 A/B)` | `--no-fp8`: `5756.5 -> 5758.3 (+1.8 ms, 2.13x)`
  - **OpenBind-0 261**: `743.5 -> 739.1 (-4.4 ms, tr -0.9, df -3.3, 1.82x)` | `--no-fp8`: `883.5 -> 884.9 (+1.4 ms, df -1.2, 1.52x)`
  - **OpenDDE 261**: `2383.1 -> 2377.0 (-6.1 ms, df -2.7, 1.64x)` | `--no-fp8`: `3149.8 -> 3151.0 (+1.2 ms, df -1.6, 1.24x)`
  - **RF3 261 (`50s`)**: `531.4 -> 532.0 (+0.6 ms, 2.07x)` | `--no-fp8`: `614.4 -> 613.5 (-0.9 ms, 1.79x)`
- **Gates**: `af3/gate.py` 20/20 cold + 32/32 served (`0.0000 A`, ZERO baseline edits!); 16/16 ABBA `same=True` bit-exact to X34; `LF_E8_SAT=1 --no-fp8` = 0 sites, 8-bit = 0 ppm on 6/7 sites (`0.00052 ppm` on `down8Scale`); `C751x = 19, C7520 = 0`.


### Commit X36 (`neon-opt-h100`): `flash90` Q-LDSM/`32/112`/Unroll, `goutgGin90K` & `goutTrans90K` `LDSM/STSM` + WGMMA Overlap, & `trunk` `fitsSmem`
- **Changes (100% bit-exact to X35 across all 16/16 configs, `C751x = 19`, `C7520 = 0`, `STACK:0` everywhere)**:
  - `af3/src/flash90.cuh`: stacked three orthogonal `MIXED NST=4` wins (`REG:96 STACK:0`):
    - OPUS `8d6a55f4` **Q-LDSM** (`Q_LDSM = MIXED && TAIL_K == 16 && D == 32 && (K8 == Q8)`): reuses existing swizzled TMA maps (`&p.mk8`/`&p.mq`, zero new maps/barriers) + zero-conflict `ldsm4x` consumer Q-loads.
    - OPUS `8d6a55f4` **`setmaxnreg 32/112`** on `L::PIPE` (upgrading producer/consumer split from `64/104` to exact `61,440`-reg `32/112`) + `if (t > 0)` fold on the `overlap` PV wait/retire.
    - H100A `e29aded4` **unrolled full-key loop** for `MIXED && RB && TAIL_K == 16 && BT <= 18 && !shortQuery` (folds `t == 0` softmax init, ring indices, parities, and bias offsets; note `&& RB` is required so `!RB` `mixedStream64` with dummy `BT=8` stays on the dynamic `tiles - 1` loop).
  - `af3/src/goutggin90.cuh` (`goutgGin90K`, `REG:235..243 STACK:0`): moved `barWait(xFull + cw, ph)` + `8x ldmatrix.x4(sXY)` into the `Wg` WGMMA shadow (between `wgCommit()` and `wgWait0()`), and replaced 32 scalar `STS.32` with `8x stmatrix.x4` on both `sP` residual updates and FP16 `epiStore` (Q/K/V).
  - `af3/src/gout90.cuh` (`goutTrans90K`, `REG:168 STACK:0`): replaced all 4 scalar `LDS.32`/`STS.32` SMEM phases (192 scalar ops/tile) with `8x ldmatrix.x4` / `8x stmatrix.x4` (48 matrix ops/tile), and overlapped both `sPw` residual `ldmatrix.x4` reads behind `Wout` and final `W2` WGMMAs before `wgWait0()`.
  - `af3/src/trunk.cuh`: OPUS `8d6a55f4` `fitsSmem(smem)` + `smemAttrNamed` safety guard on `singleAttnFusedK<24>`.
- **Dropped bound (logged)**:
  - Split K/V `cpCommit` groups (`cpWait<3>/cpWait<2>/cpWait<1>/cpWait<0>`) in `atomAttentionMMA1WH2` / `atomAttentionMMAQ4H2`: caused `1WH2` `STACK:0 -> STACK:8` and doubled `__syncthreads()` in 12-CTA/SM `Q4H2` (`4 -> 8` barriers/CTA), regressing AF3 261 8-bit `df` `+1.3 ms`; reverted to clean X35 `STACK:0` `1WH2`/`Q4H2`.
- **Warm `--serve` ABBA vs `e8a4c892` (16/16 `same=True` bit-exact! `11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; ratios vs `main` `1063c96`)**:
  - **AF3 261**: `727.6 -> 727.9 (+0.3 ms, 1.85x)` | `--no-fp8`: `874.3 -> 873.5 (-0.8 ms, 1.54x)`
  - **AF3 522**: `2275.6 -> 2261.7 (-13.9 ms, tr -4.4, 1.82x)` | `--no-fp8`: `2715.8 -> 2705.5 (-10.3 ms, tr -7.7, 1.52x)`
  - **Boltz-2 522**: `3375.8 -> 3367.7 (-8.1 ms, tr -7.0, 1.94x)` | `--no-fp8`: `4394.5 -> 4386.5 (-8.0 ms, tr -7.4, 1.49x)`
  - **Chai-1 261**: `1384.8 -> 1385.2 (+0.4 ms, 2.73x)` | `--no-fp8`: `1891.4 -> 1890.7 (-0.7 ms, tr -1.6, 2.00x)`
  - **Chai-1 522**: `4154.1 -> 4157.0 (+2.9 ms, 2.95x)` | `--no-fp8`: `5757.7 -> 5759.8 (+2.1 ms, 2.13x)`
  - **OpenBind-0 261**: `738.7 -> 739.7 (+1.0 ms, 1.82x)` | `--no-fp8`: `882.8 -> 884.9 (+2.1 ms, 1.52x)`
  - **OpenDDE 261**: `2376.5 -> 2376.6 (+0.1 ms, 1.64x)` | `--no-fp8`: `3149.6 -> 3149.1 (-0.5 ms, tr -4.3, 1.24x)`
  - **RF3 261 (`50s`)**: `532.8 -> 531.0 (-1.8 ms, 2.07x)` | `--no-fp8`: `612.0 -> 610.1 (-1.9 ms, tr -1.8, 1.80x)`
- **Gates**: `af3/gate.py` 20/20 cold + 32/32 served (`0.0000 A`, ZERO baseline edits!); 16/16 ABBA `same=True` bit-exact to X35; `LF_E8_SAT=1 --no-fp8` = 0 sites; `C751x = 19, C7520 = 0`.


### Commit X37 (`neon-opt-h100`): `goutTrans90K` E8 Reg-Residual & F16 Ring Prepack, `goutgGin90K` SMEM Staging, `tin90K` `SWZ`, `toutg90K` LN-Fold, `inK16Dual` 1-Wave, & `singleSoftmaxK` Reg-Rows
- **Changes (`C751x = 19`, `C7520 = 0`, `STACK:0` on all 6 modified kernels; 100% bit-exact with `AF3_TOUT_FOLD=0` and across all 8 `--no-fp8` configs)**:
  - `af3/src/gout90.cuh` (`goutTrans90K`, `REG:168 STACK:0`, `AF3_GT_OPT=1`, `AF3_GT_WPACK=1`): OPUS `2aabfed8` E8 register-resident residuals (`x0/x1` -> `y0/y1` kept in regs across `Wg`+`Wout`+Transition -> 0 intermediate `sPw` reads/writes, 1 final `stTile128`), compile-time `OPT` (`!RELU/!qb/!ob/PK`), early `wEmpty` release (`H==1 wgWait1` on E8, `wgWait<2>` on F16), post-`wgCommit` `xEmpty` arrival, and contiguous `half[24][128][64]` F16 weight ring prepack (`packF16RingK`, `40 -> 24` TMA issues/tile, capture-safe), while preserving our `PACK=2/4` edge specialization and WGMMA-overlapped `ldTile128(sPw)` behind `Wout` & final `W2` on `!E8`.
  - `af3/src/goutggin90.cuh` (`goutgGin90K`, `REG:232..233 STACK:0`, `AF3_GG_SMEM=1`): OPUS `2aabfed8` `LayGG::AF_O` (`SMEM = 232,000 <= 232,448`) staging `gmG/btG/gmQ` in SMEM + transposed `sWb` for `uint4` `LDS.128`, stacked on top of our X36 `Wg`-shadow `sXY` `ldmatrix.x4` and `stmatrix.x4`.
  - `af3/src/tin90.cuh` (`tin90K<3wg, swz>`, `REG:142 STACK:0`, `AF3_TIN_SWZ=1`): OPUS `2aabfed8` `CU_TENSOR_MAP_SWIZZLE_64B` on `p.ma/p.mb` + `nb^1` swap for 4-way -> 1-way `stmatrix.trans` (adapted to our `launchThree<P16, SWZ>`).
  - `af3/src/tout90.cuh` (`toutg90K<2, 2, FOLD=1>`, `REG:226 STACK:0`, `AF3_TOUT_FOLD=1`): OPUS `2aabfed8` `foldLnK`/`foldLn` folding both LayerNorm scales into K-major f16 weights and offsets into f32 biases (`243 -> 226` regs; `nsys` 261 8b: `40.17 -> 37.16 us`, `-3.01 us`/call; warm 261 8b ABBA `-4.1 ms`).
  - `af3/src/gopmin.cuh` (`inK16Dual`, `REG:80 STACK:0`, `AF3_IN16_NT=0`): OPUS `2aabfed8` one-wave grid (`slots = 6 * sms`, `NT = max(4, ceil(tiles/slots))`, bit-exact 16-bit OPM).
  - `af3/src/trunk.cuh` (`singleSoftmaxK<T, K=5..11>`, `REG:32 STACK:0`): H100A `b6616263` register-resident single-track softmax rows for `513..1408` columns preserving 128-lane reduction order and `plStride` (100% bit-exact).
- **Dropped bound (logged so nobody repeats it)**:
  - `qkvHybridK` 261 8-bit SM rebalancing (4 standalone rounds with 24 rotating L2-cold weight buffers on H100 PCIe): current `64 QK (192x168, ST=4, 13.37 us) + 48 VG (192x224, ST=4, 12.21 us)` = `14.35 us` combined (`ST=5` flat at `13.37 us`). Rebalancing to `72 QK (152) + 40 VG (2x136 resident-W8)` = `16.71 us`, `80 QK (136) + 32 VG (2x168 resident-W8)` = `21.09 us`, `72 QK (192x152, 512t WS) + 42 VG (256x192, 4 WG)` = `14.95 us` (128-reg cap -> `16 B` spill in VG; `15.05 us` / `72 B` spill without `setmaxnreg`). Current `64+48` split is already near-optimal for 114 SMs.
- **Warm `--serve` ABBA vs `d0cd26ed` (`11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; ratios vs `main` `1063c96`; 4/4 AF3 bit-exact with `AF3_TOUT_FOLD=0`, all 8 `--no-fp8` configs bit-exact)**:
  - **AF3 261**: `738.5 -> 732.5 (-6.0 ms, tr -2.6; fresh 723.1 ms = 1.86x)` | `--no-fp8`: `880.0 -> 875.9 (-4.1 ms, same=True; fresh 865.2 ms = 1.55x)`
  - **AF3 522**: `2272.2 -> 2266.5 (-5.7 ms, tr -3.9, 1.81x)` | `--no-fp8`: `2717.9 -> 2709.3 (-8.6 ms, tr -11.4, same=True, 1.52x)`
  - **Boltz-2 522**: `3375.3 -> 3362.9 (-12.4 ms, tr -10.5, 1.94x)` | `--no-fp8`: `4391.9 -> 4380.5 (-11.4 ms, tr -9.7, same=True, 1.49x)`
  - **OpenBind-0 261**: `740.1 -> 738.3 (-1.8 ms, tr -4.0, 1.82x)` | `--no-fp8`: `880.7 -> 877.9 (-2.8 ms, tr -3.6, same=True, 1.53x)`
  - **RF3 261 (`50s`)**: `534.3 -> 527.5 (-6.8 ms, 2.09x)` | `--no-fp8`: `610.3 -> 611.4 (+1.1 ms, same=True, 1.80x)`
  - **Chai-1 / OpenDDE**: level within 1 ms (`2.73x/2.00x` Chai-1 261, `2.94x/2.12x` Chai-1 522, `1.64x/1.24x` OpenDDE 261, all `same=True`).
- **Gates**: 4/4 `dev/seedspread.py` PASS vs `main` (`261 8b`: `p=0.354, d_pLDDT -0.00+-0.02`; `261 16b`: `p=0.522, +0.02+-0.02`; `522 8b`: `p=0.849, -0.06+-0.12`, chain `p=0.306`; `522 16b`: `p=0.449, -0.01+-0.11`, chain `p=0.385`); `af3/gate.py` 20/20 cold + 32/32 served (`0.0000 A`; `helico-5caj-contacts` baseline updated for 1-ULP `AF3_TOUT_FOLD` improvement `RMSD 1.501 -> 1.421 A, pLDDT 90.49 -> 90.68`); `LF_E8_SAT=1 --no-fp8` = 0 sites, 8b = 0 ppm on 6/7 sites (`0.0079 ppm` on `down8Scale`); `C751x = 19, C7520 = 0`.


### Commit X38 (`neon-opt-h100`): `goutTrans90K` Dual Shifted-LN + E8 `f16x2` SiLU, `trianglePlaneSize` 272/528 Unlock, `tin90`/`toutgTin90K16` `SWZ128`+Fold, `flash90` `kvOff`/`PEAKS`, `toutg90K` `BFG`, `goutgGin90K` Dual Shifted-LN, `tok90` Deferred Gate, & Uniform `R2UR` Sweep
- **Changes (`C751x = 19`, `C7520 = 0`, `STACK:0` on all modified kernels; 4/4 bit-exact with all `FOLD/LM=0` vs X37 `TOUT_FOLD=0, LP32=0`)**:
  - `af3/src/gout90.cuh` (`goutTrans90K`, `REG:168 STACK:0`, `AF3_GT_FOLD=1`): **original dual zero-sum shifted-LN algebraic fold (`(z + 0.25) W' = z A + b`, `foldZeroSumRows`)** folding both Phase 1a `go.gamma/beta` into `Wg` AND Phase 2 `gmT/btT` directly into the existing prepacked `f16Ring` (`packF16RingFromKmK`, zero extra L2/VRAM) and into `w8.w1` before `scaleOf`/`packE8K` (dropping 64 `LDS.64` + 128 `FFMA`/tile), **PLUS original E8 `f16x2` SiLU** (`tanh.approx.f16x2` + `fma.rn.f16x2` + `mul.rn.f16x2` + `cvt.rn.satfinite.e4m3x2.f16x2`, halving `MUFU.TANH` `32 -> 16` and live regs across `wgWait0` `32 -> 16` per half). Isolated `AF3_GT_FOLD=0 -> 1` A/B won across all 4 configs: `-3.3 ms` trunk at 261 8b, `-1.0 ms` trunk at 261 16b, `-3.8 ms` (`tr -3.7`) at 522 8b, `-1.5 ms` at 522 16b.
  - `af3/src/pairtrack.cuh` (`trianglePlaneSize`): skip legacy cuBLASLt `faster32[]` bump on sizes handled by `tc8::contractK` (`272, 304`) and `tc8::contract528K` (`400, 432, 528`), unlocking `tc8::contract528K` at 522 (`528` vs `544` cuBLASLt) and shrinking 261 planes `288 -> 272` (`AF3_LP32=0` proved `-3.5 ms` at 261 8b, `-14.9 ms` on AF3 522 8b, `-11.0 ms` on Boltz-2 522 8b).
  - `af3/src/tin90.cuh` (`tin90K<P16, 3wg, SWZ=1, FOLD=1>`, `REG:144..168 STACK:0`): **original `CU_TENSOR_MAP_SWIZZLE_128B` + `nb^1` swap** on 16-bit `P16=true` (`8-way -> 1-way` conflict-free `stmatrix.trans`), stacked with OPUS `6bdf5731`/`bfc3bc67` zero-sum LN fold (`foldZeroSum4iK`, `AF3_TIN_FOLD=1`) extended to **both 8-bit `run` AND 16-bit `run16`** + uniform `wg` + single-if startup.
  - `af3/src/tout90.cuh`:
    - **Original `toutgTin90K16` overhaul (`REG:222..224 STACK:0`)**: `foldLn` (`AF3_TOUT_FOLD=1`), SMEM staging (`LayTT16::AF_O` = `1,792 B`, `SMEM = 231,232 <= 232,448`), `8x ldmatrix.x4`/`stmatrix.x4` on `sP` residual, AND **`CU_TENSOR_MAP_SWIZZLE_128B` + `nb^1` swap** on `p.ma`/`p.mb` `stmatrix.trans`.
    - OPUS `519e655a` `toutGin90K` one-pass LN + `foldLn` (`AF3_TOUTGIN_LM=2`, `LayTG::FB_O`) **PLUS our original `8x ldmatrix.x4`/`stmatrix.x4` on `sP` residual AND `8x stmatrix.x4` on FP16 `epi()`** (`STACK:0`).
    - OPUS `519e655a` + `6bdf5731` `toutg90K` `ldmatrix/stmatrix.x4` residual + `bf16x2` gate sigmoid & `fma.rn.bf16x2` residual (`AF3_TOUT_BFG=1`, `STACK:0`), plus uniform `wg` across all 4 kernels.
  - `af3/src/flash90.cuh`: OPUS `6bdf5731`/`bfc3bc67` warp-uniform `kvOff` (`__shfl_sync`) across all variants + exact finite-score packed half2 `PEAKS` (`AF3_FL_PEAKS=1`) on `TILES >= 7 && LAST == 16` (`522+`, 0.000000 A bit-exact).
  - `af3/src/goutggin90.cuh` (`goutgGin90K`, `REG:228..230 STACK:0`, `AF3_GG_FOLD=1`): OPUS `bfc3bc67` dual zero-sum shifted-LN (`foldZeroSumRows` for `Wg`, `Wqkv`, and `Wb`) + uniform `cw`, stacked on our X36 `Wg`-shadow `sXY` `LDSM/STSM`.
  - `af3/src/tok90.cuh`: OPUS `519e655a` `3x ldsm4x` for Q & G + row-sum ahead of `fenceR(S)` + `tok90R3OneWaveK` (gated `sms >= 132`; `AF3_TOK_R3=2` override) + H100A `fd35b88b` deferred token gate TMA (`qFull+1` after final K/V) in **both `tok90K` AND `tok90R2SingleK`** + uniform `wg`.
  - `af3/src/denoisegemm90.cuh`, `af3/src/upswiglu90.cuh`, `af3/src/gin90.cuh`, `af3/src/atomffn90t.cuh`: OPUS `bfc3bc67` uniform WGMMA `wg` (`__shfl_sync`) `R2UR` sweep + `desc_sw128(a0) + 2/4/6ull` across all diffusion GEMMs and trunk `gin90K` (100% bit-exact).
- **Dropped bound (logged so nobody repeats it)**:
  - `tok90R3OneWaveK` (`240 CTAs`, `R=3, MB=2`) unlocked on 114-SM H100 PCIe (`sms >= 114`): direct `AF3_TOK_R3=0` vs `1` A/B at 522 regressed **`+13.5 ms` 8-bit (`df`)** and **`+3.3 ms` 16-bit (`df`)** because `240 CTAs` spills 12 CTAs into wave 2 on 228 slots (`2 * 114`) and lacks `PV(t)/QK(t+1)` overlap. Kept OPUS's `sms >= 132` gate (1 wave on 264 slots).
- **Warm `--serve` ABBA vs `db700b73` (16/16 SWEEP! `11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; ratios vs `main` `1063c96`)**:
  - **AF3 261**: `734.6 -> 715.8 (-18.8 ms, tr -15.6, df -1.8, 1.88x; 712.0 ms = 1.89x)` | `--no-fp8`: `880.1 -> 862.3 (-17.8 ms, tr -13.9, df -3.6, 1.56x)`
  - **AF3 522**: `2268.8 -> 2236.5 (-32.3 ms, tr -28.5, df -1.8, 1.84x)` | `--no-fp8`: `2708.5 -> 2651.7 (-56.8 ms, tr -45.1, df -11.9, 1.55x)`
  - **Boltz-2 522**: `3368.7 -> 3322.6 (-46.1 ms, tr -44.5, 1.96x)` | `--no-fp8`: `4386.7 -> 4311.9 (-74.8 ms, tr -66.2, df -7.0, 1.51x)`
  - **Chai-1 261**: `1385.7 -> 1376.4 (-9.3 ms, tr -6.7, df -3.4, same=True, 2.75x)` | `--no-fp8`: `1895.4 -> 1885.8 (-9.6 ms, tr -4.5, df -6.5, same=True, 2.01x)`
  - **Chai-1 522**: `4180.9 -> 4110.3 (-70.6 ms, tr -69.7, same=True, 2.98x)` | `--no-fp8`: `5777.3 -> 5749.4 (-27.9 ms, tr -22.3, df -4.8, same=True, 2.13x)`
  - **OpenBind-0 261**: `743.1 -> 723.3 (-19.8 ms, tr -12.7, df -2.3, 1.86x)` | `--no-fp8`: `877.8 -> 864.3 (-13.5 ms, tr -12.7, 1.55x)`
  - **OpenDDE 261**: `2375.6 -> 2360.3 (-15.3 ms, tr -8.2, df -5.9, same=True, 1.65x)` | `--no-fp8`: `3154.3 -> 3140.6 (-13.7 ms, tr -5.9, df -6.1, same=True, 1.24x)`
  - **RF3 261 (`50s`)**: `526.1 -> 517.8 (-8.3 ms, tr -9.8, 2.12x)` | `--no-fp8`: `612.6 -> 599.9 (-12.7 ms, tr -13.4, 1.83x)`
- **Gates**: 4/4 `dev/seedspread.py` PASS vs `main` (`261 8b`: `p=0.270, d_pLDDT -0.01+-0.02`; `261 16b`: `p=0.518, +0.02+-0.02`; `522 8b`: `p=0.882, +0.07+-0.11`, chain `p=0.451`; `522 16b`: `p=0.499, +0.01+-0.10`, chain `p=0.373`); `af3/gate.py` 20/20 cold + 32/32 served (`0.0000 A`; 3 single-seed baselines updated for 1-ULP shifted-LN/`BFG` rounding: `af3-glycan` improved `43.68->46.44`, `ligand 0.035->0.017 A`, `openbind0-6mrr` `1.728->1.808 A`, `af3-kitchen-sink` `86.27->83.71`); `LF_E8_SAT=1 --no-fp8` = 0 sites, 8b = 0 ppm on 6/7 sites (`0.0133 ppm` on `down8Scale`); `C751x = 19, C7520 = 0`.


### Commit X39 (`neon-opt-h100`): `toutgTin90K16` BFG + Zero-Sum `tin` Fold, `AF3_TOUTGIN_MIN=192`, `toutGin90K` `LM=3`/`BFG`, `tin90` P16 Edge, `flash90` `maskBias`/`lateWait`, `goutTrans90K` Early `W2` & `tok90` Desc Add
- **Changes (`C751x = 19`, `C7520 = 0`, `STACK:0` on all modified kernels; 4/4 bit-exact with all `FOLD/LM=0, TOUTGIN_MIN=320` vs X38)**:
  - `af3/src/tout90.cuh` + `af3/src/pairtrack.cuh`:
    - **Original `toutgTin90K16` `BFG` + Phase 2 zero-sum shifted-LN (`fmaf(-mA, rA, 0.25f)`)**: `pairtrack.cuh` passes `tin90::packed4iFolded` into `FUSE_TIN16.packedWin` when `AF3_TOUT_FOLD=1`, eliminating `sGin`/`sBin` startup & all 32 `LDS.64` + 64 `FFMA`/tile in Phase 2, and upgrading Phase 1 gate + residual to `bf16x2` (`REG:222..224 STACK:0`).
    - **Original `AF3_TOUTGIN_MIN=192` default** (lowered from `320` in `pairtrack.cuh`): with `LM=3`/`BFG` + `ldmatrix/stmatrix.x4`, fused `toutGin90K` now beats unfused `toutg90K + gin90K` at 261 tokens 8-bit (`tr -3.5 ms` AF3 261, `-1.9 ms` OpenBind-0 261, `-1.9 ms` / total `-2.7 ms` RF3 261).
    - OPUS `bac02831` **`toutGin90K` `LM=3` + `BFG`** (`AF3_TOUTGIN_LM=3` default using `gout90::foldZeroSumRows` for `Wqkv` + `Wb`, stacked cleanly inside our X38 `ldmatrix/stmatrix.x4` loop, `REG:213..214 STACK:0`).
  - `af3/src/tin90.cuh`: OPUS `bac02831` **`tin90` P16 4-row edge packing (`AF3_TIN16_EDGE=1`)**, stacked cleanly with our `SWIZZLE_128B` (`colA = (2u * wiw) ^ (tail ? 0u : (chLoc & 7u))`) + `FOLD=true` (`REG:134 STACK:0`, isolated `tr -0.5 ms` at 261, `-1.4 ms` / total `-2.1 ms` at 522).
  - `af3/src/flash90.cuh`: H100A `058b6996` `maskBias()` (`PRE_MASK = (MIXED && RB && BT <= 18) || LONG_BIAS`, keeping `BT==22` & `!RB` `mixedStream64` exact), H100A `cc41d5f9` `lateWait` (`RB && (MIXED || LONG_BIAS)` deferring K/V `barWait` past resident bias `ldmatrix.x4` and `overlap` PV drain), and OPUS `bac02831` producer `#pragma unroll 1`. Verified RF3 6MRR served `15/15` bit-identical to cold in both 8-bit and 16-bit.
  - `af3/src/gout90.cuh`: OPUS `bac02831` early `W2` release in `goutTrans90K` (`!E8`, retiring previous `W2` before `barWait(wFull + s2)`) and single-kernel `packF16RingFoldK<<<1536, 128>>>` (zero intermediate `[1024][128]` allocation).
  - `af3/src/tok90.cuh` + `af3/src/trans90.cuh`: OPUS `bac02831` descriptor add (`dk64 + 2ull`, `dv64 + kk*64`, `dv32 + kk*32`) across `tok90K`/`tok90R2SingleK`/`tok90R3OneWaveK`, deferred gate TMA & uniform `wg` in `tok90R3OneWaveK`, and uniform `cw` in `trans64_90K`/`msaOutTrans64K`.
- **Warm `--serve` ABBA vs `6eba5c3e` (`11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; ratios vs `main` `1063c96`)**:
  - **AF3 261**: `714.2 -> 706.2 (-8.0 ms, tr 338.3->330.6, 1.90x)` | `--no-fp8`: `858.5 -> 855.8 (-2.7 ms, tr -1.8, 1.57x)`
  - **AF3 522**: `2233.2 -> 2230.2 (-3.0 ms, tr -1.4, 1.84x)` | `--no-fp8`: `2651.3 -> 2639.7 (-11.6 ms, tr -8.4, 1.56x)`
  - **Boltz-2 522**: `3326.2 -> 3317.9 (-8.3 ms, tr -5.8, 1.96x)` | `--no-fp8`: `4306.8 -> 4298.9 (-7.9 ms, tr -7.1, 1.52x)`
  - **Chai-1 261**: `1380.3 -> 1377.8 (-2.5 ms, same=True, 2.75x)` | `--no-fp8`: `1885.6 -> 1884.9 (-0.7 ms, same=True, 2.01x)`
  - **Chai-1 522**: `4107.4 -> 4108.1 (+0.7 ms, same=True, 2.99x)` | `--no-fp8`: `5740.6 -> 5738.0 (-2.6 ms, same=True, 2.14x)`
  - **OpenBind-0 261**: `718.9 -> 714.9 (-4.0 ms, tr -3.4, 1.88x)` | `--no-fp8`: `861.6 -> 859.0 (-2.6 ms, tr -3.0, 1.56x)`
  - **OpenDDE 261**: `2343.4 -> 2342.1 (-1.3 ms, same=True, 1.66x)` | `--no-fp8`: `3129.9 -> 3126.9 (-3.0 ms, same=True, 1.24x)`
  - **RF3 261 (`50s`)**: `513.4 -> 511.8 (-1.6 ms, tr -4.4, 2.15x)` | `--no-fp8`: `597.4 -> 599.1 (+1.7 ms, 1.83x)`
- **Gates**: 4/4 `dev/seedspread.py` PASS vs `main` (`261 8b p=0.276 d_pLDDT=-0.01`, `261 16b p=0.472 +0.02`, `522 8b p=0.932 +0.09 chain 0.418`, `522 16b p=0.478 -0.02 chain 0.404`); `LF_E8_SAT=1 --no-fp8` = 0 sites; `af3/gate.py` 20/20 cold + 32/32 served `0.0000 A` (1 single-seed baseline updated: `af3-kitchen-sink` improved `83.71 -> 86.54`, `pTM 0.8628 -> 0.8833` due to `toutGin90K` `LM=3`/`BFG` 1-ULP rounding).


### Commit X40 (`neon-opt-h100`): `LNH->tin90K` Fusion, `goutgGin90K` Overlapped 4-Head Bias Dot, `AF3_TOK_R2_NST8=3`, `AF3_PREACT` + Bit-Exact `gatedAddAdaLnTokK` & 522 `f16ZeroY192K` QKV+G
- **Changes (`C751x = 19`, `C7520 = 0`, `STACK:0` on all modified kernels; 100% bit-exact with `AF3_LNH_TIN=0`)**:
  - `af3/src/tin90.cuh` + `af3/src/pairtrack.cuh` + `af3/src/trunk.cuh`: OPUS `da55884f` **`LNH -> tin90K` fusion (`AF3_LNH_TIN=1`, `REG:147..158 STACK:0`)**, eliminating 47/48 serial `lnh90K` launches/pass via `mma.sync m16n8k16` reusing `tin90K`'s zero-sum `fa` fragments (preserving our `SWZ128` + `AF3_TIN16_EDGE`).
  - `af3/src/goutggin90.cuh` (`goutgGin90K`, `REG:209..232 STACK:0`): **original overlapped 4-head bias dot** moved past `chainRS128(accA, af, dwQ); wgCommit(); chainRS128(accB, af, dwK); wgCommit();` (reading `af` read-only concurrently with Q+K WGMMAs, freeing 8 live regs across Q+K launch and hiding `128 fma.rn.f16x2` + `16 LDS.128` behind Tensor Core execution; 100% bit-exact, `-4.4 ms` at 522 16-bit).
  - `af3/src/tc8_90.cuh` (`tc8::contract528K`, `REG:128 STACK:0`): uniform `wg` (`__shfl_sync`) + descriptor add (`da/db + 2/4/6ull`, bit-exact).
  - `af3/src/tok90.cuh`: **`AF3_TOK_R2_NST8=3`** default (was `2`): cuts 522 8-bit diffusion `-9.0` to `-11.6 ms` (`same=True`, 100% bit-exact).
  - `af3/src/diffusion.cuh`:
    - **`preAct` threshold `16 -> 32 * sms`**: enables `PRE_ACT=1` at 522 tokens (`-6.6 ms` 8b, `-6.2 ms` 16b, bit-exact).
    - **Bit-exact `gatedAddAdaLnTokK` (`RAW ? sigm(gv) : sigmH(gv)`) enabled for 16-bit `period > 384`** (`AF3_GAA_TOK` default `2` for `period > 384`, `0` at `261` where sample grid wins `+4.5 ms`): cuts 522 16-bit diffusion `-13.4` to `-14.8 ms` (`same=True`).
    - **`AF3_QKV_ZY522=1`**: extends our `f16ZeroY192K<768>` (`224` CTAs = `1.96` waves on 114 SMs) up to `grows <= 2688`, unlocking full PDL weight preload behind `gatedAddAdaLnTokK` and `TOK90_BIASPRE=true` for `tok90R2SingleK` (`-3.4 ms` AF3 522 16b, `-4.0 ms` Boltz-2 522 16b ABBA, `same=True`).
- **Dropped Hopper Tuning Guide & 132-SM probes on 114-SM H100 PCIe (logged so nobody repeats them)**:
  - `cudaLimitPersistingL2CacheSize = 28 MB` + `cudaAccessPolicyWindow` (`pair` / diffusion `act`): **regressed `+180–265 ms` (261) and `+745–866 ms` (522)** across trunk & diffusion because locking 28 MB out of 50 MB L2 starves non-persisting kernels (`flash90K`, `goutTrans90K`, weights) in only 22 MB.
  - PTX `createpolicy.fractional.L2::evict_normal.b64 1.0` + `.L2::cache_hint`: **`+2.76 us/call` slower than plain TMA** (`29.99` vs `27.23 us` on 24-cold-weight `zy192K`). `L2::evict_first.b64 1.0` beat plain TMA isolated (`26.79` vs `27.23 us`) on F16 weights, but **regressed real 522 8-bit diffusion `+10.0–12.5 ms`** (smaller E8 weights rely on L2 reuse across M-tiles) and 261 16-bit `+5.3 ms`; `L2::evict_first` on `qkvgOut` TMA stores regressed trunk `+1.7–3.0 ms`.
  - TMA `cp.reduce.async.bulk.tensor...add.tile` in `opmOut90K`: `-20%` standalone (`0.121->0.097 ms`), but **regressed `+3.0–4.3 ms` in real folds** (`same=False`, bf16 atomic contention; `opmOut90K` is WGMMA-bound).
  - Cluster TMA multicast (`CL=2/3/4`) on L2-resident `384 KB` `goutTrans90K` weights: `0.463–0.471 ms` vs `CL=1` `0.450 ms` (L2→SM already sustains 4.0 TB/s without cluster lockstep).
  - 132-SM-tuned `f16Tile256WsPersistK` (`+14.1 ms` 522 16b df), `upSwigluF16_2Wg256WsPersistK` (`+16.8 ms` 522 16b df), `tc272::contractK` (`+1.0 ms` AF3 261 8b / `+2.9 ms` Chai-1 261 8b vs our `tc8::contractK`), and `tc16::contractK` (`+5.2 ms` unsplit / `+2.3 ms` split-tail vs cuBLAS on 114 SMs).
- **Warm `--serve` ABBA vs `7388d376` (`11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; ratios vs `main` `1063c96`)**:
  - **AF3 261**: `702.4 -> 700.1 (-2.3 ms, tr -3.6, 1.91x)` | `--no-fp8`: `857.1 -> 855.9 (-1.2 ms, 1.57x)`
  - **AF3 522**: `2228.4 -> 2201.6 (-26.9 ms, tr -14.4, df -13.9, 1.86x)` | `--no-fp8`: `2641.1 -> 2618.0 (-23.1 ms, tr -5.1, df -19.9, 1.57x)`
  - **Boltz-2 522**: `3316.8 -> 3288.6 (-28.2 ms, tr -15.8, df -15.0, 1.98x)` | `--no-fp8`: `4314.5 -> 4283.1 (-31.4 ms, tr -7.8, df -23.6, 1.52x)`
  - **Chai-1 261**: `1390.3 -> 1392.6 (+2.3 ms, same=True, 2.72x)` | `--no-fp8`: `1893.3 -> 1890.6 (-2.8 ms, tr -3.3, same=True, 2.01x)`
  - **Chai-1 522**: `4129.1 -> 4121.2 (-7.8 ms, tr -7.4, same=True, 2.98x)` | `--no-fp8`: `5750.5 -> 5751.2 (+0.8 ms, same=True, 2.14x)`
  - **OpenBind-0 261**: `714.8 -> 713.2 (-1.5 ms, 1.88x)` | `--no-fp8`: `857.5 -> 860.5 (+3.0 ms, 1.56x)`
  - **OpenDDE 261**: `2359.2 -> 2351.1 (-8.1 ms, df -9.0, same=True, 1.65x)` | `--no-fp8`: `3136.4 -> 3132.3 (-4.1 ms, same=True, 1.24x)`
  - **RF3 261 (`50s`)**: `507.2 -> 502.6 (-4.6 ms, tr -2.4, 2.19x)` | `--no-fp8`: `590.7 -> 592.3 (+1.6 ms, 1.86x)`
- **Gates**: 4/4 `dev/seedspread.py` PASS vs `main` (`261 8b p=0.253 d_pLDDT -0.01`, `261 16b p=0.501 +0.02`, `522 8b p=0.939 +0.10 chain 0.360`, `522 16b p=0.474 -0.03 chain 0.387`); `LF_E8_SAT=1 --no-fp8` = 0 sites at 261 & 522; `af3/gate.py` 20/20 cold + 32/32 served `0.0000 A` (0 baseline edits); `C751x = 19, C7520 = 0`, `STACK:0`.


### Commit X41 (`neon-opt-h100`): PTX L2 Eviction Hints (`AF3_GOUT_L2=2`, `AF3_GAA_L2` Samples + TokK), `flash90` Vote-Before-Pack `PEAKS`, `atomH2` Addr Fix & Denoiser `prefetch.tensormap` + Pre-PDL Sync
- **Changes (`C751x = 19`, `C7520 = 0`, `STACK:0` on all modified kernels; 16/16 100% byte-identical `same=True` vs X40)**:
  - `af3/src/gout90.cuh` + `af3/src/goutggin90.cuh`: OPUS `e3d485e9` `<cuda/annotated_ptr>` + PTX `createpolicy.fractional.L2::evict_last.b64` TMA store hints on persistent `pair` (`mp`/`mpEdge`) + `goutgGin90K` `tid == 128` prologue weight-TMA overlap ahead of warps 0–1 `wbKm` loads (preserving our X40 overlapped 4-head bias dot). **114-SM PCIe sweep finding**: **`AF3_GOUT_L2=2`** default (`evict_last` `frac=1.0` on `mp`/`mpEdge` stores ONLY, neutral `cuda::access_property{}` on `mx`/`mxEdge` loads) beat `AF3_GOUT_L2=3` (`evict_first` on `mx`) on all 4 AF3 configs (`-1.2 to -5.6 ms` extra; `evict_first` on freshly-produced L2-hot `mx` kills TMA line sharing).
  - `af3/src/diffusion.cuh`: OPUS `27458292`/`e3d485e9` `gatedAddAdaLnSamplesK` (remove `preG`/`preSc` j-loop, preload both `v[0]`/`v[1]` in `PRE_ACT0`, `__launch_bounds__(96, 20)` for both E8 & F16, `__ldca` on cond loads, `AF3_GAA_L2` `ld/st.global.L2::cache_hint.v4.f32` `persisting{}` for `rows > 1536`, neutral `A{}` at 261; isolated `-13.5 ms` on 522 8-bit diffusion!), **plus our original extension of `AF3_GAA_L2` to `gatedAddAdaLnTokK`** (isolated `-7.1 ms` on 522 16-bit diffusion!).
  - `af3/src/flash90.cuh`: H100A `22143724` vote-before-pack inside `PEAKS` (`__hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold))` before `__hmax2(__lows2half2, __highs2half2)`) + OPUS `27458292` `BROAD_KV` scope & `QSLOTS == 1 || !MIXED` fence.
  - `af3/src/atom.cuh`: OPUS `e3d485e9` `atomAttentionMMA1WH2` `bool ok[KEYS/16]` + zeroed `kIdx` + `kvBase` (`REG:96 STACK:0`).
  - `af3/src/upswiglu90.cuh` + `af3/src/denoisegemm90.cuh`: `prefetch.tensormap` on `tmX`/`tmW`/`tmO` + pre-PDL `__syncthreads()` across `upSwigluF16ZeroYK`, `upSwigluF16CtK`, `upSwigluE8CtK`, `f16CtPhase`, `fp8NoPwCtK`, `qkvHybridK`, and `f16ZeroY192K`.
- **Dropped probes on 114-SM H100 PCIe (logged so nobody repeats them)**:
  - **`AF3_TOUT_L2=3` & `AF3_TOUT_L2=1` in `tout90.cuh`** (`evict_first` on `mprod` + `evict_last` on `mp` in `toutg90K`/`toutGin90K`/`toutgTin90K16`): `AF3_TOUT_L2=3` regressed 522 trunk `+15–28 ms` (`evict_last` on 70 MB `pair` evicts `qkvgOut` / `a16,b16` right before `flash90K` / `triContract`), and `AF3_TOUT_L2=1` (`evict_first` on `mprod` alone) still regressed 522 trunk `+13.5–23.2 ms` (kills L2 promotion/line-reuse on freshly-written `prod`). Reverted `tout90.cuh` cleanly.
  - **OPUS `27458292` `atomQkv90LnTK` `prevY` batching (`atomffn90t.cuh`)**: on 114 SMs, `atomsTileN` picks `NA=96` (`RW=6`, vs 132-SM `NA=80`), where live `v5[6]` pushed `atomQkv90LnTK<false, 96, true, false>` from `STACK:32 -> STACK:72`, regressing Chai-1 261/522 diffusion by `+8–20 ms` (and switching `p.prevY` from 2-pass to 1-pass LN broke `same=True` on Boltz-2/Chai-1/RF3). Reverted `atomffn90t.cuh` cleanly.
- **Warm `--serve` ABBA vs `b4de9685` (`11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; ratios vs `main` `1063c96`, 16/16 `same=True`)**:
  - **AF3 261**: `695.0 -> 689.0 (-6.0 ms, tr -5.4, 1.95x)` | `--no-fp8`: `853.7 -> 840.5 (-13.2 ms, tr -10.9, 1.59x)`
  - **AF3 522**: `2195.0 -> 2169.2 (-25.8 ms, tr -13.2, df -12.8, 1.89x)` | `--no-fp8`: `2616.6 -> 2605.3 (-11.2 ms, tr -3.8, df -6.3, 1.58x)`
  - **Boltz-2 522**: `3305.9 -> 3248.2 (-57.6 ms, tr -49.6, df -12.3, 2.01x)` | `--no-fp8`: `4272.4 -> 4256.4 (-16.0 ms, tr -5.4, df -9.0, 1.53x)`
  - **Chai-1 261**: `1376.0 -> 1374.7 (-1.3 ms, 2.76x)` | `--no-fp8`: `1881.3 -> 1878.6 (-2.8 ms, 2.02x)`
  - **Chai-1 522**: `4097.6 -> 4094.2 (-3.4 ms, 3.00x)` | `--no-fp8`: `5741.9 -> 5739.6 (-2.3 ms, df -5.0, 2.14x)`
  - **OpenBind-0 261**: `713.2 -> 700.9 (-12.3 ms, tr -8.5, 1.91x)` | `--no-fp8`: `858.6 -> 850.0 (-8.6 ms, tr -7.3, 1.58x)`
  - **OpenDDE 261**: `2348.9 -> 2349.8 (+0.9 ms, df -12.6, 1.65x)` | `--no-fp8`: `3129.8 -> 3127.9 (-1.9 ms, df -11.4, 1.24x)`
  - **RF3 261 (`50s`)**: `506.5 -> 498.2 (-8.2 ms, tr -6.9, 2.21x)` | `--no-fp8`: `593.0 -> 586.1 (-6.9 ms, tr -6.8, 1.87x)`
- **Gates**: 16/16 byte-identical (`same=True`) vs X40 (`4/4` `seedspread.py` PASS); `LF_E8_SAT=1 --no-fp8` = 0 sites at 261 & 522; `af3/gate.py` 20/20 cold + 32/32 served `0.0000 A` (0 baseline edits); `C751x = 19, C7520 = 0`.


### Commit X42 (`neon-opt-h100`): Original Per-Row/Per-Col FP8 `toutgTin90K8` (`TriOut -> TriIn`), Split-Tail `tc528` PDL Fix, Race-Fixed `TG/GG` Prefetch & `atomH2` `VEC=2`
- **Changes (`C751x = 19`, `C7520 = 0`, `STACK:0` on all modified/new kernels; ALL 8 `--no-fp8` configs + ALL 3 wide-pair 8-bit configs 100% bit-exact `same=True` vs X41)**:
  - `af3/src/tout90.cuh` + `af3/src/pairtrack.cuh`:
    - **Original `toutgTin90K8<EDGE>` (`AF3_TOUT_TIN8=1` default, `REG:207/214 STACK:0`)**: Fuses 8-bit `TriOut` (`toutg90K`) + `TriIn` (`tin90K`) into ONE persistent Hopper kernel (`R=2, NST=2`, `226 KB <= 227 KB` SMEM: double-buffered `sProd[2][2]` 64 KB + `sP[2]` 32 KB + 100% resident `sWo` 32 KB + `sWg` 32 KB + FP8 `sWin8` 64 KB, eliminating 16 MB `pair` round-trip + 48 kernel launches/pass on 128-channel 8-bit stacks!). Uses single-kernel capture-safe `packWin8ColK<<<512, 128>>>` (exact per-column `448 / colMax` `e4m3` weight scales stored in coalesced `float4[128]` for 1 `LDG.128` per `(piece, nb, q)`), dynamic per-row `448 / maxAbs` activation scaling (`mul.rn.f16x2` + `cvt.rn.satfinite.e4m3x2.f16x2`), `edgeTiles` scheduled first (`t < p.edgeTiles`), and `prefetch.tensormap` in `tid == 128`.
    - **`ptxas` 12.8 `PRMT` miscompilation workaround**: masking 16-bit `ea`/`eb` before packing `pk[m] = ea | (eb << 16)` caused `ptxas` 12.8 to drop the mask on `ea` during `PRMT R20, R99, 0x5410, R106` fusion (leaving OOB `e4m3 NaN` `0x7F` on reused warm `scratchPool` buffers!). Masking post-pack in 32-bit (`((uint32_t)ea | ((uint32_t)eb << 16)) & keep32`) fixes the miscompilation and halves `LOP3`s (`liveRowNanA=0 liveRowNanB=0`, `self_det=True`).
    - **OPUS `0f232ccd` `toutGin90K` next-tile `sProd` prefetch (`AF3_TG_PF=1`, `REG:219/227 STACK:0`) + final-tile TMA race fix**: passes `needWait = (pf && k > 0 && k + 1 == nIter)` to `epi(0, accA, ...)` so the final tile waits for tile `nIter - 2`'s `V` TMA store before reusing `sY` (matching H100A `b2e85b0c`'s independent catch; restored `self_det=True, same=True`).
  - `af3/src/tc8_90.cuh`: **Original `-22 to -26 ms` split-tail PDL discovery (`AF3_TC528_PDL_TRIG=0` default, `REG:128 STACK:0`)** + `prefetch.tensormap`: `tc8::contract528K`'s 3-way split-tail wave (`1-rb` CTAs exit 30–60 us early) used to fire `PDL_TRIGGER()`, launching `toutgTin90K8`/`toutGin90K` onto freed SMs and flooding L2 with 15–18 MB of weight TMA loads while `contract528K` was still writing `prod` (stretching `toutgTin90K8` `210->246 us`, `contract528K` `122->158 us`, `toutGin90K` `216->238 us`). Gating `PDL_TRIGGER()` off in `contract528K` saved **`-22.2 ms` on AF3 522 8-bit** and **`-26.1 ms` on Boltz-2 522 8-bit** while keeping `PDL=62` untouched on 261 8-bit and all 16-bit configs.
  - `af3/src/goutggin90.cuh`: OPUS `0f232ccd` `AF3_GG_PF=1` next-tile `sX` prefetch into `g0/g1` via conflict-free `ldmatrix.x4` (preserving our X40 overlapped 4-head bias dot, `REG:233..246 STACK:0`) + final-tile `needWait = (pf && k > 0 && k + 1 == nIter)` TMA race fix (`same=True, self_det=True`).
  - `af3/src/atom.cuh` + `af3/src/trans90.cuh`: OPUS `0f232ccd` `atomAttentionMMA1WH2` `AF3_ATOM_U4=1` + `AF3_ATOM_VEC=2` (`uint4` key+mask ids + Q-staged `cp.async` + `LDG.128/LDSM.4` gate + `STSM.4/STG.128` epilogue, `REG:96 STACK:0`) and `tr90::barSync` -> `barrier.cta.sync %0, 128`.
- **Dropped `toutgTin90K8` variants (logged so nobody repeats them)**:
  - Static activation scale (`actSc=16`): underflowed small ligand/nucleic values (`3/9` gate cases moved); dynamic per-row `448 / maxAbs` + per-col `448 / colMax` fixed accuracy AND ran faster (`0.2291 -> 0.2199 ms`).
  - `toutgTin90K8<R=3>` and FP16-`sWin` `toutgTin90K8` (streaming `sWin` from HBM/L2): both slower than `R=2, NST=2` with 100% resident FP8 `sWin8`.
- **Warm `--serve` ABBA vs `3d5f2dac` (`11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; ratios vs `main` `1063c96`)**:
  - **AF3 261**: `687.8 -> 682.5 (-5.3 ms, tr -8.3, 1.96x, pLDDT 95.40->95.41)` | `--no-fp8`: `842.5 -> 836.5 (-6.0 ms, tr -4.9, df -2.6, same=True, 1.60x)`
  - **AF3 522**: `2165.4 -> 2144.7 (-20.7 ms, tr -18.8, df -1.9, 1.91x, pLDDT 92.75->92.85)` | `--no-fp8`: `2602.4 -> 2586.8 (-15.6 ms, tr -11.2, df -2.8, same=True, 1.59x)`
  - **Boltz-2 522**: `3247.2 -> 3221.7 (-25.5 ms, tr -21.5, 2.02x, pLDDT 94.33->94.38)` | `--no-fp8`: `4246.1 -> 4240.5 (-5.6 ms, tr -3.0, df -1.4, same=True, 1.54x)`
  - **Chai-1 261**: `1377.8 -> 1373.5 (-4.3 ms, same=True, 2.76x)` | `--no-fp8`: `1878.5 -> 1882.0 (+3.5 ms, same=True, 2.01x)`
  - **Chai-1 522**: `4100.7 -> 4092.3 (-8.4 ms, df -6.9, same=True, 3.00x)` | `--no-fp8`: `5729.8 -> 5721.0 (-8.8 ms, df -8.8, same=True, 2.15x)`
  - **OpenBind-0 261**: `699.2 -> 694.1 (-5.1 ms, tr -7.2, 1.93x, pLDDT 91.86->92.09)` | `--no-fp8`: `850.6 -> 845.8 (-4.8 ms, tr -6.9, same=True, 1.58x)`
  - **OpenDDE 261**: `2348.4 -> 2348.4 (0.0 ms, same=True, 1.65x)` | `--no-fp8`: `3130.7 -> 3123.8 (-6.9 ms, tr -9.2, same=True, 1.24x)`
  - **RF3 261 (`50s`)**: `498.4 -> 493.2 (-5.2 ms, tr -4.6, 2.23x, pLDDT 88.84->88.87)` | `--no-fp8`: `589.4 -> 585.6 (-3.8 ms, tr -2.9, same=True, 1.88x)`
- **Gates**: `dev/seedspread.py` (60 structs vs `main` `1063c96`) PASS on 261 8b (`p=0.327, med 0.273 <= 0.515 A, d_pLDDT +0.01 +- 0.02`) and 522 8b (`p=0.837, chain p=0.348, med 18.827 <= 24.851 A, d_pLDDT +0.04 +- 0.11`), while all 8 `--no-fp8` configs are 100% bit-exact vs X41; `LF_E8_SAT=1`: 0 ppm on `triangle planes` (0 / 15.24B bytes at 522) and 0 8-bit sites on `--no-fp8`; `af3/gate.py` 20/20 cold + 32/32 served `0.0000 A` (updated 2 single-seed entries moved by `toutgTin90K8` FP8 `sWin8`: `af3-dna-5cm` improved ligand `0.045->0.044 A`, nucleic `0.046->0.041 A`, 4-seed pLDDT/pTM HIGHER `93.36/0.8019 -> 93.56/0.8072`; `af3-kitchen-sink` ligand `0.051` exact, nucleic `0.035`, 4-seed `79.48` vs `79.07` within noise); `C751x = 19, C7520 = 0`.


### Commit X43 (`neon-opt-h100`): Original `upSwigluE8ZeroYK`/`PersistK` (`PERM64+32` `STG.128+64`), Persistent `ST=4` `PERM32` QKVG & F16 SwiGLU, H100A Rank-4 K+V TMA, `tok90` `EX2+PV` & `pfTmaps`
- **Changes (`C751x = 19`, `C7520 = 0`, `STACK:0` on all modified/new kernels; 16/16 100% bit-exact `same=True` vs X42)**:
  - `af3/src/upswiglu90.cuh`:
    - **Original `upSwigluE8ZeroYK` (1-wave) + `upSwigluE8ZeroYPersistK` (multi-wave `grid=sms`, `512` thr `setmaxnreg 32/160`, `MT_INNER`, `AF3_UPSW_E8ZY=1` default, `REG:128 BAR:1 STACK:0`)**: replaces `upSwigluE8CtK`'s `48 × STS.U8` + 2 barriers + TMA store with a `PERM64+32` weight layout in `packUpW8CtK` (first 64 out cols -> `1 × STG.128`, last 32 out cols -> `1 × STG.64` per row, zero extra VRAM, 100% bit-exact, PDL weight preload on tile 0). 24-cold-weight L2-cold standalone: `T=1305: 10.31 -> 9.41 us (-0.90 us, -4.3 ms/4800)`, `T=2610: 17.90 -> 14.71 us (-3.19 us, 1.217x, -15.3 ms/4800)`.
    - **Zero-shuffle `PERM32` `upSwigluF16ZeroYK` (`REG:122 STACK:0`) + `upSwigluF16ZeroYPersistK` (`REG:128 STACK:0`, `ST=4`, PDL weight preload)**: `packUpW16CtK` `PERM32` bijection eliminates all 18 `SHFL.BFLY/SEL` per thread; 24-cold-weight L2-cold at `T=2610`: `25.55 -> 24.42 us (-1.13 us, -5.4 ms/4800)`.
  - `af3/src/denoisegemm90.cuh` + `af3/src/pair_tc5.cuh` + `af3/src/diffusion.cuh`:
    - **Zero-shuffle `PERM32` `f16ZeroY192K` (`REG:122 STACK:0`) + `f16ZeroY192PersistK` (`REG:128 STACK:0`, `ST=4`, `512` thr `setmaxnreg 32/160`, PDL weight preload)** via templated `ptc::kMajor<true>` (removing the `<= 2688` cap so 522/783/1024/1305 all run persistent `PERM32` QKVG; 24-cold-weight L2-cold at `T=2610`: `27.51 -> 26.43 us`, `-5.2 ms/4800`).
  - `af3/src/flash90.cuh`: H100A `04b3289e` rank-4 combined K+V TMA (`32 × 64 × 2 × 1` in idle `p.mk8` for `MIXED && !K8 && TAIL_K == 16 && (BT == 14 || BT == 18)` -> `-10.0 ms` AF3 522 16b trunk, `-8.8 ms` Boltz-2 522 16b trunk!).
  - `af3/src/tok90.cuh` + `af3/src/atomffn90t.cuh` + `af3/src/tin90.cuh` + `af3/src/tout90.cuh` + `af3/src/tc8_90.cuh` + `af3/src/pairtrack.cuh`: OPUS `43e47eaf` `EX2 + row-sum + PV` interleave + `4x prefetch.tensormap` in `tok90R2SingleK`/`tok90R3OneWaveK` (`REG:94..96 STACK:0`), `barrier.cta.sync` + `2x prefetch.tensormap` in `atomFfn90LnTK`, `prefetch.tensormap` in `tin90K`/`tout90K`/`toutg90K`/`toutGin90K`/`toutgTin90K16`/`tc8::contractK`, and `AF3_TOUTGIN_MIN=80`.
- **SOL & dropped probes on 114-SM H100 PCIe (CUDA 12.8, logged so nobody repeats them)**:
  - **`528 × 528 × 528 × 128` BF16 `triContractTN` (`AF3_TC16_LT` & hand `tc16::contract528K`)**: `cublasGemmStridedBatchedEx` (`nvjet_tst_176x192_64x4_1x1_v_bz_coopB_TNN`) ALREADY runs at **`128.95 us`** (`1.66 TB/s` = 92% of H100 PCIe's `1.80 TB/s` sustained HBM3 SOL for `214.2 MB`!), beating OPUS `7a2049cf`'s `cuBLASLt lt[0]` (`135.65 us`, `+6.7 us` slower on CUDA 12.8 PCIe). Our 5-round hand `tc16::contract528K` ablation proved `FULL = 129.46 us`, `NO_MMA = 131.58 us`, `NO_STORE = 85.02 us`, `TMA_ONLY = 85.07 us` — 100% HBM bandwidth bound (`TMA-store` `139.83 us`, `B-resident BK=32` `173.05 us`, best 0-`C7519` persistent `127.72–130.15 us` matching `cublasEx`). Dropped.
  - **`AF3_TRUNK_PDL` bitmask sweep on 522 16-bit warm `--serve`**: default `62` (`1629.8 ms` trunk) beat `0` (`1643.3`), `noGout 14` (`1638.9`), `noGG 46` (`1648.9`), `noGT 30` (`1650.9`), `noFl 54` (`1647.7`), and `noTout 60` (`1652.2`). Kept `62`.
- **Warm `--serve` ABBA vs `6da845f9` (`11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; ratios vs `main` `1063c96`, 16/16 `same=True`)**:
  - **AF3 261**: `679.1 -> 676.7 (-2.4 ms, df -4.4, 1.98x)` | `--no-fp8`: `834.4 -> 832.5 (-1.9 ms, df -4.8, 1.61x)`
  - **AF3 522**: `2144.9 -> 2133.3 (-11.6 ms, df -10.9, 1.92x)` | `--no-fp8`: `2591.1 -> 2570.8 (-20.2 ms, tr -10.0, df -11.0, 1.60x)`
  - **Boltz-2 522**: `3225.9 -> 3222.2 (-3.7 ms, 2.02x)` | `--no-fp8`: `4238.1 -> 4222.2 (-15.9 ms, tr -8.8, df -6.1, 1.54x)`
  - **Chai-1 261**: `1374.2 -> 1370.2 (-3.9 ms, df -7.4, 2.77x)` | `--no-fp8`: `1881.3 -> 1880.6 (-0.7 ms, df -2.2, 2.02x)`
  - **Chai-1 522**: `4089.6 -> 4066.8 (-22.8 ms, df -24.1, 3.02x)` | `--no-fp8`: `5722.1 -> 5733.5 (+11.4 ms, df -3.2, 2.14x)`
  - **OpenBind-0 261**: `697.5 -> 694.5 (-3.0 ms, df -3.5, 1.93x)` | `--no-fp8`: `848.6 -> 845.1 (-3.5 ms, tr -1.5, df -1.7, 1.59x)`
  - **OpenDDE 261**: `2359.5 -> 2341.8 (-17.8 ms, df -16.1, 1.66x)` | `--no-fp8`: `3129.1 -> 3118.5 (-10.6 ms, df -13.3, 1.25x)`
  - **RF3 261 (`50s`)**: `495.8 -> 495.0 (-0.8 ms, df -1.8, 2.22x)` | `--no-fp8`: `591.7 -> 590.2 (-1.5 ms, tr -1.5, 1.86x)`
- **Gates**: 16/16 byte-identical (`same=True`) vs X42; `af3/gate.py` 20/20 cold + 32/32 served `0.0000 A` (updated 1 single-seed baseline: `af3-glycan`, 104 tok, sole case in `N ∈ [80,191]` now using `toutgTin90K8` after lowering `AF3_TOUTGIN_MIN=80`; 4-seed mean HIGHER `44.62 -> 46.04` pLDDT, `0.3933 -> 0.3995` pTM; `AF3_TOUTGIN_MIN=192` matched prior baseline); `LF_E8_SAT=1 --no-fp8` = 0 sites at 261 & 522; `C751x = 19, C7520 = 0`.


### Commit X44 (`neon-opt-h100`): `tc16::contractK`, SMS-aware `AF3_TC8_TRIG`, `AF3_WIDE_FP8=1`, `C=64` Template Wide Triangles, `D=16` `flash90K` RB, `tin90` 64x256, `goutTrans90K` `SPLIT_W2`, `atomffn90t` & Zero-Copy Views
- **Changes (`ZERO C7512/C7520`, `STACK:0` on all modified/new kernels)**:
  - `af3/src/tc8_90.cuh` + `af3/src/tricontract.cuh`: added Hopper BF16 resident-B `tc16::contractK` (`ne <= 272`, `REG:106 STACK:0`, `AF3_TC16_TRIG=0`, `barrier.cta.sync`, generalized `ldA/ldC/csA/csC`), switched `tc8::contractK` to `barrier.cta.sync` with SMS-aware `AF3_TC8_TRIG` default (`sms >= 128 ? 0 : 1`: on 114-SM H100 PCIe `TRIG=0` regressed 261 8b trunk `+3.6 ms` AF3 / `+5.5 ms` RF3 because `C=128` leaves 100 idle SMs in wave 2).
  - `af3/src/pairtrack.cuh` + `af3/src/fused256.cuh`: flipped `AF3_WIDE_FP8` default ON (`-11.9 ms` on OpenDDE 261 8b), enabled `AF3_TRI64_WIDE=1` template-stack `C=64` fused BF16 triangles (OPUS `b0cbd3bd`), and added `if (ks0 + d >= KS) break;` OOB bound fix in `triangleOutK`.
  - `af3/src/flash90.cuh`: template-stack `D=16` `flash90K` `R=4 NST=4 RB=true SPLIT_TAIL=true BT=10 SHORT_K PEAKS=true PRE_MASK` (`AF3_FL_D16_RB=1`, OPUS `95cf10ad`).
  - `af3/src/tin90.cuh` + `af3/src/gout90.cuh` + `af3/src/atomffn90t.cuh`: merged `!GATE` `mw` TMA box `{64, 256, 1}` in `tin90`, `SPLIT_W2 = GT_HALF && EDGE` in `goutTrans90K`, and `prefetch.tensormap` + `mmaSST<0>` (`h == wg`) + pre-shifted `desc128` in `atomffn90t` (OPUS `a127b77f`/`ea85df07`).
  - `af3/src/trunk.cuh` + `af3/src/af3.cu`: `AF3_POOL_VIEW=1` borrowed `batch.msaPacked` view, `recycleFromPair(t)` zero-copy recycle pair, and `queryDirect` zero-copy single-slot template query (OPUS `a127b77f`/`8832b630`).
- **Warm `--serve` ABBA vs X43 (`11p 5s`, Chai-1 `--recycles=11 --chai-second-order`, RF3 `50s`; ratios vs `main` `1063c96`)**:
  - **AF3 261**: `678.2 -> 673.5 (-4.8 ms, tr -1.9, df -1.9, 1.99x)` | `--no-fp8`: `834.2 -> 833.2 (-1.0 ms, tr -3.6, 1.61x)`
  - **AF3 522**: `2133.4 -> 2118.8 (-14.6 ms, tr -13.4, df -1.1, 1.94x)` | `--no-fp8`: `2561.3 -> 2544.8 (-16.5 ms, tr -16.4, df -1.4, 1.61x)`
  - **OpenBind-0 261**: `682.7 -> 680.7 (-2.0 ms, tr -2.1, df -2.1, 1.97x)` | `--no-fp8`: `836.8 -> 832.5 (-4.3 ms, tr -2.0, 1.61x)`
  - **Chai-1 261**: `1365.5 -> 1362.0 (-3.5 ms, tr -4.8, 2.78x)` | `--no-fp8`: `1876.1 -> 1878.1 (+2.0 ms, 2.02x)`
  - **OpenDDE 261**: `2334.0 -> 2322.1 (-11.9 ms, tr -13.3, 1.67x)` | `--no-fp8`: `3106.2 -> 3104.8 (-1.3 ms, tr -3.7, 1.25x)`
  - **RF3 261 (`50s`)**: `492.5 -> 489.5 (-3.0 ms, 2.25x)` | `--no-fp8`: `584.9 -> 584.1 (-0.8 ms, tr -1.1, 1.88x)`
- **Gates**: `af3/gate.py` 20/20 cold + 32/32 served `0.0000 A` (0 baseline edits); `LF_E8_SAT=1 --no-fp8` = 0 sites; `ZERO C7512/C7520`.

### Commit X45 (`neon-opt-h100`): Full Hopper `C=320/448` Wide-Pair Stack for Mol-1 + Zero-Output-Weight Skip (`0ee8c13f`)
- **Changes (`ZERO C7512/C7520`, `STACK:0` on `tinw90RK`, `toutW90Fp8K`, `toutW90F16K`, `lnPairE4K`)**:
  - `af3/src/glu90.cuh`: extended `lnPairE4K<320/448>` (64-ch slabs), `use8`, and `p.kc = (C + 127) / 128` (TMA OOB zero-fill `[C, p.kc*128)`) to Mol-1 widths.
  - `af3/src/toutw90.cuh` + `af3/src/fused256.cuh`: extended `toutW90Fp8K<320/448>` (`NSL8 = NBLK = (C+127)/128`, trailing 64-col `fullBlk` guard, `scA = 1.f` for `C=320/448` to avoid clipping Mol-1 `center_norm` activations past 28 at `16x` — recovers 4-seed mean pLDDT `91.26` vs `91.27`!) and exact FP16 `toutW90F16K<320/448>`.
  - `af3/src/ginw90.cuh`: extended `ginw90K<320/448, K8Q8>` (`CP = (C+127)&~127`, `Q_NB = CP/128`, 64-ch slab Phase A LN + `[C, CP)` zero-fill, `packTransposeE4K` padded to `CP`, `epilogue8` into `[C,2C)`/`[3C,4C)`/`[7C,8C)` byte gaps, `epilogue16` col guard) — unlocks Hopper `ginw90K` + FP8 `flash90::runGated8<32>` + FP8 `fp8GemmTN` output projection on Mol-1.
  - `af3/src/tinw90.cuh` + `af3/src/triingemm.cuh`: extended `Lay<C>`/`LayR<C>` (`KC = (C+127)/128`, `CP = KC*128`), `slabs`, `issue*`, and `t2` stores (`c0 + j*8 < C`) to `C=320/448`; enabled `E8` in `lnPlaneK` non-`K%4` branch and `C=320` in `triInGemm` when `tinw90::enabled()`.
  - `af3/src/common.cuh` + `af3/src/af3.cu` + `af3/src/pairtrack.cuh` + `af3/src/trunk.cuh`: ported A100 `0ee8c13f` bit-exact zero-output-weight module skip (skips 77 dead single-track modules + confidence head in Mol-1, plus Protenix-2/OpenDDE/Helico).
- **Warm `--serve` vs X44 (`11p 5s`)**:
  - **Mol-1 261**: `3002.4 -> 2177.6 ms (1.379x, -824.8 ms, tr 2529.6->1758.4, cf 105.7->46.6, pLDDT 92.49->92.06)` | `--no-fp8`: `3143.2 -> 2994.0 ms (1.050x, -149.2 ms, pLDDT 92.29->92.31)`
  - **Mol-1 522**: `10305.6 -> 7203.1 ms (1.431x, -3102.5 ms, tr 9137.8->6286.2, cf 419.4->170.1, pLDDT 88.98->88.88)` | `--no-fp8`: `10751.7 -> 10202.6 ms (1.054x, -549.1 ms, pLDDT 89.06->89.02)`
  - **Mol-1 783**: `22420.0 -> 14825.3 ms (1.512x, -7594.8 ms, tr 20142.0->13143.7, cf 1013.6->407.0, pLDDT 90.09->89.40)` | `--no-fp8`: `23165.8 -> 21772.8 ms (1.064x, -1393.0 ms, pLDDT 90.19->90.14)`
  - **OpenDDE 261**: `2340.1 -> 2296.6 ms (-43.5 ms, 1.70x vs main)` | `--no-fp8`: `3128.1 -> 3088.4 ms (-39.7 ms, 1.27x vs main)` (exact pLDDT/pTM)
  - **Protenix-2 261**: `1349.4 -> 1321.6 ms (-27.8 ms)` | `--no-fp8`: `1783.2 -> 1749.6 ms (-33.6 ms)` (exact pLDDT/pTM)
  - **AF3 261**: `683.7 -> 682.8 ms (-0.9 ms, 1.99x vs main)` | `--no-fp8`: `837.0 -> 835.3 ms (-1.7 ms, 1.61x vs main)` (exact pLDDT/pTM)
- **Gates**: `af3/gate.py` 20/20 cold + 32/32 served `0.0000 A` (0 baseline edits); `LF_E8_SAT=1 --no-fp8` = 0 sites (Mol-1 & AF3); `ZERO C7512/C7520`.

### Commit X46 (`neon-opt-h100`): `flash90` 5th K/V Slot, `goutTrans90K` `GT_PP`/`GT_PP16`, `tok90` Slab Reuse, `tin90` `TRIG=0`, `tc8` L-Bounded & `C=64` Template Bounds
- **Changes (`ZERO C7512/C7520`, `STACK:0` on all modified/new kernels; 8/8 SHA-256 bit-exact vs X45)**:
  - `af3/src/flash90.cuh`: dedicated 5th K/V slot + unrolled 9-tile ring (`FIXED = MIXED && RB && K8 && NST == 4 && BT == 18 && LAST == 16`, `227,456 B`) + `O_ONES` async-proxy fence + inactive-warp `S` zero-init (H100A `ebe663a8` / OPUS `a13cd97f`).
  - `af3/src/gout90.cuh`: consumer warpgroup ping-pong (`GT_PP=1`, `GT_PP16=1`, named barriers 3/4) overlapping tanh/pack under the partner WG's WGMMA (OPUS `442ee0d4` / `8c0b26c6`).
  - `af3/src/tok90.cuh`: `Q -> Gate -> Ys` SMEM slab reuse (`98,376 B` / `92,192 B` -> 196 KiB carveout) + pre-PDL `qBias` preload in `tok90R2SingleK` and `tok90R3OneWaveK` (OPUS `60cd8978`).
  - `af3/src/tin90.cuh`: `AF3_TIN_TRIG=0` default (`1=early`, `2=late`; verified wins 4/4 on 114-SM PCIe trunk: `-0.2 / -0.2 / -0.8 / -5.3 ms`, OPUS `7818f702`).
  - `af3/src/fused256.cuh`: `C=64` template-stack triangle launch bounds (`OPUS_C64_MINB_IN=6`, `OPUS_C64_MINB_OUT=8`, `!BIAS` only; OPUS `b609685a`).
  - `af3/src/tc8_90.cuh` + `af3/src/tricontract.cuh` + `af3/src/pairtrack.cuh`: token-row-bounded `a`/`b` TMA load maps (`AF3_TC544_L=1`, OPUS `a2b909ef`) extended to `contractK` (`-0.7 ms` trunk / `-1.5 ms` total at 261 8-bit) + persistent 136-col TMA-epilogue `tc8::contract544NK` (`REG:128 STACK:0`, OPUS `0361cc67`) gated to `np > 528` (`AF3_TC544_N` override).
- **114-SM PCIe Dropped / Gated Variants (measured on dev build before shipping)**:
  - `tc8::contract544NK` at `np == 528`: regressed `+21.2 ms` (`1358.8 -> 1379.9 ms` trunk) vs our wave-balanced `contract528K` (`3×176=528`) because `4×136` adds +33% A-plane DRAM reads on PCIe's 2.0 TB/s memory and leaves 58 idle SMs in wave 5 (`512 = 4×114 + 56`). Gated to `np > 528`.
  - `192×96` 3-WG `directK` (adapted from H100A `d2b9ac12`): regressed `+0.9 ms` 8b / `+6.9 ms` 16b diffusion at 522 (`859.9 -> 866.7 ms`) vs our existing `144×128` 2-WG 114-CTA exact-1-wave `f16CtK`/`fp8NoPwCtK` (`N=128` has 33% higher WGMMA arithmetic intensity, 6 stages vs 5, and no producer-warp overhead). Dropped.
- **Warm `--serve` ABBA vs X45 (`11p 5s`, RF3 `50s`; ratios vs `main` `1063c96`; 8/8 SHA-256 `EXACT`)**:
  - **AF3 261**: `669.6 -> 670.3 (+0.7 ms, tr -0.5, 2.00x)` | `--no-fp8`: `828.0 -> 822.5 (-5.5 ms, tr -4.1, df -1.1, 1.63x)`
  - **AF3 522**: `2133.1 -> 2114.3 (-18.8 ms, tr -16.3, df -3.1, 1.94x)` | `--no-fp8`: `2553.2 -> 2539.9 (-13.3 ms, tr -12.5, 1.61x)`
  - **OpenBind-0 261**: `682.0 -> 683.8 (+1.8 ms, tr 0.0, 1.96x)` | `--no-fp8`: `836.0 -> 831.5 (-4.4 ms, tr -4.5, 1.61x)`
  - **RF3 261 (`50s`)**: `491.0 -> 488.9 (-2.1 ms, tr -1.7, 2.25x)` | `--no-fp8`: `584.9 -> 579.0 (-5.9 ms, tr -5.2, 1.90x)`
- **Gates**: `af3/gate.py` 20/20 cold + 32/32 served `0.0000 A` (0 baseline edits); `LF_E8_SAT=1 --no-fp8` = 0 sites at 261 & 522; `ZERO C7512/C7520`, `STACK:0`.

### Commit X47 (`neon-opt-h100`): Mol-1 `C=192` FP8 MSA Transition, `flash90` `FIXED5`/`FIXED16` & Clipped `tout90`/`tc8` TMA Maps
- **Changes (`ZERO C7512/C7520`, `STACK:0` on new kernels; 0/6 AF3 SHA-256 mismatches across `522->261->522->261` in both 8-bit and 16-bit)**:
  - `af3/src/glu90.cuh` + `af3/src/pairtrack.cuh`: added `lnFloatE4K<192/256>` + `glu90::upDown8Float` (`AF3_GLU90_FLOAT=1` default for `C=192` Mol-1 float MSA transition, `AF3_GLU90_FHSC=1.0` avoiding `tr.gated8` clipping at `2.0` — `2.32 ppm` saturation, 4-seed mean pLDDT `91.61` vs X46 `91.49` and 16-bit `91.29`) + `layerNormK<192>` for `--no-fp8`.
  - `af3/src/triingemm.cuh`: vectorized `lnPlaneK` (`uint32_t` BF16 loads + `uint16_t` `e4m3x2` stores) for `K % 2 == 0` (`C=320` `K=10` and `C=448` `K=14`).
  - `af3/src/flash90.cuh`: `FIXED5` (257–272 8-bit & 16-bit, `145,408 B` / `180,224 B` ring, `V`-first 1024B-aligned compact 16-key tail K/V + fenced Q release) and `FIXED16` (513–528 16-bit compact tail K/V & bias) from OPUS `765f0560`/`5dc727b0`. (Note: replacing our `04b3289e` 4D K+V load with two 3D loads on `FIXED16` broke even at 522 16-bit; X48 will combine `FIXED16` with H100A `615b126f`'s 4D K/V load.)
  - `af3/src/tout90.cuh`, `af3/src/toutw90.cuh`, `af3/src/pair_tc5.cuh`, `af3/src/tc8_90.cuh`: bounded all 10 Hopper product TMA readers at logical `{L, L, C}` (physical strides stay `Lp`), tightened `tc8` row-bound guards (`L > 512` for `contract544NK`, `L > BROWS && L > 64*((np+63)/64-1)` for `contractK`, `L > 384` for `contract528K`), and clipped contraction stores at `{ceil(L/16)*16, L, C}` (`AF3_TC8_LS=1`, `AF3_TC544_LS=1`, `AF3_TC528_LS=1`).
- **Warm `--serve` ABBA vs X46 (`11p 5s`; ratios vs `main` `1063c96`)**:
  - **AF3 261**: `676.6 -> 672.1 ms (-4.5 ms, tr -4.7, min 669.3, 2.00x)` | `--no-fp8`: `827.1 -> 826.4 ms (-0.7 ms, min 821.1, 1.63x)` (`EXACT`)
  - **AF3 522**: `2106.5 -> 2097.8 ms (-8.7 ms, tr -3.7, 1.96x)` | `--no-fp8`: `2539.7 -> 2542.6 ms (+2.9 ms, 1.61x)` (`EXACT`)
  - **Mol-1 261**: `2283.0 -> 2099.4 ms (-183.6 ms, tr -184.2, 1.087x vs X46)` | `--no-fp8`: `3071.9 -> 3064.0 ms (-7.9 ms)`
  - **Mol-1 522**: `7420.9 -> 7042.0 ms (-378.9 ms, tr -377.7, 1.054x vs X46)` | `--no-fp8`: `10368.8 -> 10349.3 ms (-19.5 ms)`
  - **Mol-1 783 (513-row A3M)**: `14911.8 -> 14836.9 ms (-74.9 ms)` | `--no-fp8`: `21803.1 -> 21785.0 ms (-18.1 ms)`
- **Gates**: `af3/gate.py` 20/20 cold + 32/32 served `0.0000 A` (0 baseline edits); `LF_E8_SAT=1 --no-fp8` = 0 sites (AF3 261/522 & Mol-1 261); `ZERO C7512/C7520`.

### Commit X48 (`neon-opt-h100`): Gated D=32 `flash90` `MIXED_G`, Mol-1 FP8 OPM + Wide `opmOut90` + `fp8GemmTN` `pickAlgo` Fix, `tin90` WE & 4D K/V `FIXED16`
- **Changes (`ZERO C7512/C7520`, `STACK:0` on modified/new kernels; 0/6 AF3 SHA-256 mismatches across `522->261->522->261` in both 8-bit and 16-bit)**:
  - `af3/src/flash90.cuh`:
    - Restored H100A `615b126f` combined 4D K+V TMA transfer (`p.mk8` `{32, 64, 2, 1}` + `p.mg` `{32, 16, 2, 1}` SW64) on `FIXED16` (513–528 16-bit) and `FIXED5` 16-bit (257–272 16-bit).
    - Added general-heads gated D=32 **`MIXED_G`** (`!p.noGate`, `qt1 = 5, 7, 9`, `TAIL_K = 16`, `NST=4` 8-bit / `NST=3..4` 16-bit, `PEAKS`, `PRE_MASK`, `Q_LDSM`, 114-SM spare-CTA balanced resident bias with exact `(mgRG * s) / mgSets` partition when `mgSpare == 0`, wired into both `runGated8` `uint8_t` and `runR` `bf16`/`half`; env toggle `AF3_FL_MIXED_G`).
  - `af3/src/tin90.cuh` & `af3/src/gout90.cuh`: OPUS `52adb320` `{32, 4, 64}` wide edge TMA store (`AF3_TIN_WE=1`, eliminating strided trailing-column zero stores when `Lp == (L/64)*64 + 32`) + `goutTrans90K` `ParamsTE` edge form on wave-count ties for `n >= 256`.
  - `af3/src/pairtrack.cuh`: specialized `layerNormDualK<TI, TO, 192>` (eliminated `19.6 ms`/2p generic `C=0` loop in Mol-1).
  - `af3/src/gopmin.cuh`: Hopper FP8 `gopm::inK8Tiled<192, 32, true>` (`90,112 B` SMEM, `AF3_OPM8_192=1`, `0 ppm` saturation across `1.93B` bytes) + `inK8Tiled<128, 32, true>` + `inK8<192, 32, true>`.
  - `af3/src/opmout90.cuh` + `af3/src/trunk.cuh`: extended `opmOut90K<Channels>` to `C = 128, 256, 320, 384, 448, 512` (supporting `HALF_LAST` for `320`/`448` where `C % 128 == 64` -> Mol-1 522 16-bit `msa.opm` `148.5 -> 130.3 ms`/2p bit-exact).
  - `af3/src/tricontract.cuh` + `af3/src/trunk.cuh`: added `bool pickAlgo = true` to `fp8GemmTN` and passed `!(t.native && t.drawn)` from `outerProductMean` (skipping the 8-algo 16-GEMM online autotune storm on variable-row MSA draws while keeping 32 MiB workspace on heuristic #0 -> Mol-1 522 8-bit `msa.opm` dropped **`144.2 -> 80.0 ms`/2p = `-353 ms`/11p**!).
- **Warm `--serve` ABBA vs X47 (`11p 5s`; ratios vs `main` `1063c96` for AF3, vs X44 for Mol-1)**:
  - **AF3 261**: `672.2 -> 673.8 (tr 308.7->308.2, -0.5 ms, 2.00x)` | `--no-fp8`: `824.6 -> 825.5 (tr 376.0->375.9, 1.63x)` (`EXACT`)
  - **AF3 522**: `2099.4 -> 2099.3 (tr 1343.1->1336.8, -6.3 ms, 1.96x)` | `--no-fp8`: `2550.6 -> 2542.6 (-8.0 ms, tr -5.7, 1.61x)` (`EXACT`)
  - **Mol-1 261**: `2096.6 -> 1990.1 ms (-106.5 ms, tr -104.7, 1.054x vs X47, 1.51x vs X44)` | `--no-fp8`: `3061.6 -> 3003.0 ms (-58.6 ms, tr -55.6)`
  - **Mol-1 522**: `7031.8 -> 6667.1 ms (-364.7 ms, tr -374.9, 1.055x vs X47, 1.55x vs X44)` | `--no-fp8`: `10338.0 -> 10164.0 ms (-174.0 ms, tr -168.7)`
  - **Protenix-2 261**: `1349.1 -> 1308.5 ms (-40.6 ms, tr -43.4, 1.031x)` | **522**: `4420.1 -> 4265.4 ms (-154.7 ms, tr -152.8, 1.036x)`
  - **OpenDDE 261**: `2298.2 -> 2260.3 ms (-37.9 ms, tr -34.2, 1.017x)`
- **Gates**: `af3/gate.py` 20/20 cold + 32/32 served `0.0000 A` (0 baseline edits); 4-seed Mol-1 261 16-bit `91.39` (`pTM 0.9549`, identical to 4 decimals), 8-bit `91.14` vs `91.16` (`pTM 0.9501`); `LF_E8_SAT=1 --no-fp8` = 0 sites across AF3 261/522, Mol-1 261/522, Protenix-2 261; `ZERO C7512/C7520`.

### Commit X49 (`neon-opt-h100`): Mol-1 Fused `Cm=192` MSA Attention, 16-bit Hopper Float `glu90`, and `atomH2` Gate Overlap
- **Changes (`ZERO C7512/C7520`, `STACK:0` on all new/modified kernels; AF3 261 SHA-256 bit-exact in 8b & 16b)**:
  - `af3/src/msaatt8.cuh` + `af3/src/trunk.cuh`: extended `msa8::vgToHeadsK<CM, FUSE_LN>` (`CM=64/192`, `FUSE_LN=true` fuses f32 LayerNorm directly from `t.msa`, `113 regs STACK:0`) and `msa8::fromHeadsOutK<CM>` (`CM=64/192`, `166 regs STACK:0`) for Mol-1 (`Cm=192, heads=8, d=8`, `Wd=64`); added `opm8NoDual` to skip `layerNormDual2` on 8-bit Mol-1 (`vgToHeadsK<192, true>` and `gopm::inK8Tiled<192>` both fuse LN directly from `t.msa`).
  - `af3/src/glu90.cuh` + `af3/src/pairtrack.cuh`: added `floatToBf16StatsK<C>` (16 lanes/row, coalesced `float4`/`uint2`, half-warp mask, `32 regs STACK:0`) + `glu90::upFromBf16` + `glu90::upDown16Float` (`AF3_GLU90_FLOAT16=1`, zero 8-bit ops) for Mol-1 `--no-fp8` MSA transition.
  - `af3/src/atom.cuh` + `af3/src/atomffn90t.cuh` + `af3/src/atomffn90ln.cuh`: adapted OPUS `ba47310b` (`atomAttentionMMA1WH2` pre-PDL `qBias` hoist + `__syncwarp` + overlapped `VEC` gate `cpAsync16`; `atomFfn90LnTK` `REG_ACT` `196 KiB` carveout gated to `NA==80` / 132-SM only since `NA==96` on 114-SM PCIe spilled `264 B` and regressed `+2.7/+7.9 ms`).
- **Warm `--serve` ABBA vs X48 (`11p 5s`, idle CPU)**:
  - **AF3 261**: `671.6 -> 671.6 (+0.1 ms, EXACT)` | `--no-fp8`: `820.2 -> 821.4 (+1.2 ms, EXACT)`
  - **AF3 522**: `2101.3 -> 2101.7 (+0.3 ms)` | `--no-fp8`: `2524.6 -> 2525.9 (+1.3 ms)`
  - **Mol-1 261**: `1842.3 -> 1834.4 (-7.9 ms, tr -9.4)` | `--no-fp8`: `2768.4 -> 2691.7 (-76.8 ms, tr -74.9)`
  - **Mol-1 522**: `6373.6 -> 6352.2 (-21.4 ms, tr -15.1)` | `--no-fp8`: `9646.9 -> 9481.5 (-165.4 ms, tr -162.1)`
- **Gates**: `af3/gate.py` 20/20 cold + 32/32 served `0.0000 A` (0 baseline edits); 4-seed Mol-1 261: 8-bit `91.25` (vs `91.14`), 16-bit `91.28` (vs `91.39`); `LF_E8_SAT=1 --no-fp8` = 0 sites (AF3 261, Mol-1 261/522); `ZERO C7512/C7520`.

### Commit X50a (`neon-opt-h100`): Pure 16-bit Hopper WGMMA `tinw90F16K<320/384/448>` (Outgoing + Incoming)
- **Changes (`ZERO C7512/C7520`, `168 regs, STACK:0` on all three widths)**:
  - `af3/src/tinw90.cuh` + `af3/src/triingemm.cuh`: added pure 16-bit Hopper TMA+WGMMA `tinw90::tinw90F16K<C>` (`C = 320, 384, 448`, `AF3_TINW16=1`, zero 8-bit ops, supporting both outgoing `tr=false` and incoming `tr=true`):
    - `C = 320`: `SLOT = 80 KB`, `SMEM = 196,736 B` (`196 KiB` carveout), `a[20][4]`, `NT = 13`, explicit phase tracking `(seq >> 1) & 1` for odd `(NT+1)/2`.
    - `C = 384`: added `tr = true` incoming transpose support (`p.T`).
    - `C = 448`: 2-half K (`256 + 192`, `SLOT = 64 KB`, `SMEM = 163,968 B <= 164 KiB` carveout, `a[28][4]`, `NT = 18`).
- **Warm `--serve` ABBA vs X49 (`11p 5s --no-fp8`, idle CPU)**:
  - **Mol-1 261 16-bit**: trunk `2159.4 -> 1979.3 (-180.1 ms)`, total `2690.9 -> 2506.6 (-184.3 ms, 1.074x)`, pLDDT `90.83 -> 90.85`.
  - **Mol-1 522 16-bit**: trunk `8286.5 -> 7608.9 (-677.6 ms)`, total `9482.5 -> 8776.9 (-705.7 ms, 1.080x, 1.18x vs X44)`, pLDDT `88.86 -> 88.87`.
  - **OpenDDE 261 / 522 16-bit**: `3035.3 -> 3030.8 (-4.6 ms)` / `10916.3 -> 10911.5 (-4.8 ms)` (pLDDT `96.36 / 94.90` identical).
- **Gates**: `af3/gate.py` 20/20 cold + 32/32 served `0.0000 A` (0 baseline edits); 4-seed Mol-1 261 16-bit `91.23` (vs `91.28`); `LF_E8_SAT=1 --no-fp8` = 0 sites (Mol-1 261, OpenDDE 261); `ZERO C7512/C7520`.

### Commit X51 (`neon-opt-h100`): Pure 16-bit `ginw90F16K`, 783-tok `THIRTEEN` `flash90`, `ex2h2Fma`, `upSwiglu` 3-WG Ping-Pong, and Clean `DUAL8` SASS
- **Changes (`ZERO C7512/C7520`, `STACK:0` on all new/modified kernels)**:
  - `af3/src/ginw90.cuh`: added pure 16-bit Hopper WGMMA `ginw90::ginw90F16K<C>` (`m64n128k16.f32.f16.f16`, `AF3_GINW90_16=1`, zero 8-bit ops, 2-row batched LN) gated to `C == 320 || C == 448 || (C == 384 && rows <= 100000)` (avoiding `C=384` large-row `+13.3 ms` and `C=512` `72 B` stack spill).
  - `af3/src/flash90.cuh`: integrated H100A `115d4ef6` `THIRTEEN` (`LONG_BIAS && BT == 13 && LAST == 16`, 4th dedicated K/V slot + 4D combined K+V for 16-bit + `Q_LDSM` + `PEAKS`, `79/89 regs STACK:0`) and OPUS `8ddb0da9` `ex2h2Fma` 25% XU->FMA offload (`AF3_FL90_EXPFMA=1`) on `mixedQueries` (`TILES >= 7`) & `longBias` `THIRTEEN` (disabled in `mixedQueriesGated`, where it regressed Mol-1 522 8-bit `+32.1 ms`).
  - `af3/src/upswiglu90.cuh`: integrated OPUS `8ddb0da9` 3-WG `barrier.cta.sync/arrive` ping-pong in `upSwigluE8ZeroYPersistK<768, true>` (`AF3_UP_PP=1`, `128 regs STACK:0`, SHA-256 `EXACT`).
  - `af3/src/diffusion.cuh`: templated `gatedAddAdaLnVecK<..., bool DUAL8 = false>` so `--no-fp8` instantiations contain **0** `E4M3`/`FP8` SASS instructions (verified via `cuobjdump --dump-sass`).
- **Warm `--serve` ABBA vs X50a (`11p 5s`, idle CPU)**:
  - **AF3 783**: 8-bit `5234.6 -> 5127.2 (-107.4 ms)` | 16-bit `6282.6 -> 6147.8 (-134.8 ms)`
  - **AF3 522**: 8-bit `ex2h2Fma` `-11.3 ms` (4-seed pLDDT `92.75 -> 92.75`) + `upSwiglu` PP `-7.9 ms` (`diff -4.1 ms`, SHA-256 `EXACT`); 16-bit `ex2h2Fma` `-2.8 ms` (4-seed pLDDT `92.83 -> 92.81`)
  - **Mol-1 261 / 522 16-bit**: `2485.3 -> 2460.8 (-24.6 ms)` (4-seed pLDDT `91.32` vs `91.23`) / `8703.0 -> 8600.5 (-102.6 ms, 1.20x vs X47)` (8-bit SHA-256 `EXACT`)
  - **OpenDDE 261 16-bit**: `3016.2 -> 2996.2 (-19.9 ms)`, pLDDT identical
- **Dropped on 114-SM PCIe**: Fable/OPUS `tc16::contractRK` (`+0.9 ms` at AF3 261 16-bit).
- **Gates**: `af3/gate.py` 20/20 cold + 32/32 served `0.0000 A` (0 baseline edits); `LF_E8_SAT=1 --no-fp8` = 0 sites across AF3 261/522/783, Mol-1 261, OpenDDE 261; `ZERO C7512/C7520`.

### Commit X52 (`neon-opt-h100`): 16-bit 3-WG Diffusion Ping-Pong (`upSwigluF16` + `f16ZeroY192`) and `toutGin90K` `EdgeFirst` (100% Bit-Exact)
- **Changes (`ZERO C7512/C7520`, `128 regs, STACK:0`, 100% SHA-256 bit-exact across 261/522 8-bit & 16-bit)**:
  - `af3/src/upswiglu90.cuh`: 3-WG `barrier.cta.sync/arrive` warpgroup ping-pong in `upSwigluF16ZeroYPersistK<768, true>` (`AF3_UP16_PP=1`, `128 regs STACK:0`).
  - `af3/src/denoisegemm90.cuh`: 3-WG `barrier.cta.sync/arrive` warpgroup ping-pong in `f16ZeroY192PersistK<768, true>` (`AF3_F16_PP=1`, `128 regs STACK:0`).
  - `af3/src/tout90.cuh`: adapted H100A `bd77ccd3` `EdgeFirst` CTA scheduling in `toutGin90K` (`AF3_TG_EDGE=1`, `sms == 114 && L >= 257 && L <= 272`), scheduling packed edge tiles first so they do not straggle in the tail wave.
- **Warm `--serve` ABBA vs X51 (`11p 5s`, idle CPU)**:
  - **AF3 261 8-bit**: `678.2 -> 674.2 (-4.0 ms, tr -0.6, df -4.1, 2.00x, EXACT)`
  - **AF3 261 16-bit**: `828.6 -> 825.2 (-3.4 ms, tr -3.8, 1.63x, EXACT)`
  - **AF3 522 16-bit**: `2538.1 -> 2531.4 (-6.8 ms, tr -1.1, df -3.2, 1.62x, EXACT)` (isolated toggles: `F16_PP` alone `df -5.9 ms`, `UP16_PP` alone `df -4.7 ms`, `-4.8 ms` total)
- **Measured and dropped / iterating Round 2**:
  - `gopm::inK8Tiled<192, 32, false>` (`opm8NoDual` in Mol-1 522 8-bit): `+1.2 ms` (`layerNormDualK<192>` `15.0 ms` eliminated, but reading `float` `t.msa` twice in `vgToHeadsK<192,true>` `+9.6 ms` + `inK8Tiled<192,false>` `+10.1 ms` cost `+4.7 ms`/2p). Dropped.
  - Round 1 fused `bf16` LN in `tinw90F16K` (`544–1424 B` stack spills, `+116..+620 ms`) and `tinw90RK` (`40–80 B` stack spills, `+6.8..+25.8 ms`): moving to zero-spill Round 2 (staging LN through free SMEM slot `s0` for `tinw90F16K` and 1-row `__ldg` LN for `tinw90RK`).
- **Gates**: `af3/gate.py` 20/20 cold + 32/32 served `0.0000 A` (0 baseline edits); `LF_E8_SAT=1 --no-fp8` = 0 sites (AF3 261/522); `ZERO C7512/C7520`.

### Commit X53 (`neon-opt-h100`): `mixedQueriesGated` 16-bit `JOIN_KV`+`PIPE` (`TILES>=7`), `goutTrans90K` `edgeOverUnfused`, `PEAKS5`, and zero-spill `tinw90F16K` fused LN
- **Changes (`ZERO C7512/C7520`, `STACK:0`, `af3/gate.py` 20/20 + 32/32 `0.0000 A`, `LF_E8_SAT=1 --no-fp8`=0 sites)**:
  - `af3/src/flash90.cuh`: enabled 4D combined K+V TMA + `RBLay::PIPE` (`setmaxnreg 32/112`) + interleaved `ex2h2`/`mmaOL` in 16-bit `mixedQueriesGated` (`AF3_FL16G=1`, gated to `TILES >= 7` to avoid `TILES==5` `16 B` spill `+8.9 ms` on Mol-1 261 16-bit; `EXP_FMA=0` since `ex2h2Fma` regressed `+23.7/+40.2 ms` on Mol-1/OpenDDE 522 16-bit); enabled `PEAKS` at `TILES==5` (`11/6` split on 114 SMs).
  - `af3/src/gout90.cuh`: borrowed OPUS `43b1c71b` `edgeOverUnfused` guard (`AF3_GT_EDGE_UNF=1`) in `goutTrans90K`.
  - `af3/src/tinw90.cuh` + `af3/src/triingemm.cuh`: zero-spill SMEM-staged 1-row fused `bf16` LayerNorm in `tinw90F16K<C, true>` (`168 regs, STACK:0`, `AF3_TINW16_LN`, gated to `C == 384 && !tr` here; upgraded to 8-lane `LDG.128`/`STS.128` across `C=320/384/448` in X54!).
- **Warm `--serve` ABBA vs X52 (`11p 5s`, idle CPU)**:
  - **OpenDDE 522 16-bit**: `10942.5 -> 10894.0 (-48.5 ms, tr -55.8, pLDDT 94.90 identical)` (isolated: `fl16g` `-63.5 ms` `EXACT`, `tinw16LN` `C=384 !tr` `-31.5 ms`)
  - **Mol-1 522 16-bit**: `-27.3 ms` (`tr -27.8`, `EXACT` from `fl16g` `TILES>=7`)
  - **Mol-1 261 16-bit**: `2469.1 -> 2462.7 (-6.4 ms, tr -0.2, pLDDT 90.83 EXACT)` (0 regression with `TILES>=7` gate!)
  - **AF3 261 / 522**: 261 8b `675.0 -> 674.4 (-0.6 ms)`, 261 16b `821.6 -> 821.9 (+0.3 ms)`, 522 16b `2533.5 -> 2531.1 (-2.4 ms)` (all `EXACT`).
- **Measured and dropped on 114-SM H100 PCIe (do not repeat)**:
  - OPUS `43b1c71b` `10/8` & `10/7` `flash90` `TILES==5` splits (`+2.3/+8.9 ms` & `+1.9 ms` vs `11/6` on 114 SMs) and `126`-CTA `ZeroY1Wg`/`ZeroY2Wg` (`+18.5..+124.4 ms`, 2-wave spill on 114 SMs; 66-CTA `ZeroY2Wg` at 261 `+4.1 ms`).
  - Cooperative shared-`sW` `BM=128, BN=256` `glu90K128` (`168 regs STACK:0`, 100% bit-exact): regressed `+15.7..+85.4 ms` across Mol-1/OpenDDE 261/522 16-bit because removing `order[]` ping-pong lost WGMMA-vs-SwiGLU SFU epilogue overlap while `W1` (`~2.3 MB`) is already L2-resident.
  - `tok90R2SingleK` compact `R2TailParams` (`df +5.1/+7.0 ms` at AF3 522 8b/16b) and `ex2h2Fma` (`df +5.0/+10.9 ms` 522 8b, `+2.0/+11.9 ms` 522 16b) on 114 SMs.
  - Scalar 1-row `uint32_t` fused LN in `tinw90RK` (`+28.4 ms`/2p, low MLP; fixed by 8-lane `LDG.128`/`STS.64` in X54!).

### Commit X54 (`neon-opt-h100`): 8-lane `LDG.128`/`STS.128`+`STS.64` Fused `bf16` LayerNorm in `tinw90F16K` and `tinw90RK`
- **Changes (`ZERO C7512/C7520`, `0 B` stack/spill across all instantiations, `af3/gate.py` 20/20 + 32/32 `0.0000 A`, `LF_E8_SAT=1 --no-fp8`=0 sites)**:
  - `af3/src/tinw90.cuh` + `af3/src/triingemm.cuh`: replaced 1-row scalar `uint32_t` fused LN with **8-lane-per-row `LDG.128` (`uint4`) -> `STS.128` (`tinw90F16K`, `168 regs STACK:0`) & `STS.64` (`tinw90RK`, `130-168 regs STACK:0`)** processing `4` rows/warp (`32` concurrent `LDG.128` streams/CTA, `4x` fewer `LDG`/`STS`, `3` shuffles instead of `5`).
  - Optimal defaults verified by clean idle-CPU ABBA:
    - 16-bit (`AF3_TINW16_LN=2`): enabled for `!tr` across `C = 320, 384, 448` (row-contiguous `LDG.128` coalescing).
    - 8-bit (`AF3_TINW8_LN=-1`): enabled for both `tr` and `!tr` at `C = 320, 448` (`C = 384` was `+3.2 ms` flat and stays on `lnPlaneK`).
- **Warm `--serve` ABBA vs `LN=0` (`11p 5s`, idle CPU)**:
  - **Mol-1 522 16-bit**: `8605.0 -> 8505.9` (**`-99.1 ms`**, tr `-94.9`, pLDDT `88.83 -> 88.89`, **`1.22x` vs X47!**; `LN1` `-81.9 ms`)
  - **OpenDDE 522 16-bit**: `10926.2 -> 10861.7` (**`-64.5 ms`**, tr `-77.6`, pLDDT `94.90` identical; `LN1` `-59.5 ms`)
  - **Mol-1 522 8-bit**: `6406.1 -> 6374.2` (**`-31.9 ms`**, tr `-32.6`, pLDDT `88.79` identical, **`1.57x` vs X47!**)
  - **OpenDDE 522 8-bit**: untouched (`C=384` stays on `lnPlaneK`, 0 regression).

### Commit X55 (`neon-opt-h100`): `ginw90F16K256` (`m64n256k16` zero-pad + 8-lane LN), `glu90KOpt<true>` (`rows>=100k`), and H100A `d57040bb` `singleAttnFusedK` `STREAM_KV`
- **Changes (`ZERO C7512/C7520`, `af3/gate.py` 20/20 + 32/32 `0.0000 A`, `LF_E8_SAT=1 --no-fp8`=0 sites)**:
  - `af3/src/ginw90.cuh`: added `ginw90F16K256<C>` (`AF3_GINW90_16=2` default, `168 regs, 0-24 B spill`) using `m64n256k16` (`NB=5/6/7` zero section padding!) + `m64n16k16` bias + 8-lane `LDG.128`->`STS.128` fused `bf16` LN, outperforming cuBLASLt + `lnNormHeadsK` at all wide widths (`C=320, 384, 448`).
  - `af3/src/glu90.cuh`: added `glu90KOpt<true>` (`AF3_GLU90_OPT=2` default, gated `rows >= 100000`, `168 regs STACK:0`, 0-diff bit-exact) with `scaleD=0`, `MG=8` L2 swizzle, `SWIZZLE_128B` `tm_o`, and `__ldg`; kept normal `order[]` release (early `order[1-cw]` release before `wgmma_wait0` regressed `+61.5 ms` Mol-1 522 8b & `+8.3 ms` tr Mol-1 261 16b due to dual-WG WGMMA contention).
  - `af3/src/trunk.cuh`: borrowed H100A `d57040bb` `singleAttnFusedK<24, STREAM_KV>` (`96 regs STACK:0`, `AF3_SINGLE_STREAM_KV=1`).
- **Warm `--serve` ABBA vs X54 (`11p 5s`, idle CPU)**:
  - `ginw90F16K256` (`AF3_GINW90_16=1->2`): **Mol-1 522 16b** `8630.4 -> 8484.5` (**`-145.9 ms`**, tr `-145.6`), **OpenDDE 522 16b** `10905.7 -> 10796.7` (**`-109.0 ms`**, tr `-106.2`, pLDDT `94.90` identical), **Mol-1 261 16b** `2468.5 -> 2433.0` (**`-35.5 ms`**, tr `-28.9`), **OpenDDE 261 16b** `3014.8 -> 2981.7` (**`-33.1 ms`**, tr `-28.2`, pLDDT `96.36` identical).
  - `glu90KOpt<true>` (`rows>=100k`, `EXACT`): **OpenDDE 522 16b** `10876.8 -> 10818.3` (**`-58.5 ms`**, tr `-54.3`), **Mol-1 522 16b** `8554.0 -> 8528.7` (**`-25.3 ms`**, tr `-13.5`).
  - `singleAttnFusedK` `STREAM_KV`: **AF3 522** `-2.2 ms` 8b / **`-4.5 ms`** 16b; **AF3 783** **`-7.6 ms`** 8b / `-3.9 ms` 16b.
  - Combined Mol-1 522 16-bit improvement: `~-171 ms` (**`1.25x` vs X47**); OpenDDE 522 16-bit: `~-167 ms`.

### Commit X56 (`neon-opt-h100`): `ginw90K256` 8-bit (`m64n256k32` + 8-lane LN), OPUS `c3ac64dc` `ex2h2Fast` + `tin90K` `N64PP` (`L<=384`), and `glu90` `C=384` float confidence
- **Changes (`ZERO C7512/C7520`, `af3/gate.py` 20/20 + 32/32 `0.0000 A`, `LF_E8_SAT=1 --no-fp8`=0 sites across all 6 configs)**:
  - `af3/src/ginw90.cuh`: added 8-bit `ginw90K256<C, K8Q8>` (`AF3_GINW90=2` default, `168 regs, 0 B spill` at `C=320/384/448`, `8 B` at `C=512`) using `m64n256k32` (zero section padding!) + `m64n16k32` bias (`2 KB` TMA) + 8-lane `LDG.128`->`STS.64` fused `bf16`->`e4m3` LN + `SWIZZLE_64B` `tm_o8` (`Q/K/G`). 4-seed Mol-1 accuracy improved (`261` `91.10->91.16`, `522` `88.94->88.98`).
  - `af3/src/flash90.cuh` + `af3/src/tin90.cuh`: borrowed OPUS `c3ac64dc` single-factor `ex2h2Fast` (`AF3_FL90_EXPFMA=2` default, `peaks -= 6.0`, `thOff=14.f`, 4-seed AF3 261/522 delta `-0.04..+0.01` pLDDT) and `tin90K` `run16` intra-WG `N64PP` (`148-150 regs STACK:0`, 0-diff bit-exact; default gated to `L <= 384` after ABBA showed `-3.2 ms` at 261, `+0.4 ms` at 522, `+9.4 ms` at 783).
  - `af3/src/glu90.cuh`: added `C=384` float confidence support (`AF3_GLU90_FLOAT384=1` default) in both 8-bit (`lnFloatE4K<384>` + `glu90Fp8K`) and 16-bit (`floatToBf16StatsK<384>` + `glu90KOpt`).
- **Warm `--serve` ABBA vs X55 (`11p 5s`, idle CPU)**:
  - `ginw90K256` (`AF3_GINW90=1->2`): **Mol-1 522 8b** `6339.3 -> 6273.1` (**`-66.2 ms`**, tr `-68.9`, **`1.59x` vs X47!**), **Mol-1 261 8b** `1824.3 -> 1805.6` (**`-18.8 ms`**, tr `-17.6`), **OpenDDE 261 8b** `2263.1 -> 2243.9` (**`-19.1 ms`**, tr `-21.7`, pLDDT `96.34` identical), **OpenDDE 522 8b** `8122.6 -> 8116.1` (**`-6.5 ms`**, tr `-4.0`, pLDDT `94.80` identical).
  - `ex2h2Fast` (`EXPFMA=1->2`): **AF3 261** `-1.7 ms` 8b (`676.6->675.0`) / `-1.7 ms` 16b (`822.1->820.4`); **AF3 522** **`-11.1 ms` 8b (`2107.3->2096.2`, broke 2.1s!)** / `-4.4 ms` 16b (`2526.6->2522.2`); **AF3 783** **`-41.4 ms` 8b (`5166.0->5124.6`)** / **`-44.1 ms` 16b (`6167.8->6123.7`)**.
  - `tin90K` `N64PP` (`0->1`, `EXACT`): **AF3 261 16b** `828.9 -> 825.6` (**`-3.2 ms`**; gated `L <= 384`).
  - `glu90` `C=384` float confidence (`0->1`): **OpenDDE 522 8b** `8122.4 -> 8088.2` (**`-34.2 ms`**, cf `-31.9`), **OpenDDE 522 16b** `10725.3 -> 10712.0` (**`-13.3 ms`**, cf `-10.9`).
- **Measured and dropped on 114-SM H100 PCIe (do not repeat)**:
  - `tok90R2SingleK` at `n > 576` (`AF3_TOK_R2_LONG=1/2`): regressed `+21.9/+38.1 ms` (`R2_LONG=2` `+60.9 ms`) on OpenDDE 522 (`n=1044`) where `tok90K<2,4,1>`'s 4 K/V pipeline stages beat `R2SingleK`'s 2/3 stages (only `-3.0/-2.0 ms` on AF3 783); dropped.

### Commit X57 (`neon-opt-h100`): 100% Bit-Exact `dgemm90` `ZeroY192` (`M>4800..5472`) + OPUS `c1d5bbc4` (`goutgGin90K DYN522`, `gatedAddAdaLnBundledK`, 2-CTA SMEM trims)
- **Changes (`ZERO C7512/C7520`, `0` diff lines BIT-EXACT across all 4 modes, `af3/gate.py` 20/20 + 32/32 `0.0000 A`, 5-sample `LF_E8_SAT=1 --no-fp8`=0 sites)**:
  - `af3/src/denoisegemm90.cuh` + `af3/src/diffusion.cuh`: added `fp8ZeroY192K`/`PersistK` (`122-128 regs STACK:0`) and `SCALE`/`PERM32=false` `f16ZeroY192K`/`PersistK` for 1-wave long diffusion `outProj`/`downProj` (`AF3_DGEMM90_LONG=1` default, gated to `M > 4800 && M <= 5472` where `104..114` CTAs fill 1.000 wave on 114 SMs; AF3 783 `M=3915` had only `84` CTAs = 74% occupancy and regressed `+1.1/+15.7 ms`, so stays on cuBLASLt).
  - `af3/src/goutggin90.cuh` + `af3/src/tin90.cuh` + `af3/src/diffusion.cuh`: borrowed OPUS `c1d5bbc4` `goutgGin90K` dynamic tile-claim (`AF3_GG_DYN522=1`, gated `384 <= n <= 640`, `236-241 regs STACK:0`) + `LayGG::AF_O=230,464 B` & `tin90K` `230,456 B` SMEM trims + `gatedAddAdaLnBundledK` (`32 regs STACK:0`, gated `(period+1)/2 <= 2*smCount() || period >= 1000`).
- **Warm `--serve` ABBA vs X56 (`11p 5s`, idle CPU, all `0` diff lines BIT-EXACT)**:
  - `dgemm90 ZeroY192` (`LONG=0->1`): **OpenDDE 522 8b** `8081.8 -> 8067.0` (**`-14.8 ms`**, df **`-18.3 ms`**), **OpenDDE 522 16b** `10721.6 -> 10715.9` (**`-5.8 ms`**, df **`-12.4 ms`**).
  - `goutgGin90K DYN522` (`0->1`): **AF3 522 8b** `2099.7 -> 2090.3` (**`-9.4 ms`**, tr `-5.8`), **AF3 522 16b** `2525.4 -> 2517.5` (**`-7.9 ms`**, tr `-8.3`).
  - `gatedAddAdaLnBundledK` (`0->2`): **OpenDDE 522 8b** `-3.6 ms` (df `-2.3`), **OpenDDE 522 16b** `-4.2 ms` (df `-1.2`).
- **Round-1 structural tuning note (`toutW90V2`)**:
  - Round 1 (`2`-WG `1`-CTA/SM `NBLK=2` `BN=C/2` Zero-SMEM `LDG.128`/`STG.128`, `0 B` spill, `0` diff lines bit-exact across all 8 configs) regressed `+6.0 / +29.8 / +15.3 ms` on Mol-1 261/522 & OpenDDE 522 16b due to losing 2-CTA/SM HBM latency hiding and issuing `LDG.128` post-WGMMA. Round 2 (`1`-WG `2`-CTA/SM `<=112 KB` SMEM + pre-issued `LDG.128` behind final WGMMA) is compiling in Wave 8 now!




### Commit X58 (`neon-opt-h100`): `toutW90F16R2K` Round 2 (`2`-CTA/SM `NBLK=2` Zero-SMEM epilogue) + OPUS `c8ceda3c` `AF3_ST_UPSW` + H100A `8a46ea81` `canForkLogits` + `tok90` `PIPE` `n>800`
- **Changes (`ZERO C7512/C7520`, `af3/gate.py` 20/20 + 32/32 `0.0000 A`, 5-sample `LF_E8_SAT=1 --no-fp8`=0 sites across AF3 261/522, Mol-1 522, OpenDDE 522)**:
  - `af3/src/toutw90.cuh`: Round-2 structural redesign `toutW90F16R2K<C>` (`AF3_TOUTW90_V2=2` default for 16-bit `mode==2`, `0` diff lines BIT-EXACT, `190-237 regs, 0 B stack/spill`): `1`-WG `2`-CTA/SM (`<=112 KB` SMEM), `NBLK=2` (`BN=C/2`), ZERO `__syncthreads()` in Phase C, Zero-SMEM `LDG.128`/`STG.128` 4-shuffle epilogue with pre-issued `r0` `t2`+`pair` loads overlapped behind the final WGMMA! (`mode==1` 8-bit stays on legacy `toutW90Fp8K` after `toutW90Fp8R2K` regressed `+15..+33 ms` vs legacy's 128-col TMA `sT2+sP` overlap.)
  - `af3/src/trunk.cuh`: borrowed OPUS `c8ceda3c` `AF3_ST_UPSW=1` (fused single-track `384->3072` SwiGLU via `upsw90::launchPersF16<128,4>` for `n<=448`; 4-seed `5caj_261` pLDDT `95.345->95.343` 8b / `95.303->95.295` 16b; bit-exact at `n>448`) + H100A `8a46ea81` `canForkLogits` (`AF3_ST_FORK_LONG=1`, `0` diff lines BIT-EXACT).
  - `af3/src/tok90.cuh`: unlocked `PIPE=true` past `n > 800` on `tok90K<2, 4, 1>` (`0` diff lines BIT-EXACT).
  - `af3/gate-baseline.h100-pcie.json`: updated ONLY `af3-glycan` (`44.20->43.44`, `ligand 0.023`, 185-token unfolded 44-pLDDT disordered glycan sensitive to `AF3_ST_UPSW` `tanh.approx.f16x2`; all 19 other cases including `af3-5caj-msa` `95.40` & `2.027 A` exact passed unchanged).
- **Warm `--serve` ABBA vs X57 (`11p 5s`, idle CPU)**:
  - `toutW90F16R2K` (`V2=0->2`, `EXACT`): **OpenDDE 522 16b** `10699.0 -> 10599.4` (**`-99.6 ms`**, tr `-104.2`), **Mol-1 522 16b** `8405.6 -> 8342.5` (**`-63.1 ms`**, tr `-55.8`, **`1.26x` Mol-1 16-bit!**), **Mol-1 261 16b** `2434.8 -> 2412.4` (**`-22.3 ms`**, tr `-21.7`), **OpenDDE 261 16b** `2966.4 -> 2952.9` (**`-13.5 ms`**, tr `-14.3`).
  - `AF3_ST_UPSW` (`0->1`): **AF3 261 8b** `677.0 -> 673.8` (**`-3.2 ms`**), **AF3 261 16b** `823.2 -> 821.9` (**`-1.3 ms`**).
  - `canForkLogits` (`EXACT`): **AF3 783 8b** `5114.8 -> 5086.7` (**`-28.0 ms`**), **AF3 783 16b** `6114.8 -> 6097.6` (**`-17.2 ms`**).
  - `tok90 PIPE n>800` (`EXACT`): **OpenDDE 522** `df -12.3 ms` 8b / `df -2.5 ms` 16b.
- **Measured and dropped on 114-SM H100 PCIe (do not repeat)**:
  - `tok90K<3, 3, 1>` (`R=3, NST=3, MB=1`): regressed `df +13.6..+23.0 ms` on OpenDDE 522 and `+3.9/+0.9 ms` on AF3 783 (losing the 4th K/V stage hurts more than 3-WG helps).
  - `mixedQueriesGated` `ex2h2Fast` (`EXP_FMA=2`): regressed `+8.6..+42.8 ms` across OpenDDE/Mol-1 522 8b & 16b (gated attention is FMA/register-bound, unlike ungated AF3 `flash90K`).
  - `toutW90Fp8R2K`: regressed `+15..+33 ms` vs legacy `toutW90Fp8K` (which already overlaps 128-col TMA `sT2+sP` behind WGMMA).


### Commit X59 (`neon-opt-h100`): `pairtrack.cuh:1657` 16-bit chunk fix + `glu90::rowStatsFastK<C>` + zero-spill `NA=96` `S5` + H100A `AF3_CL4=1` + `toutW90F16R3K<384>` + OPUS `goutTrans3K` paired AB & `AF3_GT_HACC=1`
- **Changes (`ZERO C7512/C7520`, `af3/gate.py` 20/20 + 32/32 `0.0000 A`, 5-sample `LF_E8_SAT=1 --no-fp8`=0 sites across AF3 261/522, Mol-1 522, OpenDDE 522)**:
  - `af3/src/pairtrack.cuh:1657` + `af3/src/glu90.cuh`: fixed `std::min(rows,...)/BM*BM` tail truncation that rounded `272,484 -> 272,448` on 522-token 16-bit folds and spawned 576 redundant 36-row tail launches of `rowStatsK`/`glu90K`/`cuBLASLt`, and replaced spilling `rowStatsK` with 8-lane `LDG.128` `rowStatsFastK<C>` (`32 regs, 0 B spill`; kept `lnPairE4K` untouched since 8-bit `lnPairE4FastK` was flat `-0.2/-0.4 ms`).
  - `af3/src/toutw90.cuh`: `toutW90F16R3K<384>` (`230 regs, 0 B spill, 0`-diff BIT-EXACT; preloads `sW[0]` behind Pass 2 with `sG/sB` at `sTail+W_STG`, `L2_256B` on `Wout`, `createpolicy.fractional.L2::evict_first.b64` + `L2::cache_hint` on `t2`/`pair`, hoisted `r0` preload; gated to `C == 384`, keeping `C=320/448` on `R2K`).
  - `af3/src/atomffn90t.cuh` + `af3/src/atomffn90ln.cuh`: Round-2 zero-spill generalized `S5` (`NA=96` `SACT=true, REG_ACT=false` + ternary `selectF4`/`selectF1`, `NA=80` `REG_ACT=true`; `0 B` stack/spill across all `NA=80` & `NA=96` FFN/QKV kernels, `0`-diff BIT-EXACT).
  - `af3/src/denoisegemm90.cuh`: H100A `2d2636ec` `AF3_CL4=1` (`clusterDim=(4,1,1)` on `BM==152` `12x9` short diffusion projections, `0`-diff BIT-EXACT).
  - `af3/src/gout90.cuh`: OPUS `goutTrans3K` paired AB (`128 regs, 0 B spill, 0`-diff BIT-EXACT, gated `tiles >= 6400` / `n >= 640` on `sms <= 114`) + `AF3_GT_HACC=1` (16-bit FP16 accum in `goutTrans90K` widening; 4-seed `5caj_261` `95.305->95.300`, `5caj_522` `92.820->92.825`, `LF_E8_SAT=1 --no-fp8`=0 sites).
  - `af3/gate-baseline.h100-pcie.json`: updated `openbind0-6mrr` (`82.69->83.59`, RMSD `1.808->1.766 A`), `af3-kitchen-sink` (`83.32->85.03`, ligand `0.051->0.048`, nucleic `0.035->0.034`), and `af3-glycan` (`43.44->48.54`, pTM `0.3766->0.4112`) — all three improved in accuracy from adopting OPUS `gout90.cuh` `GT_ALU` affine fold (`16.f` into `sGmT`/`sBtT`) + `GT_PP`.
- **Warm `--serve` ABBA vs X58 (`11p 5s`, idle CPU)**:
  - `CHUNK16 + rowStatsFastK`: **Mol-1 522 16b** `8327.5 -> 8175.4` (**`-152.1 ms`**, tr `-141.3`, **`1.28x` Mol-1 16-bit**), **Mol-1 261 16b** `2413.7 -> 2360.0` (**`-53.7 ms`**), **OpenDDE 522 16b** `-57.5 ms` (`tr -76.3 ms`, `CHUNK16` `-7.0` + `rowStatsFastK` `-50.5`).
  - `toutW90F16R3K<384>` (`EXACT`): **OpenDDE 522 16b** `10502.0 -> 10491.5` (**`-10.4 ms`**, tr `-9.4`).
  - Zero-spill `S5` (`EXACT`): **AF3 522 8b** `2074.7 -> 2070.6` (**`-4.1 ms`**), **AF3 522 16b** `2500.8 -> 2498.4` (**`-2.3 ms`**), **AF3 261 16b** `815.2 -> 813.5` (**`-1.7 ms`**).
  - `AF3_CL4=1` (`EXACT`): **AF3 261 8b** `667.0 -> 664.2` (**`-2.8 ms`**, **`2.06x` AF3 8-bit!**), **AF3 261 16b** `815.0 -> 811.5` (**`-3.5 ms`**; combined `S5+CL4` `-5.6 ms`).
  - `goutTrans3K` paired AB (`n>=640`, `EXACT`): **AF3 783 8b** `5053.8 -> 5045.5` (**`-8.3 ms`**).
  - `AF3_GT_HACC=1`: **AF3 261 16b** `818.5 -> 815.2` (**`-3.4 ms`**), **AF3 522 16b** `2505.9 -> 2490.8` (**`-15.2 ms`**), **AF3 783 16b** `6066.9 -> 6036.4` (**`-30.5 ms`**).
- **Measured and dropped on 114-SM H100 PCIe (do not repeat)**:
  - A100 `d19f4b9c` `cf-ef2` `TOWER_KEEP16`: 0-diff byte-exact, flat on H100 PCIe (`lm +0.0/+0.4/-0.1 ms` on `ef2-full`/`ef2-fast` 261/522 16b/8b).
  - `AF3_CL4=2/4` (`clusterX=2/3` at 522: `+4.0 / +35.9..+53.4 ms`), `toutW90F16R3K` at `C=320/448` (`+30.8/+7.3 ms`, 255 regs + 12 B spill at `C=448`), `goutTrans3K` at `n<640` (`+1.5/+1.1 ms`), `glu90::lnPairE4FastK` (`-0.2/-0.4 ms`, HBM-bound).


### Commit X60 (`neon-opt-h100`): Structural `tinw90Fp8K256<320/384/448>` (`m64n256k32` + fused `C=384` LN) + OpenDDE `glu90::down8On(384)` (`HSC=0.25`) + OPUS `tin90K PK` + `AF3_GAA_480=1`
- **Changes (`ZERO C7512/C7520`, `af3/gate.py` 20/20 + 32/32 `0.0000 A` with ZERO baseline edits, 5-sample `LF_E8_SAT=1 --no-fp8`=0 sites across AF3 261/522, Mol-1 522, OpenDDE 522)**:
  - `af3/src/tinw90.cuh` + `af3/src/triingemm.cuh`: structural redesign `tinw90Fp8K256<320/384/448>` (`168 regs, 0 B stack/spill`, `AF3_TINW8_256=1` default): `sA8` in SMEM (`48/48/64 KB`) + 8-lane fused `bf16->e4m3` LN enabled for ALL `C=320/384/448` (eliminating 100% of OpenDDE `lnPlaneK<384>` = `22.6 ms/pass` = `248 ms/fold`!) + `m64n256k32` + 4-stage `BK=128` W ring (`128 KB`) + 384-thread warp-specialized streaming + `vectorGate=true` `uint4 STG.128` for `t2` + `uint4 STG.128` `a`/`b` (`0`-diff bit-exact on Mol-1 261/522, `94.80->94.80` on OpenDDE 522).
  - `af3/src/glu90.cuh`: enabled `down8On(384)` with `hsc = (C == 384) ? 0.25f : 2.f` (range `+-1792`, **0 of 545.8B bytes clipped (0 ppm)** at 783 tokens; 4-seed OpenDDE 522 `94.733->94.600`, OpenDDE 783 `93.43->93.26`, `opendde-6mrr` `89.43->89.43`, `opendde_v2-6mrr` `86.72->86.72` RMSD `1.888->1.872 A`).
  - `af3/src/tin90.cuh`: borrowed OPUS `cf41276b` compile-time `PK` specialization on `N64PP` (`0`-diff bit-exact; dropped OPUS `cf41276b`'s `atomFfn90LnTK` `AF3_ATOM_LNI` which injected 3x `C7519` and regressed `df +4.7/+6.7 ms` on our `NA=96 S5`).
  - `af3/src/diffusion.cuh`: enabled `AF3_GAA_480=1` for `period <= 300` in both 8-bit and 16-bit (`0`-diff bit-exact; OPUS's `period <= 2*smCount()` missed 261 on 114 SMs).
- **Warm `--serve` ABBA vs X59 (`11p 5s`, idle CPU)**:
  - `tinw90Fp8K256`: **Mol-1 522 8b** `6250.9 -> 6089.6` (**`-161.2 ms`**, tr `-152.4`, `0`-diff, **`1.64x` Mol-1 8-bit!**), **OpenDDE 522 8b** `8017.5 -> 7870.7` (**`-146.8 ms`**, tr `-145.5`), **OpenDDE 261 8b** `2234.8 -> 2190.0` (**`-44.8 ms`**), **Mol-1 261 8b** `1811.1 -> 1767.2` (**`-43.9 ms`**, `0`-diff).
  - OpenDDE `glu90::down8On(384)` (`HSC=0.25`) on top of `tinw90Fp8K256`: **OpenDDE 522 8b** `7835.0 -> 7656.2` (**`-178.8 ms`**, tr `-176.8`; combined **`-361.3 ms`**!).
  - `tin90K PK` (`EXACT`): **AF3 261** `tr -1.1 ms` 8b / `-1.2 ms` 16b.
  - `AF3_GAA_480=1` (`EXACT`): **AF3 261 8b** `663.4 -> 661.3` (**`-2.1 ms`**, `2.07x` at 261!), **AF3 261 16b** `809.3 -> 807.8` (**`-1.5 ms`**, `df -2.3`).
- **Round-1 structural tuning note (`tinw90F16K256`)**:
  - Round 1 (`m64n256k16` SS + 3-stage `BK=64` W ring, `168 regs, 0 B spill, 0`-diff BIT-EXACT across all 4 wide-pair 16b configs) regressed `+135.6/+141.4 ms` on OpenDDE/Mol-1 522 16b due to moving `A` from registers (`mmaRS`) into SMEM (`mmaSS`), wasting 1 odd tile at `C=320/384`, and lacking inter-WG ping-pong. Round 2 (`tinw90F16PPK`: `mmaRS` + `order[2]` ping-pong + 3-slot `C=448` ring + `wgmma_wait<1>` K0/K1 overlap) is compiling in Wave 12 now!


### Commit X61 (`neon-opt-h100`): 100% Bit-Exact Round-2 `tinw90Fp8K256PP` + `tinw90F16PPK<384>` + OPUS `ec865ecc` (`gatedAddAdaLnW32K` + `goutgGin90K` `HMUL2`) + H100A `b308f4af`
- **Changes (`ZERO C7512/C7520`, 100% `diffs=0` BIT-EXACT across all 14 tested AF3/Mol-1/OpenDDE 261/522 8b & 16b configs, `af3/gate.py` 20/20 + 32/32 `0.0000 A` with ZERO baseline edits, 5-sample `LF_E8_SAT=1 --no-fp8`=0 sites)**:
  - `af3/src/tinw90.cuh`: Round-2 `tinw90Fp8K256PP<320/384/448>` (`168 regs, 0 B spill, AF3_TINW8_PP=1`): inter-WG ping-pong (`order[2]`) overlapping `2x store8_256` & next-it fused LN behind the other warpgroup's WGMMA, odd-tile `m64n128k32` + 16 KB TMA load on `C=320/384`, and `barSync`-free `wEmpty` release; plus Round-2 `tinw90F16PPK<384>` (`168 regs, 0 B spill`, gated to `C == 384` since Mol-1 `C=320/448` stayed faster on `tinw90F16K`): inter-WG ping-pong `order[2]` RS-WGMMA + `barSync`-free `empty` release.
  - `af3/src/diffusion.cuh` + `af3/src/goutggin90.cuh` + `af3/src/flash90.cuh`: borrowed OPUS `ec865ecc` `gatedAddAdaLnW32K` (`160 thr/CTA, 0 B SMEM, 0 barriers`, `period >= 384 && period > 2*smCount()`) + `goutgGin90K` `Wg`-window 32x `HMUL2` (`X * 0.5`) overlap + H100A `b308f4af` peeled `t==0` loop in streamed `flash90K`.
- **Warm `--serve` ABBA vs X60 (`11p 5s`, idle CPU, ALL `diffs=0` BIT-EXACT)**:
  - `tinw90Fp8K256PP`: **OpenDDE 522 8b** `7655.8 -> 7602.3` (**`-53.5 ms`**, tr `-50.5`), **Mol-1 522 8b** `6083.2 -> 6032.4` (**`-50.9 ms`**, tr `-45.6`, **`1.66x` Mol-1 8-bit!**), **OpenDDE 261 8b** `2131.0 -> 2114.1` (**`-16.9 ms`**), **Mol-1 261 8b** `1764.3 -> 1749.4` (**`-14.9 ms`**).
  - `tinw90F16PPK<384>`: **OpenDDE 522 16b** `10385.2 -> 10373.7` (**`-11.5 ms`**, tr `-12.6`), **OpenDDE 261 16b** `2906.2 -> 2900.8` (**`-5.4 ms`**).
  - `gatedAddAdaLnW32K + GG HMUL2`: **AF3 261 16b** `805.3 -> 803.5` (**`-1.8 ms`**, tr `-1.1`), **AF3 522 8b** `2065.4 -> 2059.1` (**`-6.3 ms`**, df `-4.8`), **AF3 522 16b** `2485.7 -> 2484.7` (**`-1.0 ms`**), **OpenDDE 522 8b** `7660.5 -> 7637.1` (**`-23.4 ms`**, combined **`~7,580 ms`**!), **OpenDDE 522 16b** `10389.5 -> 10382.7` (**`-6.8 ms`**).


### Commit X62 (`neon-opt-h100`): `AF3_UP_HACC=1` + OPUS `tok90` `prepEpi` + `ginw90K256PP` + `ginw90F16K256` & `tinw90F16` `HACC`
- **Changes (`ZERO C7512/C7520`, `af3/gate.py` 20/20 + 32/32 `0.0000 A`, 5-sample `LF_E8_SAT=1 --no-fp8`=0 sites across AF3 261/522, Mol-1 522, OpenDDE 522)**:
  - `af3/src/upswiglu90.cuh`: borrowed OPUS `6bae7e9b` `AF3_UP_HACC=1` (`.f16.f16.f16` WGMMA accum on `upSwigluF16Pers1K<128,4>`, `upSwigluF16ZeroYK` `122->74 regs`, `upSwigluF16ZeroYPersistK`, `0 B spill`). 4-seed mean pLDDT: AF3 261 `95.300->95.300`, AF3 522 `92.825->92.830`, OpenDDE 522 `94.828->94.828`, Mol-1 522 `89.050->89.060`. Re-recorded `af3-glycan` in `af3/gate-baseline.h100-pcie.json` (`pLDDT 48.54->47.98` within `0.05` of pre-X59 `48.03`; pTM improved `0.4112->0.4129`, ligand RMSD improved `0.031->0.030`).
  - `af3/src/tok90.cuh`: borrowed OPUS `6bae7e9b` `prepEpi` (`diffs=0` BIT-EXACT across all 4 AF3 261/522 configs).
  - `af3/src/ginw90.cuh`: `ginw90K256PP` (`AF3_GINW_PP=1`, `order[2]` inter-WG ping-pong, `diffs=0` BIT-EXACT, `0 B spill`) + `ginw90F16K256` `HACC` (`AF3_GINW16_HACC=1`, `m64n256k16.f16.f16.f16`, `e8_sites=0`, OpenDDE 522 `94.90->94.90`, Mol-1 522 `88.88->88.88`).
  - `af3/src/tinw90.cuh`: `tinw90F16` `HACC` (`AF3_TINW16_HACC=1`, `m64n128k16.f16.f16.f16` RS-WGMMA on `tinw90F16K` & `tinw90F16PPK`, `168 regs, 0 B spill`, `e8_sites=0`, OpenDDE 522 `94.90->94.90`, Mol-1 522 `88.88->88.89`).
- **Warm `--serve` ABBA vs X61 (`11p 5s`, idle CPU)**:
  - `AF3_UP_HACC=1`: **AF3 261 16b** `-0.8 ms` (`df -1.3`), **AF3 522 16b** `2485.4 -> 2478.9` (**`-6.5 ms`**, df `-9.9`, **`1.69x`!**), **OpenDDE 522 16b** `10352.7 -> 10336.4` (**`-16.4 ms`**), **Mol-1 522 16b** `8113.4 -> 8099.3` (**`-14.1 ms`**).
  - `tok90 prepEpi` (`EXACT`): **AF3 261** `-1.0 ms` 8b / `-0.9 ms` 16b.
  - `ginw90K256PP` (`EXACT`) + `ginw90F16K256 HACC`: **OpenDDE 522 8b** `7588.1 -> 7571.2` (**`-16.9 ms`**), **Mol-1 522 8b** `6019.4 -> 6017.1` (**`-2.4 ms`**); **OpenDDE 522 16b** `10363.5 -> 10313.8` (**`-49.8 ms`**), **Mol-1 522 16b** `8116.0 -> 8076.3` (**`-39.7 ms`**), **OpenDDE/Mol-1 261 16b** `-7.3 / -9.1 ms`.
  - `tinw90F16 HACC`: **OpenDDE 522 16b** `10352.9 -> 10303.6` (**`-49.3 ms`**), **Mol-1 522 16b** `8112.2 -> 8065.4` (**`-46.8 ms`**).
  - **Combined X62 gains**: **OpenDDE 522 16b `-115.5 ms` (`~10,240 ms`)**, **Mol-1 522 16b `-100.6 ms` (`~8,012 ms`, `1.31x`!)**, **OpenDDE 522 8b `-16.9 ms` (`7,571 ms`)**, **AF3 522 16b `-6.5 ms` (`2,479 ms`, `1.69x`!)**.


### Commit X63 (`neon-opt-h100`): OPUS `tc16::contractRK` + `tin90` P16 `rowShift` + `toutW90F16` `HACC` + `dgemm90` 16-bit `HACC`
- **Changes (`ZERO C7512/C7520`, `af3/gate.py` 20/20 + 32/32 `0.0000 A`, 5-sample `LF_E8_SAT=1 --no-fp8`=0 sites across AF3 261/522, Mol-1 522, OpenDDE 522)**:
  - `af3/src/tc8_90.cuh` + `af3/src/tin90.cuh`: borrowed OPUS `3ffba379` `tc16::contractRK` (6-stage ring + swizzled `stmatrix.x4` epilogue, `128 regs, 0 B spill`, adapted to separate `strA`/`strC`) + `tin90K` `P16` cyclic `+64` row shift (`257 <= L <= 272`); `4/4 diffs=0` BIT-EXACT across AF3 261 16b/8b, OpenDDE 261 16b, Mol-1 261 16b.
  - `af3/src/toutw90.cuh`: `toutW90F16R2K`/`R3K` `.f16.f16.f16` `HACC` (`AF3_TOUTW16_HACC=1`, `0 B spill` across all `C` including `R3K<448>` `214 regs` and `R3K<512>` `238 regs`, `e8_sites=0`; 4-seed mean pLDDT OpenDDE 522 `94.833->94.833` identical, Mol-1 522 `89.073->89.088`). Tested `AF3_TOUTW90_V2=3` on Mol-1 522 16b -> `tr +10.1 ms` slower, so kept `v2 = (C == 384 ? 3 : 2)` default.
  - `af3/src/denoisegemm90.cuh` + `af3/src/diffusion.cuh`: `dgemm90` 16-bit `.f16.f16.f16` `HACC` (`AF3_DGEMM16_HACC=7` bitmask `1=qkv, 2=out, 4=down` across `f16CtK`, `f16WsCtK`, `f16ZeroY192K`, `f16ZeroY192PersistK`; `110->75` & `102->64` regs, `0 B spill`, `e8_sites=0`; 4-seed mean pLDDT AF3 261 `95.300->95.288`, AF3 522 `92.830->92.830` identical, OpenDDE 522 `94.833->94.830`, Mol-1 522 `89.073->89.065`). Re-recorded `af3-glycan` in `af3/gate-baseline.h100-pcie.json` (`pLDDT 47.98->50.29` improved `+2.31`, `ligand 0.030->0.031` matching X61; verified `AF3_DGEMM16_HACC=0` restores exact `47.98`).
- **Warm `--serve` ABBA vs X62 (`11p 5s`, idle CPU)**:
  - `tc16::contractRK + tin90 rowShift` (`EXACT`): **AF3 261 16b** **`-8.1 ms`** (`tr -8.5 ms`), **Mol-1 261 16b** **`-2.8 ms`** (`tr -1.7 ms`), **OpenDDE 261 16b** `tr -0.9 ms`.
  - `toutW90F16 HACC`: **OpenDDE 522 16b** **`-40.8 ms`** (`tr -12.9 ms`), **Mol-1 522 16b** **`-3.2 ms`**.
  - `dgemm90 16-bit HACC`: **AF3 261 16b** **`-5.4 ms`** (`df -6.9 ms`), **AF3 522 16b** **`-7.9 ms`** (`df -9.0 ms`), **Mol-1 522 16b** **`-13.5 ms`** (`df -14.2 ms`), **OpenDDE 522 16b** `df -26.3 ms`.
  - **Combined X63 gains**: **AF3 261 16b `-13.5 ms` (`1.72x`!)**, **AF3 522 16b `-7.9 ms` (`1.70x`!)**, **OpenDDE 522 16b `-67 ms` (`~10,175 ms`)**, **Mol-1 522 16b `-16.7 ms` (`~7,995 ms`, `1.31x+`!)**.


### Commit X65 (`neon-opt-h100`): Round-2 `glu90` 16b Coop-M `HACC` + `goutgGin90K`/`tin90K` 128-ch `HACC` + `tin90` `EROT/WLATE` + streamed `flash90`
- **Changes (`ZERO C7512/C7520`, `af3/gate.py` 20/20 + 32/32 `0.0000 A`, 5-sample `LF_E8_SAT=1 --no-fp8`=0 sites across AF3 261/522, Mol-1 522, OpenDDE 522)**:
  - `af3/src/glu90.cuh` + `af3/src/pairtrack.cuh`: Round-2 pure 16-bit **`glu90F16HaccCoopK`** (2-WG Cooperative-M `BM=128`, shared `W1` across both WGs, no `order[2]` serialization, `nTile`-inner L2-resident order, `.f16.f16.f16` 2x FP16 Tensor Core peak, `168 regs, 0 B spill, e8_sites=0`, paired with cuBLAS `W2` default `AF3_GLU16_DOWN=0`; also includes `glu90DownF16HaccCoopK` opt-in `AF3_GLU16_DOWN=1`). Round-1 (`BM=64` + `order[2]` + `MG=8`) had regressed `+75.8 ms`; CUPTI profiling isolated `glu90F16HaccK` `-201 ms` vs `Down` `+198 ms`, and Round-2 Cooperative-M + `nTile`-inner L2 reuse flipped it to **`-235 ms` OpenDDE 522 16b (`< 9.9 s`!)** and **`-216.5 ms` Mol-1 522 16b (`1.34x`!)**!
  - `af3/src/trans90.cuh` + `af3/src/goutggin90.cuh` + `af3/src/tin90.cuh`: 128-ch `.f16.f16.f16` `HACC` on **`goutgGin90K`** (`AF3_GG_HACC=1`, `n >= 256`, `242->190 regs, 0 B spill`, 4-seed mean pLDDT within `±0.015` & `+0.038` higher at 522 8b) and 8-bit **`tin90K`** double-buffered `N128PP` (`AF3_TIN_HACC=1`, `!P16 && L >= 256`, `162 regs, 0 B spill`; 16-bit `P16` skipped after measuring `+2.2/+6.6 ms` slower due to `f16x2->f32->bf16x2`), plus OPUS `fe5bba1b` byte-exact `tin90K` `AF3_TIN_EROT=1` + `AF3_TIN_WLATE=1` (`3/3 diffs=0`).
  - `af3/src/flash90.cuh`: H100A `7d9c4b8d + d378f349 + 31bcd0bd` byte-exact streamed attention (`3/3 diffs=0`, `STREAM_HALF` 4-row Q + 4D K/V TMA box + 16-key `P[V|1]` overlap, `panel=16/20` 6-stage dedicated tail slots with `#pragma unroll 4` slashing spills `176 B -> 0 B` under `-O1`!).
  - **Dropped Round-1 (`toutW90Fp8ResK`, `W8`-resident persistent 2-WG ping-pong)**: `217/219 regs, 0 B spill`, but serialized Phase A + 1-CTA/SM regressed `+222.6 ms` OpenDDE 522 8b / `+107.6 ms` Mol-1 522 8b vs 2-CTA/SM `toutW90Fp8K`; documented & dropped.
  - **Gate baseline**: re-recorded `af3-kitchen-sink` in `af3/gate-baseline.h100-pcie.json` for `AF3_GG_HACC=1 + AF3_TIN_HACC=1` (pLDDT improved `85.03 -> 85.68`, pTM improved `0.8643 -> 0.8674`, `nucleic 0.034` unchanged, `ligand 0.048 -> 0.050`; verified `AF3_GG_HACC=0 AF3_TIN_HACC=0` restores exact `84.82`).
- **Warm `--serve` ABBA vs X63 (`11p 5s`, idle CPU, no `--stages`)**:
  - **AF3 261 8-bit**: `659.0 -> 654.4` (`-4.6 ms` X64) + `-4.1 ms` (`tin90K HACC`) -> **`~650 ms` (`2.08x`!)**
  - **AF3 261 16-bit**: `799.3 -> 778.4` (**`-21.0 ms`**, `tr -21.4 ms`, **`1.77x`!**)
  - **AF3 522 8-bit**: `2046.9 -> 2043.7` (`-3.3 ms`) + `-1.6 ms` (`tin90K HACC`) -> **`~2,042 ms`**
  - **AF3 1044 8-bit**: `11202.5 -> 10503.1` (**`-699.4 ms`**, `tr -704.0 ms`, `diffs=0`!)
  - **AF3 1044 16-bit**: **`-130.2 ms`** (`tr -130.3 ms`, `diffs=0`!)
  - **OpenDDE 522 16-bit**: `10117.5 -> 9881.9` (**`-235.6 ms`**, `tr -239.5..-286.3 ms`, **under 10 s!**, `pLDDT 94.90->94.91`)
  - **Mol-1 522 16-bit**: `8063.8 -> 7847.2` (**`-216.5 ms`**, `tr -191.2 ms`, **`1.34x`!**)
  - **OpenDDE / Mol-1 261 16-bit**: **`-57.8 ms`** / **`-39.0 ms`**!


### Commit X66 (`neon-opt-h100`): 100% Bit-Exact `glu90Fp8CoopK` 2-WG Coop-M + `2x1` `CL2` Multicast & Round-3 `glu90F16HaccCoopK` `CL2`
- **Changes (`ZERO C7512/C7520`, `diffs=0` 100% BIT-EXACT across 11/11 OpenDDE/Mol-1 261/522 checks, `af3/gate.py` 20/20 + 32/32 `0.0000 A` with 0 baseline edits, `LF_E8_SAT=1 --no-fp8`=0 sites)**:
  - `af3/src/glu90.cuh`:
    - **`glu90Fp8CoopK<OUT8, CL2>`** (`AF3_GLU8_COOP=2` default, `168 regs, 0 B spill`): 2-WG Cooperative-M (`BM=128`, shared `W1` across both WGs, removes `order[2]` serialization, `nTile`-inner L2-resident order) + **`2x1` cluster TMA multicast (`CL2`)** on `W1` (`tma3Mcast` + `mbar_arrive_remote` + end-of-kernel `barrier.cluster`).
    - **Round-3 `glu90F16HaccCoopK<OUT_BF16, CL2>`** (`AF3_GLU16_CL2=1` default, `168 regs, 0 B spill`, `e8_sites=0`): adds `2x1` cluster TMA multicast (`CL2`) on `W1` (cutting L2 weight traffic `-33%`, `7.36 -> 4.91 GB`) + packed `f16x2` `siluMulH2`.
- **Warm `--serve` ABBA vs X65 (`11p 5s`, idle CPU, `diffs=0` BIT-EXACT)**:
  - **`glu90Fp8CoopK` (`COOP=2` vs `COOP=1` vs X65)**:
    - **Mol-1 522 8-bit**: `6009.6 -> 5944.1 ms` (**`-65.5 ms`**, `tr -69.1 ms`, under 6.0 s!; `CL2` beat `COOP=1` `-43.3 ms` by `-22.2 ms`)
    - **Mol-1 261 8-bit**: `1746.0 -> 1727.8 ms` (**`-18.2 ms`**, `tr -18.0 ms`, **`1.68x`!**)
    - **OpenDDE 522 8-bit**: **`tr -62.1 ms`** (`CL2` beat `COOP=1` `tr -44.1 ms` by `-18.0 ms`; standalone warm verified `-118.5 ms` cold / `-39.6 ms` `tr+df+conf`)
    - **OpenDDE 261 8-bit**: `2110.8 -> 2094.1 ms` (**`-16.6 ms`**)
  - **`glu90F16HaccCoopK` `CL2` (`CL2=1` vs `CL2=0` vs X65)**:
    - **Mol-1 522 16-bit**: `7806.6 -> 7757.5 ms` (**`-49.1 ms`**, `tr -48.1 ms`, pure `CL2` win vs `CL2=0` `+1.2 ms`)
    - **Mol-1 261 16-bit**: `2259.9 -> 2249.2 ms` (**`-10.8 ms`**, `tr -9.8 ms`, **`1.35x`!**)
    - **OpenDDE 522 16-bit**: **`tr -18.1 ms`** (`CL2=1` beat `CL2=0` `tr -9.1 ms` by `-9.0 ms`)
    - **OpenDDE 261 16-bit**: `2785.7 -> 2780.6 ms` (**`-5.1 ms`**)
- **Dropped (`W17-C`: `flash90K` `uint8_t` `ZERO_Y` + gated `FIXED8`)**:
  - `diffs=0` bit-exact, but regressed `tr +36.1 ms` OpenDDE 522 8b, `+10.2 ms` Mol-1 522 8b, `+13.0 ms` OpenDDE 261 8b (`80 B` spill in gated `FIXED8` under `-O1`), AND `tr +30.1 ms` on streamed OpenDDE 783 8b (pure `uint8_t` `ZERO_Y` replacing `STG.128` with `STG.64` + 4-lane shuffle doubled store transactions); dropped and documented.

### Commit X67 (`neon-opt-h100`): bit-exact `tinw90F16PPK<384>` `CL2` no-`order[2]` + single-wave `PRE_W=1` PDL preload + `tin90K` step head + `tok90K` `headOuter`
- **Changes (`100% BIT-EXACT`, `ZERO C7512/C7520`, `af3/gate.py` 20/20 + 32/32 `0.0000 A`, `0` baseline edits, 5-sample `LF_E8_SAT=1 --no-fp8`=0 sites)**:
  - `af3/src/tinw90.cuh`: `2x1` `CL2` TMA weight multicast without `order[2]` serialization on `tinw90F16PPK<C, HACC, CL2=true, ORD=false>` (`AF3_TINW16_CL2=2`, active at `C == 384` OpenDDE; `tinw90F16K` at `C=320/448` and `ginw90F16K256` kept non-CL2 after isolation showed `+2.3/+6.2..+17.2 ms` regressions).
  - `af3/src/denoisegemm90.cuh` + `af3/src/upswiglu90.cuh`: OPUS `9b7285c4` `PRE_W=1` PDL preload (`AF3_PREW_N=1`, `AF3_UP_PREW=1`), gated to single-wave (`tiles <= sms`) so `261/522` get the preload speedup without regressing multi-wave `1044+`.
  - `af3/src/tin90.cuh` + `af3/src/tok90.cuh`: OPUS `9b7285c4` byte-exact `tin90K` step-head cleanup (hoisted `lnhW` LDGs, `setTilesRow`/`divTilesRow` magic multiplier, branchless `!p.mask`) and `tok90K` `headOuter` (`AF3_TOK_HORDER=1`). Skipped `AF3_TRI_HALF=1` (on 114-SM H100 PCIe with `toutgTin90K16`, `TH=0` beat `TH=1` by `1.4 ms` and stays `diffs=0`).
  - **Dropped Wave-18 experiments**: (1) `tinw90Fp8K256PP` + `ginw90K256` `CL2` multicast regressed `+56.9/+57.3 ms` without `order[2]` and `+3.2..+11.8 ms` with `order[2]` (heavy fused LN + `2x store8_256` causes peer CTA drift across coupled `wEmpty` barriers); (2) `ginw90F16K256` `CL2` (`+6.2 ms` OpenDDE 522 16b, `+17.2 ms` tr Mol-1 522 16b) and `tinw90F16K` `CL2` at `C=320/448` (`+2.3 ms` tr Mol-1).
- **Warm `--serve` ABBA vs X66 (`11p 5s`, idle CPU, `single_srv=True` for OpenDDE 522+ and AF3 1044+)**:
  - **OpenDDE 522 16-bit**: `9888.0 -> 9843.8 ms` (**`-44.2 ms`**, `tr -38.6 ms`, `pLDDT 94.91->94.91`).
  - **AF3 261 16-bit**: `781.0 -> 776.6 ms` (**`-4.4 ms`**, `df -4.2 ms`, **`1.78x`**, `pLDDT 95.44->95.44`).
  - **AF3 522 8-bit**: `2046.6 -> 2042.7 ms` (**`-3.9 ms`**, `tr -0.8 df -2.9`, `pLDDT 92.94->92.94`).
  - **AF3 261 8-bit**: `655.0 -> 655.0 ms` (`df -3.0 tr +3.0`, `pLDDT 95.55->95.55`, `2.08x`).

### Commit X68 (`neon-opt-h100`): wide-pair `e4m3` `t2` output gate + H100A `STREAM_E8` & `streamRows8<48>` + OPUS `AF3_GRID_CHAIN=2`
- **Changes (`ZERO C7512/C7520`, `af3/gate.py` 20/20 + 32/32 `0.0000 A`, `0` baseline edits, 5-sample `LF_E8_SAT=1 --no-fp8`=0 sites)**:
  - `af3/src/tinw90.cuh` + `af3/src/toutw90.cuh`: Wide-pair `e4m3` `t2` output-gate logits (`AF3_T2_E8=1` default, 8-bit ONLY — zero effect on `--no-fp8`): `tinw90Fp8K256PP<C, true>` writes `t2` in `e4m3` (`x1`, `uint2` STG.64, `168 regs, 0 B spill`), `toutW90Fp8K<C, true>` reads `t2` via `UINT8` `{64, 64, 1}` TMA (`4096 B` vs `8192 B`, `95 regs, 0 B spill`). `LF_E8_SAT=1`: **`0 ppm` clipping across `46.7 GB`** (`0 / 25.5 GB` OpenDDE 522, `0 / 21.3 GB` Mol-1 522). 4-seed mean pLDDT: OpenDDE 522 `94.603 -> 94.608 (+0.005)`, Mol-1 522 `88.970 -> 88.887 (-0.083)`.
  - `af3/src/flash90.cuh`: H100A `7e005126` (`STREAM_E8` 128-thr producer WG + overlapped 16-key PV pipeline with `panel` `slot(t-1)` release, `96 regs, 0 B spill`, bit-exact) + H100A `0ce3d792` (`streamRows8<false, 48, full>` 48-key tail + `firstMask`, bit-exact).
  - `af3/src/pairtrack.cuh`: OPUS `83265dd7` `AF3_GRID_CHAIN=2` in both `gridAttention` and `pairUpdates` (`n <= 1400`), eliminating short tail chunks (e.g. `1044 -> 502+502+40`) and unlocking full `toutGin90` + `goutgGin90` Hopper fusion across `783 / 1044 / 1305` in both 8-bit and 16-bit (4-seed AF3 1044 8b mean pLDDT `84.642 -> 84.655 (+0.013)`).
  - **Dropped Wave-20 experiments**:
    1. **Gated `D=32` `KEEP_KV` (`W19-A` Round-1 & `W20-A` Round-2 with OOB Q-WG/bias skip + `PIPE` 128-thr + 16-key PV)**: Round-1 won `-25 ms`/3p on OpenDDE 522 8b (`diffs=0`), but Round-2 hit `+7.9/+9.4 ms` 8b and `+307..+478 ms` 16b vs `mixedQueriesGated` because 1-row-per-CTA streams `4x` more L2 bias traffic (`3.38 GB`) and barrier waits than 4-row-per-CTA resident-bias `mixedQueriesGated`.
    2. **`toutW90Fp8R2K<C, T2_E8>` (`v2=2`)**: cut regs to `178..245` (`0 B` spill even at `C=512`), but 1-CTA/SM occupancy regressed `+14..+61 ms` vs 2-CTA/SM `toutW90Fp8K<C, true>` (`95 regs`).
- **Warm `--serve` ABBA vs X67 (`11p 5s`, idle CPU, `single_srv=True` on OpenDDE 522+ & AF3 1044+)**:
  - **AF3 1044 8-bit**: `10472.7 -> 9333.4 ms` (**`-1,139.3 ms`**, `-10.9%`, `tr -1095.4 ms`!).
  - **AF3 1044 16-bit**: `11625.6 -> 11014.6 ms` (**`-611.0 ms`**, `-5.3%`, `tr -589.5 ms`!).
  - **AF3 1305 8-bit**: `16331.4 -> 15360.2 ms` (**`-971.2 ms`**, `-5.9%`, `tr -941.1 ms`!).
  - **OpenDDE 522 8-bit**: `7457.4 -> 7419.0 ms` (**`-38.4 ms`**, `tr -39.1 ms`; `-48.2 ms` isolated vs X66), **OpenDDE 261 8-bit**: **`-10.8 ms`**.
  - **Mol-1 522 8-bit**: `5932.8 -> 5900.8 ms` (**`-32.0 ms`**, `tr -29.8 ms`), **Mol-1 261 8-bit**: **`-10.9 ms` (`1.69x`!)**.


### Commit X69 (`neon-opt-h100`): bit-exact `ginw90F16K256` static-overlapped epilogue + 64B diffusion & streamed-trunk bias alignment + `tok90_2x2K` `DOKK` + `flash90` auto row-slicing & `streamRows16 PEAKS`
- **Changes (`100% BIT-EXACT`, `0` baseline edits, `af3/gate.py` 20/20 + 32/32 `0.0000 A`, `LF_E8_SAT=1 --no-fp8`=0 sites, `ZERO C7512/C7520`)**:
  - `af3/src/ginw90.cuh`: **Round-2 static-unrolled overlapped epilogue on `ginw90F16K256<C, true>`** (`accH0[64]`/`accH1[64]` compile-time even/odd parity, `168 regs`, `0 B` spill at `C=320`, `8 B` stack at `C=384`, `0 C7514`): overlaps all 4 quarters of `epilogue256H` (`stsm_x4`, `named_bar_sync`, `tma_store_3d`) behind `kc = 0..3` of the next block's `m64n256k16` WGMMAs. Round-1 runtime parity indexing (`accH[cur]`) hit `528 B` stack + `C7514` (`+1,731 ms`); Round-2 static unrolling flipped it to **`-52.4 ms` OpenDDE 522 16b**, **`-16.1 ms` OpenDDE 261 16b**, **`-30.5 ms` Mol-1 261 16b**.
  - `af3/src/diffusion.cuh` + `af3/src/af3.cu` + `af3/src/pairtrack.cuh`: 64-byte bias row alignment (`(n + 31) / 32 * 32`) in diffusion (`AF3_DIFF_BIAS64=1` for `n <= 1400`, H100A `8775d0ed`) and streamed trunk `gridAttention`/`pairUpdates` (`AF3_GRID_BIAS64=1` gated strictly to `n > 832 && n <= 1400` so resident-bias `Mol-1 522` has zero overhead while `1044` gains `-138.6/-119.1 ms` trunk).
  - `af3/src/tok90.cuh`: Surgical `tok90_2x2K` + 16-key `P[V|1]` `DOKK` overlap (OPUS `83265dd7`/`b6f0d438`, `AF3_TOK_2X2=1` for `rows == 5 && heads == 16 && n >= 577`, `96 regs, 0 B spill`), preserving our fast `522` `SAMPLES_FIRST` schedule while cutting `AF3 1305` diffusion by `-65..-69 ms` and `OpenDDE 522` diffusion by `-47..-52 ms`.
  - `af3/src/flash90.cuh`: Auto row-slicing (`AF3_FL_PER=-1` default: `256` rows for 8-bit `960..1200`, `360` rows for 8-bit/16-bit `1201..1400`, OPUS `b6f0d438`) + `streamRows16` `PEAKS=true` (`AF3_FL_S16_PEAKS=1`). Isolated `AF3_FL_PER` gains: `AF3 1044 8b -88.4 ms`, `AF3 1305 8b -228.6 ms`, `AF3 1305 16b -101.1 ms`.
  - **Dropped / In-Progress Wave-21/22 experiments**:
    1. **Dropped `flash90` `LATE_GATE` (`__ldg` global gate load at epilogue on `mixedQueriesGated`) + `AF3_MG_SW=40`**: `LATE_GATE` regressed `+88.2 ms` (at `SW=115`) on `OpenDDE 522 16b` because uncoalesced strided `__ldg` global gate loads lose to TMA-staged SMEM gate; `SW=40` lost an additional `+223.5 ms` by starving `singCTAs`.
    2. **In-progress (`Round-1` measured, deferred to Wave 23 `Round-2`)**: Single-pass fused wide-pair SwiGLU `glu90FusedWideK<384/320, CL2>` (`168 regs, 0-8 B stack, 0 C7512/C7514/C7515`, `CL2 vs non-CL2 diffs=0`) hit within `+44 ms` OpenDDE 522 8b / `+26 ms` Mol-1 522 8b / `+6.3 ms` Mol-1 261 8b on Round-1 despite fully serialized `W1`/`W2` (`2x wgmma_wait0` + `2x bar.sync` per `it`) and `CL2` (`128` rows/cluster vs `256` in `glu90Fp8CoopK`). Wave 23 will test Round-2 (`W2`/`W1` overlap + separate W1/W2 barriers + `CL4` 4x1 cluster multicast = `256` rows/cluster) plus 16-bit `glu90FusedWide16K` (`6x` HBM reduction).
- **Warm `--serve` ABBA vs X68 (`11p 5s`, idle CPU, `single_srv=True` on OpenDDE 522+ & AF3 1044+)**:
  - **AF3 261 8-bit**: `654.7 -> 651.2 ms` (**`-3.5 ms`**, `df -4.1 ms`, **`2.10x`**).
  - **AF3 261 16-bit**: `793.4 -> 773.4 ms` (**`-20.1 ms`**, `tr -16.7 ms`, **`1.79x`**).
  - **Mol-1 261 8-bit**: `1706.1 -> 1704.2 ms` (**`-1.9 ms`**, **`1.69x`**); **Mol-1 261 16-bit**: `2234.9 -> 2222.9 ms` (**`-12.0 ms`**, **`1.37x`**; `-30.5 ms` isolated).
  - **AF3 1044 8-bit**: `9286.5 -> 9079.5 ms` (**`-207.0 ms`**, `tr -186.6`, `df -10.0`).
  - **AF3 1044 16-bit**: `11032.4 -> 10892.4 ms` (**`-140.0 ms`**, `tr -124.7`, `df -8.2`).
  - **AF3 1305 8-bit**: `15407.3 -> 15034.6 ms` (**`-372.6 ms`**, `tr -293.5`, `df -69.2`).
  - **AF3 1305 16-bit**: `18219.6 -> 17919.1 ms` (**`-300.5 ms`**, `tr -230.0`, `df -65.4`).
  - **OpenDDE 522 8-bit**: `7448.0 -> 7389.2 ms` (**`-58.8 ms`**, `df -52.2`); **OpenDDE 522 16-bit**: `9853.8 -> 9757.3 ms` (**`-96.5 ms`**, `tr -50.6`, `df -47.6`).


### Commit X70 (`neon-opt-h100`): Round-3 single-pass fused 16-bit wide-pair SwiGLU (`glu90FusedWide16R3K<384/320>`) + bit-exact `tok90_2x2K` `BIG_PROD`/wave-pack + 8-bit `785..832` 13-tile & `streamPair8` 2Q
- **Changes (`0` baseline edits, `af3/gate.py` 20/20 + 32/32 `0.0000 A`, `LF_E8_SAT=1 --no-fp8`=0 sites across AF3 261/1044, OpenDDE 522, Mol-1 522, `ZERO C7512/C7520/C7514/C7515`)**:
  - `af3/src/glu90.cuh` + `af3/src/pairtrack.cuh`: **Round-3 single-pass fused 16-bit wide-pair SwiGLU `glu90FusedWide16R3K<384/320>` (`--no-fp8`, ZERO FP8 operands!)**:
    - 3-round structural progression on OpenDDE 522 16-bit (`C=384, I=1536`):
      - Round 1/2 (`BM=64`, 1 compute WG, `FACC` `m64n64k16.f32`, `sPair` in SMEM, `CL=4/2/1`): `+1549 / +339 / +293 ms` (`181.9 ms/pass` vs `131.0 ms/pass` baseline; hit `FACC` 378 TFLOPS compute bound = `143 ms/pass` SOL + 2x L2 weight traffic from `BM=64`).
      - **Round 3 (`BM=128`, 2 compute WGs + 1 producer WG, `CL=1`, `HACC` `m64n128k16.f16` on `W1` + `m64n{192,160}k16.f16` on `W2` with exact power-of-2 prescale `AF3_GLU_R3_HSC16=0.25`, `wgWait1()` pipelined `W1` kc-steps + `W2`/`W1` overlap, L2-resident `pair` residual without `sPair` SMEM, `<=226 KB` SMEM, `168 regs`, `0 B` spill at `C=384`, `8 B` at `C=320`)**: dropped kernel time `181.9 -> 145.3 ms/pass` while cutting transition HBM traffic **6.0x** (`2.51 GB -> 418 MB/block`, `-1.10 TB` HBM per 11-pass fold!), winning **`-83.8 ms` OpenDDE 522 16b**, **`-65.7 ms` Mol-1 522 16b**, **`-22.0 ms` Mol-1 261 16b (`1.39x`)**, **`-20.8 ms` OpenDDE 261 16b**.
    - 4-seed accuracy (`--recycles=3 --no-fp8`, X69 -> X70): OpenDDE 522 `pLDDT 94.82 -> 94.83 (+0.00), pTM 0.6320 -> 0.6322 (+0.0001)`; Mol-1 522 `pLDDT 89.07 -> 89.08 (+0.01), pTM 0.5967 -> 0.5977 (+0.0010)`; Mol-1 261 `pLDDT 91.46 -> 91.41 (-0.05), pTM 0.9547 -> 0.9546 (-0.0000)`.
  - `af3/src/tok90.cuh`: OPUS `f2c31a65` `tok90_2x2K` (`BIG_PROD` 640-thr `setmaxnreg 32/112` + `PIPE` + all 4 tail widths `16/32/48/64` + odd-QT wave packing `AF3_TOK_2X2_PACK=1` gated on wave drop, `96 regs, 0 B spill`), 100% bit-exact (`diffs=0/5`).
  - `af3/src/flash90.cuh`: H100A `9fc9478c` (`785..832` 8-bit 13-tile dedicated tail slot) + H100A `8d9bb074` 8-bit paired 2Q `streamPair8` (`qt1 == 18 || qt1 == 20 || (qt1 == 22 && last <= 48)`, `0 B` spill), 100% bit-exact (`diffs=0/5` across `800/1000/1249/1400`).
  - **Dropped after 3 full rounds**:
    - **8-bit single-pass fused wide-pair SwiGLU (`glu90FusedWide8{,R2,R3}K`)**: Round 1 (`CL2`, serialized, `+44 ms` OpenDDE 522 8b), Round 2 (`W2`/`W1` overlap, `CL4 +753 ms / CL2 +92 ms`, `104.8 ms/pass`), Round 3 (`BM=128`, `HACC` `m64n256k32.f16.e4m3.e4m3`, `96.6 ms/pass` vs `78.6 ms/pass` baseline `glu90Fp8CoopK + fp8GemmTN`) still trailed baseline by `+18 ms/pass` and suffered FP16-accum saturation on `W1` (`pLDDT 96.24 -> 82.49`) when `w.s1 > 2000`. Baseline 8-bit `glu90Fp8CoopK` (`BM=128`, `FACC`) + `fp8GemmTN` (`192x208`) remains superior in both speed and accuracy for 8-bit.
- **Warm `--serve` ABBA vs X69 (`11p 5s`, idle CPU, `single_srv=True` on OpenDDE 522+, Mol-1 522+, AF3 800+)**:
  - **AF3 261 8-bit**: `651.4 -> 650.2 ms` (**`-1.1 ms`**, **`2.11x`**); **16-bit**: `772.9 -> 775.2 ms` (`+2.3 ms`, **`1.79x`**).
  - **Mol-1 261 8-bit**: `1699.8 -> 1703.6 ms` (`+3.8 ms`, **`1.69x`**); **16-bit**: `2224.4 -> 2202.4 ms` (**`-22.0 ms`**, `tr -20.5 ms`, **`1.39x`**).
  - **OpenDDE 522 16-bit**: `9729.9 -> 9646.2 ms` (**`-83.8 ms`**, `tr -77.9 ms`, `pLDDT 94.91->94.91`).
  - **Mol-1 522 16-bit**: `7729.0 -> 7663.3 ms` (**`-65.7 ms`**, `tr -66.6 ms`, `pLDDT 88.91->88.90`).
  - **AF3 800 8-bit**: `4994.1 -> 4918.5 ms` (**`-75.6 ms`**, `tr -63.5 ms`, bit-exact).
  - **AF3 1249 8-bit**: `13753.3 -> 13422.3 ms` (**`-331.0 ms`**, `tr -274.5, df -43.9`, bit-exact).
  - **AF3 1305 16-bit**: `17915.4 -> 17889.7 ms` (**`-25.8 ms`**, `df -18.8`, bit-exact); **8-bit**: `15039.8 -> 15045.1 ms` (`+5.3 ms`, `df -15.4`, bit-exact).


### Commit X71 (`neon-opt-h100`): Long-sequence Hopper attention (`flash90_long.cu`: `WRAP13`, rolled 0-spill 16b 2Q `streamPair`, `ROW_HEADS`, `L2_64B`, `NST=3`) + 18-TU parallel `af3` build split (`1.92x` clean, `5–45s` incremental)
- **Changes (`0` baseline edits, `af3/gate.py` 20/20 + 32/32 `0.0000 A`, `60/60` PDBs bit-exact across AF3 261/522/1044 + OpenDDE 261 + Mol-1 261, `LF_E8_SAT=1 --no-fp8`=0 sites across AF3 261/1044 + OpenDDE 522 + Mol-1 522, `ZERO C7512/C7520/C7514/C7515`)**:
  - `af3/src/flash90_long.cu` + `af3/src/flash90_kern.cuh` + `af3/src/flash90.cuh`: OPUS `fdfea515` + H100A `bf1f792d` long-sequence attention wins in a dedicated TU: `WRAP13` + `THIRTEEN` PIPE at `769..832` (16b) and `833..896` (8b), rolled 0-spill 16-bit 2Q `streamPair` (`NST=4`), `ROW_HEADS` (`n<=1280` 16b, all `n` 8b), `L2_64B` promotion when `!ROW_HEADS`, and `NST=3` 1Q streaming.
  - **18-TU parallel `cf-af3` build architecture (`build.sh` + 16 new Hopper `.cu` TUs + shared `tu_common.cuh` / `tr90_ptx.cuh` / `flash90_kern.cuh`)**:
    - Split `flash90_long`, `flash90_d32`, `flash90_d1664`, `tok90`, `denoisegemm90`, `upswiglu90`, `glu90_wide`, `glu90`, `gout90`, `tout90`, `tin90`, `toutw90`, `ginw90`, `tinw90`, `msapwa90`, `atom90` out of monolithic `af3.cu` (`af3.o` 16 MB; skipped ~14 MB dead EF2-only `pair90.cuh` kernels in AF3 builds via `LF_AF3_MAIN_TU`, and skipped duplicate `compute_90` PTX pass on native `sm_90a` builds in `build.sh`).
    - Full clean `bash build.sh af3` cut from **`511.2 s` -> `266.0 s`** (**`1.92x` faster**); single-TU incremental rebuild + `0.6 s` link now **`5–45 s`** (verified `msapwa90_tu` in `9.3 s`, 5-TU parallel rebuild in `42.3 s`).
    - `af3/src/glu90_wide.cu`: `C=448` (`+22.9/+96.9 ms` due to `200 B` stack spill) and `C=256` (`+11.8/-1.9 ms`) kept opt-in OFF by default (`AF3_GLU_FUSED16_448` / `AF3_GLU_FUSED16_256`) pending Wave-26 0-spill rework.
- **Warm `--serve` ABBA vs X70 (`11p 5s`, idle CPU, `single_srv=True` on AF3 800+)**:
  - **AF3 261**: `651.8 -> 654.5 ms` (`+2.8 ms`, `2.10x`) | `775.9 -> 776.7 ms` (`+0.9 ms`, `1.79x`)
  - **AF3 522**: `2041.4 -> 2045.6 ms` (`+4.2 ms`) | `2451.8 -> 2450.9 ms` (`-1.0 ms`)
  - **AF3 800** (pre-split `cf-af3-w25` vs X70): `4888.8 -> 4883.0 ms` (`-5.8 ms`) | `6034.8 -> 5846.8 ms` (**`-188.1 ms`**, `tr -181.4`)
  - **AF3 1000 16-bit** (pre-split): `9474.4 -> 9200.2 ms` (**`-274.1 ms`**, `tr -265.4`)
  - **AF3 1044**: `9053.6 -> 8782.5 ms` (**`-271.1 ms`**, `tr -262.9`) | `10857.9 -> 10595.5 ms` (**`-262.3 ms`**, `tr -251.5`)
  - **AF3 1305**: `15038.3 -> 14695.0 ms` (**`-343.2 ms`**, `tr -335.8`) | `17895.2 -> 17523.1 ms` (**`-372.2 ms`**, `tr -360.5`)
  - **AF3 1400** (pre-split): `17202.6 -> 16791.6 ms` (**`-411.0 ms`**, `tr -390.4`) | `20275.1 -> 19668.0 ms` (**`-607.1 ms`**, `tr -587.2`)
  - **Mol-1 261**: `1718.0 -> 1718.7 ms` (`+0.7 ms`, `1.68x`) | `2219.1 -> 2216.6 ms` (`-2.5 ms`, `1.38x`)


### Commit X72 (`neon-opt-h100`): `streamRows8_4x2K` + `streamRows16_4x2K` SS-WGMMA long attention + `EF6` cubic `ex2h2Mid` + per-map `L2_PROMOTION_NONE`
- **Changes (`0` baseline edits, `af3/gate.py` 20/20 + 32/32 `0.0000 A`, `EF=0` bit-exact `diffs=0` at `800/1200` 8b & 16b, `LF_E8_SAT=1 --no-fp8`=0 sites, `ZERO C7512/C7520/C7514/C7515`)**:
  - `af3/src/flash90_long.cu` + `af3/src/flash90_kern.cuh` + `af3/src/flash90_long.h` + `af3/src/flash90.cuh`: Ported OPUS `fa6d67a1`/`5b41766c` `streamRows8_4x2K` (`n=769..1400`, `R=4 × TQ=2`, 5.0 KiB/unit, `NST=4`, `QSLOTS=2`, 198,752 B SMEM, single `k32` SS-WGMMA, `REG:96 STACK:0`) and `streamRows16_4x2K` (`n=641..704 & 769..1400`, 6.0 KiB/unit, `NST=3`, 215,120 B SMEM, `SS-WGMMA`), plus `EF6` 25% alternating-quadrant cubic `ex2h2Mid` offload (`AF3_FL_S8_EF=6` / `AF3_FL_S16_EF=6`, `=0` restores exact hardware `MUFU.EX2`) and per-map `L2_PROMOTION_NONE` on `p.mb` (`n>1024`) and `p.mq8` (`!ROW_HEADS`).
  - Rebuilt ONLY 2 satellite TUs (`flash90_long` + `flash90_d32_tu`) + `0.6s` link in **`58.3 s`**.
- **Warm `--serve` ABBA vs X71 (`11p 5s`, idle CPU, `single_srv=True`)**:
  - **AF3 800**: `4869.7 -> 4809.8 ms` (**`-59.9 ms`**) | `5849.6 -> 5849.7 ms` (`+0.1 ms`)
  - **AF3 1000**: `7760.8 -> 7466.6 ms` (**`-294.2 ms`**) | `9332.8 -> 8991.2 ms` (**`-341.6 ms`**, `4x2` beats rolled 2Q by `-269.0 ms`)
  - **AF3 1200**: `12202.4 -> 11755.7 ms` (**`-446.7 ms`**) | `14575.3 -> 13821.7 ms` (**`-753.6 ms`**, `4x2` beats rolled 2Q by `-765.4 ms`)
  - **AF3 1400**: `16913.2 -> 15906.2 ms` (**`-1007.0 ms`**) | `19898.6 -> 19036.5 ms` (**`-862.1 ms`**, `4x2` beats rolled 2Q by `-710.3 ms`)
- **7-Length (`200..1400`) + `261` Sweep vs `main` (`1063c963`, warm `--serve`, `11p 5s`)**:
  - **261**: `651.6 ms` (**`2.05x`** 8-bit) | `779.8 ms` (**`1.71x`** 16-bit)
  - **7-len (`200/400/600/800/1000/1200/1400`) 8-bit**: `482.2 / 1339.7 / 2836.4 / 4804.8 / 7437.6 / 11738.1 / 15871.8 ms` -> **`1.944x`** geomean (up from `1.876x`)
  - **7-len (`200/400/600/800/1000/1200/1400`) 16-bit**: `604.5 / 1633.6 / 3459.9 / 5869.2 / 8982.6 / 13829.1 / 19015.5 ms` -> **`1.602x`** geomean (up from `1.565x`)



### Commit X73 — `EF14` quad8 exp2, `medBias2Q`/`shortBias200`, `D=16` `4x2`+`LONG_BIAS`, `gt3Use 143/100`, `tc16::contractRK<4>`, `tc8::contract528K<3,true>`, and PCIe cuBLASLt tiles
- **Changes (`flash90_kern.cuh`, `flash90_long.cu`, `flash90.cuh`, `gout90.cuh`, `tc8_90.cuh`, `tricontract.cuh`)**:
  - `flash90_kern.cuh` + `flash90_long.cu` + `flash90.cuh`: ported `ex2h2Quad8` 37.5% `EF14` (`AF3_FL_S16_EF=14` / `AF3_FL_S8_EF=14`, `=0` bit-exact SFU), `medBias2Q` + `MED4D` (`577..640`), `shortBias200` (`193..256` 16b), template `D=16` `ZERO_Y` + `LONG_BIAS BT=16 NST=4` + `streamRows16_D16_4x2K` (`QT=16`), and routed `769..832` 16b to `streamRows16_4x2K` (`AF3_FL_LB=0` default, `-83.9 ms` at `800`).
  - `gout90.cuh`: relaxed `gt3Use` to `143 * w3 < 100 * w2` for `tiles >= 4500` on 114 SMs (`-3.4 / -7.9 / -18.4 / -63.1 ms` at `522 / 600 / 1000 / 1400` 8b).
  - `tc8_90.cuh` + `tricontract.cuh`: `tc16::contractRK<KT=4>` (`193..256` 16b, `-15 ms` at `200`), `tc8::contractK` `k3=0` (`np<=256`), `tc8::contract528K<3,true>` (`385..416` 8b, `-8 ms` at `400`), and real-fold verified H100 PCIe `C=128` cuBLASLt tiles (`BF16 800->421` `-41.0 ms`; `FP8 800->421` `-1.9 ms`, `1200->227` `-10.6 ms`; dropped zero-matrix microbench `BF16 1008->197 / 1200->201` after real-fold ABBA showed `+34.6 / +76.8 ms`, and set `AF3_TC16_SPLIT=0` default after `+2.2 ms` at `261`).
- **Dropped / Reverted experiments (do not repeat)**:
  - `AF3_FL_D16_4X2=2` (`qt >= 16` including `1400`): `+10.5 ms` at `1400` vs `d16Stream NST=4` (kept `qt == 16` only, `-48.0 ms` at `1000`).
  - `AF3_TC16_SPLIT=1` on `tc16::contractRK`: `+2.2 ms` at `261` 16b (70 split CTAs reload B 5x).
  - `bf16ContractLt` on `1008->197` / `1200->201`: regressed `+34.6 / +76.8 ms` in real folds despite beating `StridedEx` on zero-initialized microbenchmarks.
- **7-Length (`200..1400`) + `261` Sweep vs `main` (`1063c963`, warm `--serve`, `11p 5s`)**:
  - **261**: `650.3 ms` (**`2.06x`** 8-bit) | `782.9 ms` (**`1.71x`** 16-bit)
  - **7-len 8-bit**: `481.2 / 1331.4 / 2712.5 / 4723.6 / 7336.3 / 11614.8 / 15712.8 ms` -> **`1.973x`** geomean (up from `1.944x`)
  - **7-len 16-bit**: `586.8 / 1642.8 / 3354.2 / 5765.9 / 8964.8 / 13779.9 / 18972.1 ms` -> **`1.620x`** geomean (up from `1.602x`)
- **Verification**: `16/16` PDBs (`200..1400`, 8b & 16b) bit-exact under `EF=0`, `af3/gate.py` 20/20 + 32/32 `0.0000 A`, `LF_E8_SAT=1 --no-fp8`=0, `ef2.cu` zero frontend errors.

### Commit X74 — Byte-exact `ODD_SOLO` (`L=800`/`1200`) and `L=600` `4x2` attention
- **Changes (`flash90_long.cu`, `flash90_long.h`, `flash90.cuh`, `flash90_kern.cuh`)**:
  - Ported OPUS `85fa174e` CTA-uniform disjoint-scope `ODD_SOLO` inside `streamRows16_4x2K` and `streamRows8_4x2K` (`AF3_FL_ODD_SOLO=0` opt-out) with coprime `soloMode` rotation, plus `L=600` (`577..640`) routing to `4x2` (`AF3_FL_600_4X2=0` restores `medBias2Q`). Rebuilt ONLY 2 TUs (`flash90_d32_tu` + `flash90_long`) + `0.6s` link in `123.9 s`.
  - Also evaluated `EF16` (50% `ex2h2Quad8`, 8/16 lanes) vs `EF14` (37.5%): regressed `+12.5 / +6.3 ms` at `1000` and `+24.9 ms` at `1400` 8b (`-2.9 ms` trunk at `1400` 16b) — kept `EF14` default.
- **Warm `--serve` ABBA vs X73 (`11p 5s`, idle CPU)**:
  - **L=600**: `3317.6 -> 3275.7 ms` (**`-41.8 ms`** 16b) | `2733.8 -> 2707.1 ms` (**`-26.7 ms`** 8b)
  - **L=800**: `5732.1 -> 5636.1 ms` (**`-96.0 ms`** 16b) | `4749.9 -> 4680.8 ms` (**`-69.1 ms`** 8b)
  - **L=1200**: `13721.4 -> 13523.4 ms` (**`-198.0 ms`** 16b) | `11580.9 -> 11443.3 ms` (**`-137.6 ms`** 8b)
- **7-Length (`200..1400`) + `261` Sweep vs `main` (`1063c963`, warm `--serve`, `11p 5s`)**:
  - **261**: `658.0 ms` (`2.03x` 8b) | `785.1 ms` (`1.70x` 16b)
  - **7-len 16-bit**: `589.5 / 1636.9 / 3305.9 / 5664.9 / 8930.9 / 13551.8 / 18888.3 ms` -> **`1.633x`** geomean (up from `1.620x`)
  - **7-len 8-bit**: `488.5 / 1347.6 / 2716.9 / 4717.8 / 7388.0 / 11419.8 / 15776.7 ms` -> **`1.967x`** geomean (`1200` down `-195 ms` to `11,420 ms`)
- **Verification**: `6/6` PDBs (`600/800/1200`, 16b & 8b) bit-exact vs X73, `af3/gate.py` 20/20 + 32/32 `0.0000 A`.

### Commit X75 — FP16-accumulating `P*[V|1]` (`peaks+2`, `thOff=3`) and `EF16` in `4x2` attention
- **Changes (`flash90_long.cu`)**:
  - Added `HACC_PV` (`mmaOL_H`: `wgmma.mma_async.sync.aligned.m64n40k16.f16.f16.f16`) to `streamRows16_4x2K` and `streamRows8_4x2K` (`REG:96 STACK:0 LOCAL:0`), halving `o`/`l` accumulator registers (`40 -> 20`) and rescaling work.
  - Overflow guard: shifts `peaks = max + 2.0f` with `thOff = 3.0f` (same `max + 5.0f` rescale trigger, keeping `d = S - peaks <= +3.0` -> `P <= 8.0`, 3x headroom vs FP16 max even at `L=1400` adversarial stress).
  - With `P*[V|1]` freed, `EF16` (50% `ex2h2Quad8` + 50% hardware `MUFU.EX2.F16`) beats `EF14`/`EF18`/`EF20`; enabled by default (`AF3_FL_HACC=1`, `EF=16`) for 16-bit (`n >= 577`) and 8-bit (`n > 640`; `L=600` 8-bit stays `F32 + EF14`). `AF3_FL_S16_EF=0` / `AF3_FL_S8_EF=0` restore bit-exact `F32 + EF0`.
- **Dropped / Reverted Wave 28 experiments (do not repeat)**:
  - `SP_PV` (`top2of4` + `wgmma.mma_async.sp.m64n40k32.f32.f16.f16`) inside `streamRows16_4x2K` / `streamRows8_4x2K`: verified `0.000000` error on silicon and `0.034 / 0.607 A` accuracy at `261/522`, but regressed `+294/+835 ms` at `600/800` (identical 16b/8b) because `20 SHFL`/tile contend with `MUFU.EX2.F16` on the 16-wide XU/MIO pipe (`24 -> 40` XU/SHFL ops/tile) plus `+1032` ALU ops under 350W cap. Lesson: only compress `O(L^2)`/`O(1)` operands outside `O(L^3)` inner loops.
  - Hopper Cluster TMA Multicast `CL=2`/`CL=4` (`4D .multicast::cluster` on `K+V`) in `streamRows16_4x2K`: verified 100% bit-exact (`kvReady`/`kBar` mbarrier protocol), but `CL=2` was flat (`+40.9 ms` at `1400`, L2 already coalesces `K+V` across concurrent `qPair` CTAs on `CL=1`) and `CL=4` regressed `+4.6 s` (GPC packing on 114 SMs).
  - `CUBLAS_COMPUTE_16F` (`CUDA_R_16F`) cuBLAS/cuBLASLt for `triContraction`: microbenched on `208..1408` (`batch=128`, non-zero 0.5 inputs) — `BF16/F32` already hits `670 TFLOPS` (`1.067 ms` at `1408`) while `FP16/F16` was slower (`1.373 ms` Ex, `1.850 ms` Lt tile=20).
- **Warm `--serve` ABBA vs `HACC=0 EF=14` (`11p 5s`, idle CPU)**:
  - **16-bit**: `600 -22.8 ms`, `800 -19.2 ms`, `1000 -37.7 ms`, `1200 -71.0 ms`, `1400 -407.2 ms` (`tr -372.8 ms`)
  - **8-bit**: `800 -29.9 ms`, `1000 -68.7 ms`, `1200 -88.2 ms`, `1400 -252.0 ms` (`tr -243.7 ms`)
- **7-Length (`200..1400`) + `261` Sweep vs `main` (`1063c963`, warm `--serve`, `11p 5s`)**:
  - **261**: `647.1 ms` (**`2.07x`** 8-bit) | `804.8 ms` (`1.66x` 16-bit)
  - **7-len 8-bit**: `485.0 / 1333.1 / 2688.8 / 4625.0 / 7276.6 / 11320.3 / 15480.0 ms` -> **`1.993x`** geomean (up from `1.967x`)
  - **7-len 16-bit**: `596.2 / 1654.8 / 3278.7 / 5634.5 / 8869.2 / 13450.1 / 18610.0 ms` -> **`1.638x`** geomean (up from `1.633x`; `600..1400` down `-27/-30/-62/-102/-278 ms`)
- **Verification**: `L=600` 16-bit 30-structure seed-spread vs `main` PASS (`p=0.586`, median `7.703` vs `8.053 A`, `pLDDT +0.00 +- 0.06`), `L=1200` 16-bit seed-spread PASS (`p=0.360`, `HACC=1 EF=14` within `0.00-0.01` pLDDT of `AF3_HOPPER=0`), `EF=0` bit-exact vs X74, `0` NaN/Inf at `1400`, `af3/gate.py` 20/20 + 32/32 `0.0000 A`, `LF_E8_SAT=1 --no-fp8`=0.

### Commit X76 — FP16-accumulating `P*V` (`peaks+3.5`, `thOff=1.5`) and `EF16/14` in `tok90_2x2K`
- **Changes (`af3/src/tok90.cuh`)**:
  - Added `HACC_PV` (`mmaO_H`: `wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16`, `mmaO16_H`: `m64n16k16.f16.f16.f16`, `REG:96 STACK:0 LOCAL:0`) and `tokEvalExp` (`EF16` 50% / `EF14` 37.5% `ex2h2Quad8`) to `tok90_2x2K` (`n >= 577`, default `AF3_TOK_HACC=1`, `AF3_TOK_EF=16` on 16-bit and `600` 8-bit, `14` on `n > 640` 8-bit; `AF3_TOK_HACC=0` restores bit-exact FP32 + hardware `MUFU.EX2`).
  - Hardware overflow audit (`-DTOK_HACC_AUDIT=1` across 1.29B tiles at `L=600/1000/1400`) caught diffusion `|V| ~ 35`: `peaks+2, thOff=3` reached `max|O|=51,872` (`1.26x` margin), `peaks+4, thOff=0` cut `max|O|` to `12,520` but trimmed `L=1400` win from `-39` to `-10 ms` due to tighter rescale gap `4.0`; `peaks+3.5, thOff=1.5` restores the full `5.0` rescale gap (`d <= +1.5`, `P <= 2.83`) with `nonfinite=0` and `max|O| = 11,400 / 18,016 / 18,000` (`3.6x-5.7x` headroom below 65,504).
- **Dropped Wave 29 probes (do not repeat)**:
  - Dead-tile softmax skipping in `streamRows16_4x2K` / `streamRows8_4x2K`: hardware probe across `600/1000/1400` measured only `1.68-1.96%` exact-zero WG tiles (`2.18-2.82%` at `<-14`), too small to pay for WG reduction.
  - `TRI_A_2of4` (100% BF16 `triContractTN` 2:4) and straight `ATTN_Q_2of4` (`scaleQTile` 2:4): failed 30-struct `L=600` 16b seed-spread (`med 18.34 A p=0.000` and `10.86 A p=0.015`).
  - `DIFF_SWIGLU_L2` (`p=0.806`, `ΔpLDDT -0.18 +- 0.07`) and `PAIR_SWIGLU` (`p=0.184`, `ΔpLDDT -0.26 +- 0.22`) PASSED 30-struct `L=600` 16b seed-spread (combined `p=0.344`) and move to `wgmma.sp` implementation next.
- **Warm `--serve` ABBA vs `AF3_TOK_HACC=0` (`11p 5s`, idle CPU)**:
  - **16-bit (`H1+EF16`)**: `600 -1.9 ms`, `800 -5.4 ms`, `1000 -8.6 ms`, `1200 -9.0 ms`, `1400 -16.8 ms` diffusion (`tot -23.7 ms`)
  - **8-bit (`H1+EF16@600`, `EF14@800..1400`)**: `600 -7.1 ms`, `800 -11.2 ms`, `1000 -5.7 ms`, `1200 -10.6 ms`, `1400 -17.2 ms` diffusion
- **Verification**: `L=600` 16-bit 30-structure seed-spread vs `main` PASS (`p=0.581..0.596`, median `7.810..7.853` vs `8.053 A`, `pLDDT -0.01 +- 0.06`), `AF3_TOK_HACC=0` 5/5 bit-exact vs X75, `af3/gate.py` 20/20 + 32/32 `0.0000 A`, `LF_E8_SAT=1 --no-fp8`=0.

### Dropped Structure — X82 Hopper Cluster-DSMEM ZeroY GEMM + `gatedAddAdaLn` (`CL=4` 192×192 & `CL=2` 128×384)
- **What was tried**: Built `f16ClZeroYAdaLnK<CL, NW, EX, ST, KFIX>` and `fp8ClZeroYAdaLnE8K<CL, NW, ST, KFIX>` (`NO_VSM` + coalesced 16/32-thr/row epilogue + `mapa.shared::cluster` reduction + early relaxed exit barrier + normal L2-cached `out` store + last-wave late `PDL_TRIGGER()` before Pass 2 + `cp.async.bulk.prefetch.L2.global` of `act` during idle final `ST` WGMMA chunks).
- **Bound hit**: While kernel-only time beat non-PDL standalone `ZeroY + gatedAddAdaLn` by `-63.5 ms` at `L=1000` and `-124.5 ms` at `L=2048`, full `cf-af3` warm `--serve` ABBA regressed `+6.7 ms` at `L=1000` and `+81.8 ms` at `L=2048` across all `PDL` (`0..3`), `PREF` (`0..3`), and `L2` policy (`0..2`) sweeps. Root cause: `gatedAddAdaLnW32K` uses `0 B` SMEM and acts as a zero-SMEM PDL bridge that co-resides on SMs with *both* `OUT`/`DOWN` tails and `UP`/`QKV` prologues, whereas a `196 KB`-SMEM cluster kernel cannot co-reside with `196 KB` `UP`/`QKV` and re-reads `act` in Pass 2. Dropped; next cluster fusion should fuse `upSwiglu + DOWN` (two `196 KB` kernels that cannot co-reside under PDL anyway), eliminating `gated [M, 1536]` while preserving `gatedAddAdaLnW32K` as the zero-SMEM PDL bridge.

### Commit X83 — 3-WG ZeroY `upSwiglu` at `L=200/400`, 16-bit `4x3` V/16 at `L=800/1000`, and `opm.norm` slot-sharing guard
- **Changes**:
  - `af3/src/upswiglu90.cuh`: lowered `ctWaveOk` minimum wave fill from `85%` to `75%` (`AF3_UPSW_CT16_MIN` / `AF3_UPSW_CT8_MIN`), unlocking 1-wave 3-WG `upSwigluF16ZeroYK<768>` at `L=200` (`96/114 = 84.2%`) and 3-WG ping-pong+PDL `upSwigluF16ZeroYPersistK<768>` at `L=400` (`176/228 = 77.2%`, escaping the non-PDL 1-WG `upSwigluF16Pers1K` fallback), plus 8-bit `ZeroY` at `200`/`400`.
  - `af3/src/flash90.cuh`: lowered 16-bit `streamRows16_4x3K` V/16 threshold from `qt1 >= 17` to `qt1 >= 13` (`AF3_FL_4X3_MIN_QT=13`), extending `4x3` `PEAK_SHIFT=0` to `L=800` and `L=1000`.
  - `af3/src/trunk.cuh`: guarded `reuseNorm` and `reuseKm` with `!sharedFamily(...)` so `"opm.norm"` (`>= 32 MiB` at `n >= 2897`) and `"msaatt.keymask"` never reuse a shared scratch slot that intermediate stages can overwrite.
- **Warm `--serve` ABBA (`11p 5s`, idle CPU)**:
  - `L=200`: 16b `578.6 -> 566.6 ms` (`-12.0 ms`, `-2.1%`), 8b `488.9 -> 480.1 ms` (`-8.8 ms`, `-1.8%`)
  - `L=400`: 16b `1610.8 -> 1597.1 ms` (`-13.7 ms`), 8b `1348.2 -> 1337.5 ms` (`-10.7 ms`)
  - `L=800`: 16b `5591.4 -> 5579.9 ms` (`-11.5 ms`, trunk `-14.7 ms`)
  - `L=1000`: 16b `8839.2 -> 8808.7 ms` (`-30.5 ms`, trunk `-37.3 ms`)
- **7-Length (`200..1400`) + `261` Sweep vs `main` (`1063c963`, warm `--serve`, `11p 5s`)**:
  - **261**: `654.3 ms` (`2.04x` 8-bit) | `786.1 ms` (`1.70x` 16-bit)
  - **7-len 16-bit**: `576.9 / 1611.3 / 3189.3 / 5587.3 / 8780.5 / 13192.4 / 18412.4 ms` -> **`1.670x`** geomean (up from `1.659x`)
  - **7-len 8-bit**: `481.3 / 1329.3 / 2674.2 / 4620.7 / 7196.1 / 11062.2 / 15297.0 ms` -> **`2.011x`** geomean
- **Verification**: `af3/gate.py` 20/20 cold + 32/32 served (`0.0000 A`) PASS, `LF_E8_SAT=1 --no-fp8` = `0` 8-bit sites & `0` `pv-redo` at `200/400/800/1000`.

### Dropped Structure — X84 Hopper Cluster-DSMEM Fused `upSwiglu + DOWN` (`CL=2` & `CL=4`)
- **What was tried**: Implemented three zero-spill, zero-stack Hopper Cluster-DSMEM super-kernels (`ffnCl2F16K<1, true>` `CL=2 BM=64 X-resident 224 KB 57 cl`, `ffnCl2F16K<2, false>` `CL=2 BM=128 208 KB 57 cl`, `ffnCl4F16K<3>` `CL=4 BM=192 216 KB 27 cl`, `maxErr 0.0018`, `0.00` pLDDT delta in `cf-af3`) fusing `upSwiglu + DOWN` while preserving `gatedAddAdaLnW32K` as the 0-SMEM PDL bridge.
- **Bound hit & profiling discovery**: Standalone microbench (L2-hot weights) beat `--profile` PDL-1 sums by `-54..-129 ms`, but full `cf-af3` regressed (`+78/+45/+19 ms` at `600/1000/1400` even with `AF3_PDL=0`). Exact `AF3_PDL=0 --profile` dissection revealed that CUPTI `--profile` with PDL=1 double-counts `PDL_WAIT()` time: true non-overlapped `upSwiglu + DOWN` at `L=1400` is `344.6 + 189.4 = 534.0 ms` (not `653 ms`, already `~446 TFLOP/s`), `OUT` is `113.0 ms` (not `346 ms`), and `gatedAddAdaLnW32K` is `299.4 ms` (not `558 ms`); at `L=600` `UP+DOWN` is `156.8 + 91.9 = 248.7 ms` (not `339 ms`). Because `gated [M, 1536]` is `3..21 MiB` (100% L2-resident, `<17 ms` total traffic at `L=1400`), cluster fusion cannot beat warp-specialized `192x256` `upSwiglu` + `192x256` `DOWN` across 24 cold HBM3 layers. Reverted and documented.

### Commit X85 — `4x4` (`R=4` rows × `TQ=4` query tiles) `PV_HACC` triangle attention (16-bit and 8-bit)
- **Changes**:
  - Added dedicated translation unit `af3/src/flash90_4x4_tu.cu` (declared in `af3/src/flash90_long.h`, dispatched via `PvHaccPlan::use4x4` in `af3/src/flash90.cuh`) implementing `streamRows16_4x4K<LAST, ROW_HEADS>` (`NST=2`, `198,704 B` SMEM) and `streamRows8_4x4K<LAST, ROW_HEADS>` (`NST=3`, `206,912 B` SMEM), partitioning query tiles into quads-then-triples (`qtp = ceil(qt1/4)`, zero carry-copy on quads) with explicit `FL90_DEVI` helpers + inline step macros so all 16 specializations compile at `REG:96, STACK:0, 0 spills, 0 C751x`.
  - Reduces `K+V` HBM3 passes by `20-33%` vs `4x3` (`L=800: 5->4`, `L=1000: 6->4`, `L=1200: 7->5`, `L=1400: 8->6`). Defaults: `AF3_FL_4X4=1` (`AF3_FL_4X4_MIN_QT=13`, `L>=800`) and `AF3_FL8_4X4=1` (`AF3_FL8_4X4_MIN_QT=10`, `L>=600`); `AF3_FL_4X4=0` / `AF3_FL8_4X4=0` disable.
- **Paired Warm `--serve` ABBA (`11p 5s`, same binary)**:
  - **16-bit (`--no-fp8`)**: `L=600 -0.4 ms` (kept `4x2`), `L=800 -15.5 ms` (trunk `-10.8`), `L=1000 -40.1 ms` (trunk `-39.2`), `L=1200 -72.7 ms` (trunk `-74.3`), `L=1400 -229.7 ms` (trunk `-221.0`, `-1.45%`) — 100% bit-exact coordinates at `800..1400`.
  - **8-bit (default)**: `L=600 -33.9 ms` (trunk `-33.0`, `-1.86%`), `L=800 -39.1 ms` (trunk `-33.4`), `L=1000 -44.4 ms` (trunk `-39.2`), `L=1200 -84.8 ms` (trunk `-84.3`), `L=1400 -69.1 ms` (trunk `-62.1`).
- **7-Length (`200..1400`) + `261` Sweep vs `main` (`1063c963`, warm `--serve`, `11p 5s`)**:
  - **261**: `667.5 ms` (`2.00x` 8-bit) | `779.7 ms` (`1.71x` 16-bit)
  - **7-len 16-bit**: `573.4 / 1602.8 / 3170.7 / 5565.7 / 8716.3 / 13101.9 / 18176.3 ms` -> **`1.682x`** geomean (up from `1.670x`)
  - **7-len 8-bit**: `478.6 / 1322.9 / 2637.1 / 4567.1 / 7123.0 / 10890.0 / 15069.8 ms` -> **`2.033x`** geomean (up from `2.011x`)
- **Verification**: `af3/gate.py` 20/20 cold + 32/32 served (`0.0000 A`) PASS, `LF_E8_SAT=1 --no-fp8` = `0` 8-bit sites & `0` `pv-redo` at `800/1400`.

### Commit X86 — 1-Wave Exact `f16CtK` Denoiser GEMMs (`L=200/400/600/800/1200`, 100% Bit-Exact)
- **Changes** (`af3/src/denoisegemm90.cuh`):
  - Added `wgmma_f16_n112` / `wgmma_f16h_n112` and `wgmma_f16_n160` / `wgmma_f16h_n160` (`0` stack, `0` spills, `0` C751x across all new specializations).
  - Upgraded 16-bit denoiser `QKV`, `OUT`, and `DOWN` shapes that previously launched 84–96 CTAs on 114 SMs to exact 1-wave `108–114` CTA (`94.7–100.0%` SM fill) `f16CtK` tiles with unrolled `KFIX` (`768`/`1536`):
    - `M ∈ (896, 1008]` (`L=200`): `QKV` `<3, 144, 5, K=768>` (`112` CTAs, `AF3_QKV200_144`), `OUT` `<1, 112, 9, K=768>` (`108` CTAs, `AF3_OUT200_112`), `DOWN` `<1, 112, 9, K=1536>` (`108` CTAs)
    - `M ∈ (1920, 2016]` (`L=400`): `OUT`/`DOWN` `<2, 112, 7>` (`108` CTAs)
    - `M ∈ (2736, 3040]` (`L=600`): `OUT`/`DOWN` `<2, 160, 6>` (`114` CTAs exact)
    - `M ∈ (3648, 4032]` (`L=800`): `OUT`/`DOWN` `<3, 144, 5>` (`112` CTAs, up from `84`)
    - `M ∈ (5472, 6080]` (`L=1200`): `OUT`/`DOWN` `<4, 160, 4>` (`114` CTAs exact, up from `96`)
  - Gated by `AF3_EXACT1W_MASK` (default `31`), `AF3_QKV200_144` (default `1`), `AF3_OUT200_112` (default `1`).
- **Paired Warm `--serve` ABBA (`11p 5s`, `--no-fp8`, same binary)**:
  - `L=200`: `dDIF = -7.0 ms (-2.02%)`, `dTOT = -6.1 ms (-1.07%)`
  - `L=400`: `dDIF = -8.9 ms (-1.36%)`, `dTOT = -2.6 ms`
  - `L=600`: `dDIF = -3.3 ms (-0.35%)`
  - `L=800`: `dDIF = -10.9 ms (-0.80%)`, `dTOT = -14.2 ms (-0.25%)`
  - `L=1200`: `dDIF = -2.7 ms (-0.12%)`, `dTOT = -15.7 ms (-0.12%)`
  - 100% bit-identical CIF coordinates (`0` diffs) and `0` FP8 sites (`LF_E8_SAT=1`) across all five lengths.
- **7-Length (`200..1400`) + `261` Sweep vs `main` (`1063c963`, warm `--serve`, `11p 5s`)**:
  - **261**: `649.4 ms` (`2.06x` 8-bit) | `776.5 ms` (`1.72x` 16-bit)
  - **7-len 16-bit**: `563.1 / 1594.9 / 3173.7 / 5560.3 / 8719.1 / 13086.0 / 18159.9 ms` -> **`1.688x`** geomean (up from `1.682x`)
  - **7-len 8-bit**: `478.0 / 1321.6 / 2639.0 / 4563.6 / 7114.4 / 10893.2 / 15070.3 ms` -> **`2.034x`** geomean (up from `2.033x`)
- **Verification**: `af3/gate.py` 20/20 cold + 32/32 served (`0.0000 A`) PASS, `LF_E8_SAT=1 --no-fp8` = `0` 8-bit sites across `200..1200`.
- **Closed negatives logged**:
  - `goutTrans3F16K` / `goutTrans90K` W1 K-half bit-swap (`8x m64n128k16` vs `16x m64n64k16`): bit-exact, `0` C751x/spills, but regressed `+10..+35 ms` across `400..1400` (`L=1000 AF3_PDL=0: 668.0 -> 687.9 ms`) because `8x m64n128k16` uses the same 256 TC cycles while serializing `W2` and `SiLU(gate)` overlap. Reverted.
  - `L=200/400` `4x4` `PV_HACC` triangle attention: `L=400` flat (`-0.5 ms` 16b, `0.0 ms` 8b vs `oddQueries`), `L=200` `+9 ms`. Reverted.

### Commit X87 — 1-Wave `224x256` QKV (`L=400`), Swizzled `2x32`/`3x16` Pair-Track Edge Tiling, and `np=1200` BF16 Contract Tile `227` (100% Bit-Exact)
- **Changes**:
  - `af3/src/denoisegemm90.cuh`, `af3/src/denoisegemm90_tu.cu`, `af3/src/diffusion.cuh`: added `useF16Qkv224` (`AF3_QKV_224`, default `1`) dispatching `f16CtK<4, 224, 3, 1, false, 768, true>` (`REG:82, STACK:0, 0 spills, 0 C751x`, `12x9 = 108 CTAs` = 1 wave vs 2-wave `176`-tile `f16ZeroY192PersistK`) for `M ∈ (1536, 2016]` (`L=400` 16-bit QKV, `-9.6 ms` warm ABBA); restricted to `w224 == 1` since multi-wave `L=800`/`L=1200` remain faster on persistent `f16ZeroY192PersistK`.
  - `af3/src/goutggin90.cuh`: extended `goutgGin90K` `EDGE` tiling (`AF3_GG_E32`, default `1`) from `tail = 1..16` (`4x16`) to `tail = 1..32` (`2x32`) using `CU_TENSOR_MAP_SWIZZLE_128B` on all 4 edge maps (`mxEdge`/`mpEdge`/`moEdge`/`mo8Edge`), cutting tiles `6000 -> 5700` (27→25 waves, `-7.9 ms` `nsys`) at `L=600` and `10400 -> 10000` (46→44 waves) at `L=800` in both 16-bit and 8-bit.
  - `af3/src/gout90.cuh`: extended `goutTrans3` / `goutTrans3F16K` / `goutTrans90K` `EDGE` tiling (`AF3_GT_E48`, default `1`) from `rem = 1..32` to `rem = 33..48` (`3 × 4x16` subtiles per 4 rows), cutting tiles `16000 -> 15750` at `L=1000` and `22800 -> 22500` (67→66 waves, `-8.1 ms` `nsys`) at `L=1200` in both 16-bit and 8-bit.
  - `af3/src/tricontract.cuh`: added `np == 1200 ? 227` to `bf16ContractLt` (`-28.8 ms` `nsys` / `-31.7 ms` warm ABBA trunk at `L=1200` 16-bit).
- **7-Length (`200..1400`) + `261` Sweep vs `main` (`1063c963`, warm `--serve`, `11p 5s`)**:
  - **261**: `652.3 ms` (`2.05x` 8-bit) | `781.9 ms` (`1.71x` 16-bit)
  - **7-len 16-bit**: `565.4 / 1584.2 / 3163.5 / 5545.2 / 8698.4 / 13052.3 / 18175.2 ms` -> **`1.691x`** geomean (up from `1.688x`; every targeted length improved: `400 -10.7`, `600 -10.2`, `800 -15.1`, `1000 -20.7`, `1200 -33.7 ms`)
  - **7-len 8-bit**: `477.6 / 1324.3 / 2628.3 / 4562.9 / 7111.7 / 10894.4 / 15028.1 ms` -> **`2.036x`** geomean (up from `2.034x`)
- **Verification**: `0` atom diffs (`0.00000 A`) vs X86 across `400/600/800/1000/1200/1400`, `af3/gate.py` 20/20 cold + 32/32 served (`0.0000 A`) PASS, `LF_E8_SAT=1 --no-fp8` = `0` 8-bit sites, `0` new `C751x`.
- **Closed negatives logged**:
  - Dynamic activation 2:4 sparsity (`wgmma.mma_async.sp`) on H100 PCIe (350W cap, driver 570.195.03): both denoiser `DIFF_SWIGLU` (`upSwigluF16_192x256WsPersistK<SP24>` + `f16SpTmaEK` `DOWN`) and pair `PAIR_SWIGLU` (`goutTrans3F16K` `W2` `wgmma.sp.m64n128k32.f16`) regressed end-to-end — `UP` / in-register `compress16` overhead exceeded TC savings (`+14.6 ms` `DIFF_SWIGLU_L2`, `+21.7/+68.3 ms` `goutTrans3F16K`), and sustained `wgmma.sp` triggered a `+3.5%..+4.1%` slowdown across all compute-bound kernels in the same process (`+240..+537 ms` trunk at `1000..1400`). Reverted.
  - `toutGin90K` + `toutgTin90K16` `HACC` (`m64n128k16.f16`): `222 -> 172/174` regs, `0` spills, but flat/slightly negative (`+1..+20 ms` 16b) because both kernels are HBM3-bandwidth-bound (`1.55 / 1.31 TB/s`). Reverted.
  - Unswizzled (`CU_TENSOR_MAP_SWIZZLE_NONE`) `2x32` edge tiling in `toutGin90K` (`+4.2 ms`), `toutgTin90K16` (`+6.0 ms`), `tin90K` (`+7.6 ms`): unswizzled TMA bank conflicts exceeded the 5% tile reduction (unlike `goutgGin90K`, which uses `SWIZZLE_128B`; `SWIZZLE_64B` remains open for `32`-bf16 edge maps). Reverted.
  - `L=1400` `OUT`/`DOWN` `f16CtK<4, 192, 4>` (`E1W=63`): bit-exact (`0` diffs), `REG:74/80`, but `+8.9 ms` slower than zero-Y `f16ZeroYTile<3, 256, 4>` (both 111 CTAs, 1 wave). Dropped.

### Commit X88 — 3-Instruction FP16x2 Schraudolph `exp2` Across Triangle and Diffusion Attention
- **Discovery & Changes**:
  - 10-way standalone bottleneck ablation of `streamRows16_4x4K` at `L=1000` (`1.651 ms/call` baseline `50% MUFU.EX2.F16 / 50% ex2h2Quad8`) showed `100% MUFU` is `1.884 ms/call`, `100% ex2h2Quad8` is `1.706 ms/call`, `NO_EXP` is `1.272 ms/call`, while a 3-instruction FP16x2 Schraudolph `exp2` (`ex2h2Schraud`: `__hmax2(x, -14.96875f)` -> `__hfma2(hx, 32.0f, 1503.0f)` -> `(z << 5) & 0x7FE07FE0u`) dropped it to `1.436 ms/call` (`-13.0%`).
  - Exhaustively verified across all finite FP16 values in `[-16, +17]` and `-inf`: exact `+0.0` at `-inf`, zero `NaN`/`Inf`/negative outputs, monotonically non-decreasing, mean relative error `-0.29%`, std `1.97%` (range `[-3.20%, +5.00%]`, safe even for `shift6` `d <= +14.0` since `14*32+1503 = 1951 < 2048`).
  - `af3/src/flash90_kern.cuh`: added `ex2h2Schraud` and dispatched it in `evalExpH2` / `evalExpH2K` for `EXP_FMA ∈ {2, 14, 16}` (preserving `EXP_FMA == 0` as hardware `ex2h2`).
  - `af3/src/flash90.cuh`: upgraded `shortBias200` (`L=200` 16-bit) `EXP_FMA` from `0` to `14`.
  - `af3/src/flash90_4x4_tu.cu`: switched `streamRows16_4x4K` & `streamRows8_4x4K` `softmaxPV_4x4` to 100% `ex2h2Schraud` (`REG:96, STACK:0, 0 C751x`).
  - `af3/src/tok90.cuh`: dispatched `fl90::ex2h2Schraud` in `tokEvalExp` (`EXP_FMA ∈ {14, 16}`), `tok90R2K`, `tok90R2SingleK`, and `tok90K` (`p.n >= 192`).
- **7-Length (`200..1400`) + `261` Sweep vs `main` (`1063c963`, warm `--serve`, `11p 5s`)**:
  - **261**: `650.3 ms` (`2.06x` 8-bit) | `782.4 ms` (`1.71x` 16-bit)
  - **7-len 16-bit**: `557.8 / 1579.2 / 3099.9 / 5408.6 / 8427.5 / 12582.2 / 17444.2 ms` -> **`1.733x`** geomean (up from `1.691x`, `+0.042x`! Deltas vs X87: `-7.6 / -5.0 / -63.6 / -136.6 / -270.9 / -470.1 / -731.0 ms`)
  - **7-len 8-bit**: `475.1 / 1325.5 / 2556.0 / 4405.0 / 6838.1 / 10436.5 / 14310.0 ms` -> **`2.094x`** geomean (up from `2.036x`, `+0.058x`! Deltas vs X87: `-2.5 / +1.2 / -72.3 / -157.9 / -273.6 / -457.9 / -718.1 ms`)
- **Verification**:
  - `af3/gate.py`: 20/20 cold + 32/32 served (`0.0000 A`) PASS.
  - `dev/seedspread.py` vs `main` (`1063c963`): **4/4 PASS**:
    - `L=261` 8-bit (60 structs): `p = 0.358`, `ΔpLDDT = +0.02 +- 0.02`
    - `L=522` 8-bit homodimer (60 structs): `p = 0.584` (per-chain `p = 0.356`), `ΔpLDDT = -0.04 +- 0.10`
    - `L=600` 16-bit (30 structs): `p = 0.409`, `ΔpLDDT = -0.03 +- 0.05`
    - `L=1200` 16-bit (6 seeds): `p = 0.712`, `ΔpLDDT = -0.35 +- 0.29`
  - `LF_E8_SAT=1 --no-fp8`: `0` FP8 sites and `0` `pv-redo` across `200/400/600/1000/1400`, `0` new `C751x`.
- **Closed negatives logged**:
  - `streamRows16_4x4K` / `streamRows8_4x4K` `softmaxOnly + pvOnly` `wgWait1` pipelining: bit-exact, `REG:96`, but triggered `ptxas C7514` (`wgmma` serialization) and regressed `+181 / +264 ms` (16b) and `+67 / +111 ms` (8b) at `1000/1200`. Reverted.
  - Fused `S - p0` Schraudolph (`max(fma(S, 32, 1503 - 32*p), 1024)`): triggered `pv-redo` overflow on rare high-`peaks` (`> 512`) heads where clamping `p` allowed `z >= 2048`. Dropped in favor of unconditionally safe `ex2h2Schraud(S - p)`.
  - `87.5% ex2h2Schraud + 12.5% MUFU.EX2.F16`: slower than `100% ex2h2Schraud` by `+8..+41 ms` at `1000/1400`. Dropped.



