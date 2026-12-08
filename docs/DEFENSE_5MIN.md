# 5-minute defense package

Timing: ~3:45 speech + ~1:00 live demo + ~0:15 buffer. 8 slides max.
Rule for 5 minutes: ONE slide per method, ONE results table, ONE failure case.

**Optional add-on: 90-second code walkthrough** (if your slot is closer to 6–7
minutes, or if the professor asks to see the code). Script below — integrate it
between the results slide and the demo, and trim the failure-case narration to
compensate.

---

## Speech script (with slide cues and timings)

**[Slide 1 — title] (0:00–0:15)**
"Industrial Visual Anomaly Detection and Defect Localization. I built a system that
learns what a *good* product looks like — from defect-free images only — and then
flags, scores, and localizes defects it has never seen."

**[Slide 2 — the problem] (0:15–1:00)**
"In industrial quality inspection, defects are rare and diverse: scratches, dents,
missing parts, contamination — you can't collect labelled examples of every defect
type, so classic supervised classification doesn't apply. The setting is called
cold-start or one-class anomaly detection: training sees only normal products, and
the test set contains both normal and defective items with pixel-level ground truth.
The benchmark is MVTec AD — fifteen industrial categories; I benchmark on seven,
covering textures like grid and carpet, and objects like bottles and transistors."

**[Slide 3 — what the system outputs] (1:00–1:30)**
"Given a new image, the system produces three things: an anomaly score, a
normal-or-anomalous classification, and a pixel-level heatmap showing *where* the
defect is. I implemented three methods of increasing sophistication and compared
them under identical conditions."

**[Slide 4 — the three methods] (1:30–2:45)**
"First, a convolutional autoencoder baseline: trained to reconstruct normal images;
whatever it reconstructs badly is suspicious. It's simple, but it blurs sharp
detail, so reconstruction error fires on every edge — not just defects.
Second, PaDiM: a frozen pretrained network describes every image patch as a
feature vector; for each patch location we fit a multivariate Gaussian on the
training normals, and score by Mahalanobis distance — how atypical the patch is in
correlated feature space. Fit takes seconds; localization is sharp.
Third, PatchCore: instead of modeling distributions, it stores *all* normal patch
features in a memory bank, compresses it with a greedy coreset that preserves
coverage, and scores a patch by its distance to the nearest memory entry — if any
single patch has no normal match, the product is rejected."

**[Slide 5 — evaluation] (2:45–3:10)**
"Evaluation is threshold-free where possible: image and pixel AUROC, average
precision, and AUPRO, which requires every connected defect region to be found —
pixel AUROC alone is dominated by easy background. For classification, the
threshold is the 99th percentile of scores on held-out *training* normals — the
test set never influences it, so there is no data leakage."

**[Slide 6 — results] (3:10–3:40)**
"Results, seven-category means: the autoencoder reaches 0.71 image AUROC — near
chance on categories like carpet. PaDiM jumps to 0.96 with three-second fitting.
PatchCore is best at 0.995 average AUROC and 0.94 AUPRO, at roughly thirty
milliseconds per image on a consumer GPU. The most interesting single number:
transistor — the autoencoder scores 0.57, essentially chance, while PatchCore
reaches 0.999."

**[Slide 7 — failure case] (3:40–3:55)**
"Failure analysis is where the methods reveal their assumptions: PaDiM's worst
misses on cable are 'cable_swap' defects — two wires exchanged between positions.
Each location locally looks like a normal wire, so per-location Gaussians miss the
global inconsistency. PatchCore catches these — 0.996 versus 0.887 — because its
memory bank is shared across locations."

**[Slide 8 — demo] (3:55–4:55)**
"Let me show it live." *(demo, see below)*

**[Slide 9 — close] (4:55–5:00)**
"To conclude: three normality models — reconstruction, per-location Gaussians, and
a coreset-compressed memory bank — compared honestly on a standard benchmark, with
a working demo. The code, all results, and documentation are public. Thank you."

---

## Live demo plan (60–75 seconds)

**Preparation (before you enter the room):**
1. `python scripts/demo.py` already running; browser open at http://127.0.0.1:7860.
2. WARM IT UP: run one prediction (patchcore/bottle) — first load pulls the
   backbone from cache; you don't want that delay live.
3. On the desktop, two images ready:
   - `data/mvtec_ad/bottle/test/broken_large/000.png` (defect)
   - `data/mvtec_ad/bottle/test/good/005.png` (normal)
4. Fallback: screenshots of the same two predictions in `outputs/demo_fallback/`
   (make them with the same script paths) — if anything fails, show them and say so.

**Script (narrate while clicking):**
1. "PatchCore, bottle model — trained only on two hundred defect-free bottles."
2. Upload broken image → point at score vs threshold, "ANOMALOUS", and the heatmap:
   "the hotspot sits exactly on the broken region — localization from a score-max
   over patches."
3. Upload good image → "NORMAL, score well below the threshold."
4. Optionally switch to the autoencoder and re-upload the broken bottle: "the
   baseline calls this NORMAL — that's the 0.86 versus 1.0 gap from the table."
   *(Strong closer if time permits; skip if tight.)*

---

## Code walkthrough (90 seconds, optional)

**Format advice:** use screenshots as slides, not a live editor — fonts, scrolling
and zooming eat your time. Three slides, ~30 seconds each. Everything shown here is
heavily commented in the repo, so anyone can follow along afterwards.

### Slide A — the shared interface + PaDiM's core (`padim.py::fit`, ~35s)

Show: the five-line block of `fit()` that estimates the Gaussians
(mean → centered → covariance einsum → `0.01 * eye` → invert).

Say:
"All three detectors implement the same contract — `fit` on defect-free data,
`predict` returns a score and a map — which is what makes the comparison fair.
Here's the entire PaDiM 'training'. Four lines: per patch location, the mean of the
training embeddings; the sample covariance via one einsum — an outer product
summed over images; add a small diagonal — shrinkage, so the covariance is
invertible with few samples; and invert once, because the Mahalanobis distance at
test time only ever needs the inverse. That's the whole model — no gradient
descent, which is why fitting takes three seconds."

### Slide B — PatchCore's coreset (`patchcore.py::_greedy_kcenter`, ~30s)

Show: the k-center loop (the `for` loop with `d2min.argmax()` and the
`||a−b||² = ||a||² + ||b||² − 2a·b` update).

Say:
"PatchCore's signature piece is the greedy coreset. We keep, for every patch in the
memory bank, its distance to the nearest already-selected point. Each iteration we
take the farthest one — the least-covered point — and shrink everyone's distance
with one matrix-vector product, using the squared-norm-minus-twice-dot-product
identity, so no Python loop over pairs. Repeat to ten percent. Random subsampling
would drop whole clusters; this guarantees coverage. There is a unit test that
verifies exactly this property on clustered toy data."

### Slide C — the leakage guard + metrics (`metrics.py`, ~25s)

Show: `calibrate_threshold` (3 lines) and mention `aupro`.

Say:
"And this is why the evaluation is honest: the classification threshold is the 99th
percentile of scores on held-out *training* normals — three lines, test data never
involved. The AUPRO metric sweeps all thresholds in one sorted pass over pixels and
integrates per-region overlap — its unit test checks an analytically hand-computed
case, so the numbers you saw are provably what I claim they are. Thirty-two tests
like that cover the whole pipeline."

**Transition to demo:** "So that's the code — let me show it running."

---

## Q&A bank

### Q: What is your contribution compared to already existing products?
"Two things, and I want to be precise about both. First, this is an engineering and
scientific contribution, not a new algorithm: I implemented PaDiM and PatchCore
from their papers — anomalib exists, but I wrote the core logic myself and
validated my numbers independently. Second, the contribution is the *comparison and
the honesty*: same protocol, same backbone, leakage-free thresholds, failure-case
analysis — most papers report only their best method. Commercial products like
MVTec's own HALCON or Cognex solve the same task as closed black boxes; what I
built is reproducible, documented line by line, and free — the difference between a
product and a piece of science you can defend."

### Q: How can you efficiently test it without an assembly line at home?
"Three levels. First, the assembly line is simulated by MVTec AD — it IS the
standard proxy: real industrial cameras, real defects, pixel ground truth, and a
fixed protocol everyone in the field uses, so my numbers are comparable to the
papers. Second, testing methodology replaces volume: instead of thousands of line
images, I use a held-out validation split to calibrate the threshold and a labelled
test set to measure — a few hundred images give statistically meaningful AUROC.
Third — and this is actually a planned extension — a home setup works too: 3D-print
a handful of identical parts, photograph twenty normals under a fixed lamp and
camera position, add physical defects like scratches or a deliberately mis-printed
part, and the same pipeline fits a new category model in minutes. Fixed setup
matters more than an actual factory."

### Q: Are there objects that won't be recognized — or that get flagged as anomalies (e.g. a car)?
"Yes, and it's important to state the boundary clearly. The system is
*per-category*: a model fitted on bottles only knows bottles. Show it a car and
every patch is far from its memory bank — so it correctly says 'this is not a
normal bottle', but the heatmap is meaningless; it's an out-of-distribution input,
not a defect on a bottle. Within the intended category, false alarms happen too:
PatchCore flags carpets with unusual but valid yarn patterns — I show that in the
failure analysis. And because features come from an ImageNet-pretrained network,
objects very far from its training data get weaker representations. The honest
claim is: it generalizes across defect types, not across product categories —
that's by design, since each category has its own model fitted in seconds."

### More questions to expect

**Q: Why does PatchCore beat PaDiM?**
"Non-parametric versus parametric. PaDiM assumes each patch location is an
independent Gaussian — that misses global inconsistencies, like cable_swap, where
every location is locally plausible but jointly wrong. PatchCore's bank is shared
across all locations and images, so any normal patch anywhere can vouch for a test
patch; plus coreset subsampling keeps the coverage that random subsampling loses."

**Q: Why does the autoencoder fail?**
"The bottleneck forces it to drop high-frequency detail, so it *blurs* — and MSE
then fires on every sharp edge, defect or not. On stochastic textures like carpet
it lands at chance: texture defects reconstruct 'well enough'. Ranking whole images
sometimes works anyway; pixel localization fails — you can see all grid wires
glowing in the overlay."

**Q: Walk me through the Mahalanobis distance. (whiteboard likely)**
"D of x = sqrt((x−μ)ᵀ Σ⁻¹ (x−μ)). Euclidean distance treats all directions equally.
The covariance Σ captures how features vary *together*; its inverse rescales space
so that moving along a direction where normals vary a lot is cheap, and along a
tight direction is expensive. It's a distance measured in units of the
distribution's own spread." *(Be ready to draw the ellipse picture.)*

**Q: How is the classification threshold chosen without touching test data?**
"I hold out ten percent of the training normals — images the model never fitted on
— score them, and take the 99th percentile as the threshold. Anything rarer than
that among known normals is suspicious. AUROC and AP don't need a threshold at
all; the confusion-matrix numbers do, and they come solely from that validation
split."

**Q: Why AUPRO and not just pixel AUROC?**
"Pixel AUROC counts pixels, and background pixels dominate — one huge correctly
found defect can hide ten missed small ones. AUPRO averages, per defect REGION, the
fraction found, and integrates that against the false-positive rate. It penalizes
missing whole defects, which is what an inspector cares about."

**Q: Can it detect a defect type it never saw in training?**
"Yes — that's the entire premise. Training uses only normal images; every defect in
the test set is unseen by construction. What it cannot do is defects that look
exactly like normal variation, or defects present in so many training images that
they became part of the 'normal' model."

**Q: Could this run in real time on a factory line?**
"PaDiM runs at seven milliseconds per image on my GPU — real-time by any measure.
PatchCore at thirty milliseconds is still fast; smaller coresets or an approximate
nearest-neighbor index would cut it further, at a small accuracy cost. On CPU it
would need optimization — that trade-off is documented."

**Q: Your PaDiM/PatchCore is not exactly the papers. Why?**
"Documented, deliberate deviations: layers two and three instead of one-two-three
and two hundred instead of five hundred fifty dimensions — roughly four times less
memory for no measurable quality change; and I skip PatchCore's softmax
re-weighting. The core mechanisms — per-patch Gaussians with shrinkage, greedy
k-center coresets, nearest-neighbor scoring — follow the papers exactly. My results
land where the papers' numbers suggest they should, which validates the
implementation."

**Q: How many images would a new product need?**
"A few hundred normals is comfortable — that's what MVTec provides. The PatchCore
paper shows the method stays competitive in the few-sample regime; in my own
synthetic tests ten images already separate clean from defective. The practical
cost is the photography setup, not the count: fixed camera, lighting, background."

**Q: What are the main limitations?**
"Three: features are frozen from ImageNet — no adaptation to the target domain;
robustness to lighting or camera changes is untested — the model assumes a stable
setup like the training images; and PatchCore's memory and fit time grow with
dataset size — coresets mitigate but don't eliminate that."

**Q: What would you do with more time?**
"EfficientAD, which distills the teacher-student pair and reaches millisecond
latencies; the VisA dataset as a second benchmark; and the 3D-printed custom parts
to demonstrate transfer outside MVTec. Lighting robustness would be the most
scientifically interesting — augmentation or feature adaptation."

---

## Slide list (8 slides, +3 if the code walkthrough is included)
1. Title
2. Problem & setting (MVTec AD, one-class, what the system outputs)
3. Three methods (one compact diagram: AE / PaDiM / PatchCore)
4. Evaluation methodology (metrics + no-leakage threshold)
5. Results table (7-category means) + `outputs/benchmark/summary_7cat.png`
6. Failure case (cable_swap figure)
7. Code walkthrough (optional: A — PaDiM fit, B — k-center coreset, C — threshold guard)
8. Demo (live)
9. Conclusion + repo link
