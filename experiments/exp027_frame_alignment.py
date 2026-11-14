"""exp027: electrode-frame alignment — the same gesture lands on different channels for different people.

Finding. People wear the band differently (rotated / mirrored / shifted; the accelerometer's gravity axis is
flipped in 9 of 28 train recordings) and keep their own way across sessions. Per-session whitening removes a
recording's average covariance but leaves any ROTATION of the whitened channels free, so a new person's
patterns arrive "scrambled" for a model trained on other people. src/frames.py estimates one orthogonal 8x8
matrix Q per recording: with labels for train recordings (generalised Procrustes of class-mean patterns),
WITHOUT labels for a new file (protocol-constrained Procrustes from many starts, then a soft choice among the
candidates by how well a classifier trained in the common frame agrees with the frame-agnostic ensemble).

This script
  1. evidence: gravity axis per recording; pattern agreement same person vs other people, before / after;
  2. NESTED CV (session and person): in every fold the common frame, templates and "canonical" classifiers
     are built from the training recordings only; held-out recordings are aligned without their labels;
  3. ensemble D = ensemble C (12 members, exp024) + canonical members; protocol decoding; self-training;
  4. results by hardware site (50 Hz / 60 Hz mains) and per recording -> site-aware pipeline E:
     50 Hz hardware: D; 60 Hz hardware: the 7 feature models of C (no alignment, no CNN members);
  5. test set: submissions/exp027_E_frames.csv, plus the frames of every fold for exp028 (aligned CNNs).

Batch step: the alignment uses all (unlabeled) windows of one file, like protocol decoding and self-training.

Run: python -I -u experiments/exp027_frame_alignment.py 2>&1 | tee logs/exp027.log
"""
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import adapt, frames
from src.data import CLASSES, ROOT, load, make_test_windows, make_train_windows
from src.features import cached_extract, session_normalize_ref
from src.folds import make_folds, person_of
from src.preprocess import mains_hz, notch_mains_all
from src.riemann import cached_covariances, reference, tangent_at, tangent_features

T0 = time.time()
log = lambda msg: print(f"[{time.time() - T0:5.0f} s] {msg}", flush=True)
pd.set_option("display.width", 250)
OOF = ROOT / "data/processed/oof"
SIXTY_HZ = [10, 11, 15, 16, 22, 23, 24]                  # train recordings with 60 Hz mains (exp008)
ST = dict(w=0.5, iters=3, C=0.2, dims=(10, 20))          # self-training settings of exp022, unchanged
BETA, TOP = 1.0, 3                                       # soft choice among candidate frames (src/frames.soft_pick)
mf1 = lambda a, b: f1_score(a, b, average="macro", labels=range(6))

# ------------------------------------------------------------------ data and features (as in exp022)
tr = load("train")
X, m = make_train_windows(tr, stride=0.1)
ok = m.n.values >= 200
X = [X[i] for i in np.flatnonzero(ok)]
m = m[ok].reset_index(drop=True)
y, s = m.y.values, m.file_id.values
ref = np.zeros(len(m), bool)
ref[m.assign(d=(m.rel_pos - 0.6).abs()).sort_values("d").groupby("seg_id").head(1).index] = True
Xm = notch_mains_all(X)
F, C = cached_extract(Xm, "train_ok_s01_mains"), cached_covariances(Xm, "train_ok_s01_mains")
Fn = session_normalize_ref(F, s, ref).to_numpy()
TG, TS = tangent_at(C, reference(C)), tangent_features(C, s, ref)
T = frames.to_mat(TS)                                    # (N, 4 bands, 8, 8) re-centred tangent matrices
RAW = np.concatenate([TG, TS], 1).astype(np.float32)     # the frame-agnostic covariance view (ET covariance member)
V = [v[ref] for v in (TS, np.concatenate([Fn, TS], 1), np.concatenate([Fn, TG, TS], 1))]     # self-training views
E = np.load(OOF / "ensemble_exp024.npz", allow_pickle=True)
names, chosen = [str(n) for n in E["names"]], [str(n) for n in E["chosen"]]
PC = {sch: np.mean([E[f"oof_{sch}_{names.index(n)}"] for n in chosen], 0) for sch in ("session", "person")}   # ensemble C
yr, sr = y[ref], s[ref]
ref_pos = np.cumsum(ref) - 1                             # window index -> row among the reference windows
sess = np.unique(s)
DIH = frames.dihedral()
log(f"{len(y)} windows, {ref.sum()} reference windows, {len(sess)} recordings; ensemble C = {len(chosen)} members")

# ------------------------------------------------------------------ 1. evidence
ax = tr.groupby("file_id").ax.median()
print("\n=== 1a. gravity along the accelerometer x axis (median, in g): the band is worn both ways round ===")
print("  x < 0: " + " ".join(str(g) for g in sess if ax[g] < -0.3))
print("  x > 0: " + " ".join(str(g) for g in sess if ax[g] > 0.3) + "   near 0: " + " ".join(str(g) for g in sess if abs(ax[g]) <= 0.3))
L = {g: frames.class_means(T[(s == g) & ref], y[(s == g) & ref]) for g in sess}
corr = lambda a, b: float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12))
same = [corr(L[a], L[b]) for a in sess for b in sess if a < b and person_of(a) == person_of(b)]
diff = [corr(L[a], L[b]) for a in sess for b in sess if a < b and person_of(a) != person_of(b)]
Q_all, templates_all, score_all = frames.fit_frames(T[ref], y[ref], s[ref])
grp_all = frames.frame_groups(L)
print("\n=== 1c. recordings that already share a frame (pattern agreement >= 0.6 in the raw channel frame; no participant info used) ===")
print("  " + " | ".join(" ".join(str(g) for g in sess if grp_all[g] == G) for G in sorted(set(grp_all.values()))))
Lq = {g: frames.rotate(L[g], Q_all[g]) for g in sess}
diff_q = [corr(Lq[a], Lq[b]) for a in sess for b in sess if a < b and person_of(a) != person_of(b)]
same_q = [corr(Lq[a], Lq[b]) for a in sess for b in sess if a < b and person_of(a) == person_of(b)]
print("\n=== 1b. agreement of class-mean patterns between two recordings (correlation of tangent matrices) ===")
print(pd.DataFrame({"raw channel frame": [np.mean(same), np.mean(diff)], "after label-based alignment": [np.mean(same_q), np.mean(diff_q)]},
                   index=[f"same person ({len(same)} pairs)", f"different people ({len(diff)} pairs)"]).round(3).to_string())
log("label-based frames for all recordings fitted (used for the evidence table and for the test set)")


# ------------------------------------------------------------------ 2. nested CV
MEMBERS = {   # name: (uses raw view too?, factory)
    "ET canonical": (False, lambda: ExtraTreesClassifier(1000, max_features=0.1, min_samples_leaf=3, class_weight="balanced", n_jobs=1, random_state=5)),
    "ET canonical + raw": (True, lambda: ExtraTreesClassifier(1000, max_features=0.1, min_samples_leaf=3, class_weight="balanced", n_jobs=1, random_state=6)),
    "SVM canonical": (False, lambda: make_pipeline(StandardScaler(), PCA(32, whiten=True, random_state=0),
                                                   SVC(C=1.0, gamma="scale", probability=True, class_weight="balanced", random_state=0))),
    "MLP canonical": (False, lambda: make_pipeline(StandardScaler(), MLPClassifier((512, 128), alpha=1e-1, max_iter=200, early_stopping=True, random_state=4))),
}


def fit_fold(trn):
    """Common frame + canonical classifiers from the training recordings only."""
    tr_ref = trn[ref[trn]]
    Q, templates, _ = frames.fit_frames(T[tr_ref], y[tr_ref], s[tr_ref])
    Xc = frames.to_vec(frames.apply_frames(T[trn], s[trn], Q)).astype(np.float32)
    models = {n: f().fit(np.concatenate([RAW[trn], Xc], 1) if raw else Xc, y[trn]) for n, (raw, f) in MEMBERS.items()}
    uniq = []                                                # one start per distinct training frame
    for q in Q.values():
        if not any(np.abs(q - u).max() < 1e-6 for u in uniq):
            uniq.append(q)
    return Q, np.concatenate([DIH, np.stack(uniq)]), templates, models


def member_probs(models, raw_f, feats, p_et, order):
    """Probabilities of every canonical member, averaged over the TOP best candidate frames."""
    return {n: np.mean([p_et[k] if n == "ET canonical" else models[n].predict_proba(np.concatenate([raw_f, feats[k]], 1) if raw else feats[k])
                        for k in order[:TOP]], 0) for n, (raw, _) in MEMBERS.items()}


def predict_file(Tf, raw_f, base_probs, z_pseudo, starts, templates, models, ablation=False):
    """Align one file without labels and return canonical-member probabilities (soft over the best frames).

    Candidate frames: (a) the rotation fitted to the pipeline's own decoded labels for this file (anchor);
    (b) the same, refined by protocol-constrained Procrustes; (c) blind protocol-constrained Procrustes from
    every start. Chosen softly by agreement of the canonical ExtraTrees with the frame-agnostic ensemble.
    ablation=True also returns the member probabilities when only the blind candidates (c) are allowed."""
    as_feats = lambda qs: [frames.to_vec(frames.rotate(Tf, q)).astype(np.float32) for q in qs]
    q_pl = frames.frame_from_labels(Tf, z_pseudo, templates, starts)[0]
    cands = [q_pl] + [q for q, _ in frames.align_candidates(Tf, templates, np.concatenate([q_pl[None], starts]))]
    feats = as_feats(cands)
    p_et = [models["ET canonical"].predict_proba(f) for f in feats]
    order = frames.soft_pick(p_et, base_probs, BETA, TOP)[1]
    blind = None
    if ablation:
        fb = as_feats([q for q, _ in frames.align_candidates(Tf, templates, starts)])
        pb = [models["ET canonical"].predict_proba(f) for f in fb]
        blind = member_probs(models, raw_f, fb, pb, frames.soft_pick(pb, base_probs, BETA, TOP)[1])
    return member_probs(models, raw_f, feats, p_et, order), np.stack([cands[k] for k in order[:TOP]]), int(order[0] == 0), blind


def run_fold(sch, k, trn, va):
    t0 = time.time()
    Q, starts, templates, models = fit_fold(trn)
    res = []
    for g in np.unique(s[va]):
        i = va[(s[va] == g) & ref[va]]
        rows = ref_pos[i]
        z0 = adapt.self_train(PC[sch][rows], [v[rows] for v in V], **ST)          # the pipeline's own labels for this file
        P, q_top, anchored, Pb = predict_file(T[i], RAW[i], PC[sch][rows], z0, starts, templates, models, ablation=True)
        true_align = corr(frames.rotate(frames.class_means(T[i], y[i]), q_top[0]), templates)      # diagnostic only (uses labels)
        res.append((g, rows, P, true_align, anchored, q_top, Pb))
    return sch, k, res, Q, time.time() - t0


tasks = [(sch, k, trn, va) for sch in ("session", "person") for k, (trn, va) in enumerate(make_folds(s, sch))]
log(f"nested CV: {len(tasks)} folds in parallel (frames, templates and canonical models from the training recordings only)")
PM = {sch: {n: np.zeros((ref.sum(), 6)) for n in MEMBERS} for sch in ("session", "person")}
PMb = {sch: {n: np.zeros((ref.sum(), 6)) for n in MEMBERS} for sch in ("session", "person")}     # ablation: blind candidates only
diag, FR = [], {"session": {}, "person": {}}                 # FR: frames per fold, reused by exp028 (aligned CNNs)
for sch, k, res, Q, sec in Parallel(n_jobs=14)(delayed(run_fold)(*t) for t in tasks):
    FR[sch][k] = {"train": Q, "val": {}}
    for g, rows, P, ta, anchored, q_top, Pb in res:
        for n in MEMBERS:
            PM[sch][n][rows], PMb[sch][n][rows] = P[n], Pb[n]
        FR[sch][k]["val"][int(g)] = q_top
        diag.append(dict(scheme=sch, session=g, true_align=ta, anchored=anchored))
    log(f"  {sch} fold {k}: {sec:.0f} s")
diag = pd.DataFrame(diag)

# ------------------------------------------------------------------ 3. members alone, ensemble D, self-training
hung = lambda P: adapt.decode_files(P, sr)
both = lambda P: (("argmax", mf1(yr, P.argmax(1))), ("Hung", mf1(yr, hung(P))))
rows = {}
for n in MEMBERS:
    rows[f"alone: {n}"] = {f"{sch[:4]} {k}": v for sch in PM for k, v in both(PM[sch][n])}
rows["alone: ET covariance (raw frame, exp018)"] = {f"{sch[:4]} {k}": v for sch in PM for k, v in both(E[f"oof_{sch}_{names.index('ET covariance')}"])}
ens = lambda sch, members: (PC[sch] * len(chosen) + sum(PM[sch][n] for n in members)) / (len(chosen) + len(members))
CAND = {"C (12 members, exp024)": [], "C + ET canonical": ["ET canonical"], "C + ET canonical + ET canonical+raw": ["ET canonical", "ET canonical + raw"],
        "D = C + all 4 canonical members": list(MEMBERS)}
for n, mem in CAND.items():
    rows[n] = {f"{sch[:4]} {k}": v for sch in PM for k, v in both(ens(sch, mem))}
R = pd.DataFrame(rows).T[["sess argmax", "sess Hung", "pers argmax", "pers Hung"]]
R["mean"] = R.mean(axis=1)
print("\n=== 2. nested CV, macro F1 (held-out recordings aligned WITHOUT labels) ===")
print(R.round(3).to_string())


def self_trained(P):
    z = np.empty(len(yr), int)
    for zz, idx in Parallel(n_jobs=14)(delayed(lambda g: (adapt.self_train(P[sr == g], [v[sr == g] for v in V], **ST), np.flatnonzero(sr == g)))(g) for g in sess):
        z[idx] = zz
    return z


# site-aware pipeline E: decided per file from the mains line (label-free)
#   50 Hz hardware -> D (12 members + 4 canonical members)
#   60 Hz hardware -> the 7 feature models only: no alignment (templates do not fit there, 4a) and no CNN members
#                     (every CNN member is clearly below every feature model on these recordings, 4d)
FEATURE_MODELS = [n for n in chosen if "CNN" not in n]
mains = {g: mains_hz([X[i] for i in np.flatnonzero((s == g) & ref)]) for g in sess}
assert sorted(g for g in sess if mains[g] == 60) == SIXTY_HZ, "mains detector disagrees with exp008"
is60 = np.isin(sr, SIXTY_HZ)
PD = {sch: ens(sch, list(MEMBERS)) for sch in PM}
PF = {sch: np.mean([E[f"oof_{sch}_{names.index(n)}"] for n in FEATURE_MODELS], 0) for sch in PM}
PE = {sch: np.where(is60[:, None], PF[sch], PD[sch]) for sch in PM}
PDb = {sch: (PC[sch] * len(chosen) + sum(PMb[sch][n] for n in MEMBERS)) / (len(chosen) + len(MEMBERS)) for sch in PM}
Z = {(tag, sch): self_trained(P[sch]) for tag, P in (("C", PC), ("Db", PDb), ("D", PD), ("F", PF), ("E", PE)) for sch in PM}
LABEL = {"C": "C + self-training (LB 0.902)", "Db": "ablation: D with blind candidate frames only (no anchor)",
         "D": "D = C + 4 canonical members, everywhere", "E": "E = site-aware: D on 50 Hz, feature models on 60 Hz"}
fin = pd.DataFrame({f"{sch} CV": {LABEL[t]: mf1(yr, Z[(t, sch)]) for t in LABEL} for sch in PM})
fin["mean"] = fin.mean(axis=1)
print("\n=== 3. with self-training on top (the submitted pipeline) ===")
print(fin.round(3).to_string())

# ------------------------------------------------------------------ 4. by hardware site, per recording, alignment quality
site = pd.DataFrame({(sch, tag): {"50 Hz recordings": mf1(yr[~is60], Z[(tag, sch)][~is60]), "60 Hz recordings": mf1(yr[is60], Z[(tag, sch)][is60])}
                     for sch in PM for tag in ("C", "D", "F", "E")})
print("\n=== 4a. by mains site, with self-training (C: 12 members; D: + canonical; F: 7 feature models; E: site-aware) ===")
print(site.round(3).to_string())
per = pd.DataFrame({(sch, tag): pd.Series({g: mf1(yr[sr == g], Z[(tag, sch)][sr == g]) for g in sess}) for sch in PM for tag in ("C", "E")})
per[("person", "gain")] = per[("person", "E")] - per[("person", "C")]
for sch in PM:
    d = diag[diag.scheme == sch].set_index("session")
    per[(sch, "true align")], per[(sch, "anchored")] = d.true_align, d.anchored
per[("", "mains")] = pd.Series(mains)
print("\n=== 4b. per recording (macro F1 with self-training; 'true align' = pattern agreement of the label-free frame, from labels, diagnostic) ===")
print(per.round(2).to_string())
pc = pd.DataFrame({(sch, tag): f1_score(yr, Z[(tag, sch)], average=None, labels=range(6)) for sch in PM for tag in ("C", "E")}, index=CLASSES)
print("\n=== 4c. per-class F1 (with self-training) ===")
print(pc.round(3).T.to_string())
mem60 = pd.DataFrame({n: {f"{sch} CV, {lab}": mf1(yr[k], hung(E[f"oof_{sch}_{names.index(n)}"])[k]) for sch in PM for lab, k in (("50 Hz", ~is60), ("60 Hz", is60))}
                      for n in chosen}).T
print("\n=== 4d. every member of C alone, by site (protocol decoding) ===")
print(mem60.round(3).to_string())

# ------------------------------------------------------------------ 5. test set
te = load("test")
Xte, mte = make_test_windows(te)
fte = mte.file_id.values
Xtem = notch_mains_all(Xte)
Fte, Cte = cached_extract(Xtem, "test_mains"), cached_covariances(Xtem, "test_mains")
Fn_te = session_normalize_ref(Fte, fte + 100).to_numpy()
TG_te, TS_te = tangent_at(Cte, reference(C)), tangent_features(Cte, fte)
T_te, RAW_te = frames.to_mat(TS_te), np.concatenate([TG_te, TS_te], 1).astype(np.float32)
V_te = [TS_te, np.concatenate([Fn_te, TS_te], 1), np.concatenate([Fn_te, TG_te, TS_te], 1)]
PC_te = np.mean([E[f"test_{names.index(n)}"] for n in chosen], 0)
PF_te = np.mean([E[f"test_{names.index(n)}"] for n in FEATURE_MODELS], 0)
Q_tr, starts, templates, models = fit_fold(np.arange(len(y)))            # final models: every training recording
log("final common frame and canonical models fitted on all training recordings")
PE_te, z_te, FR["test"] = PC_te.copy(), np.empty(len(Xte), int), {"train": Q_tr, "val": {}}
PM_te = {n: PC_te.copy() for n in MEMBERS}                               # files without alignment keep C's probabilities
info = []
for f in np.unique(fte):
    i = np.flatnonzero(fte == f)
    hz, one = mains_hz([Xte[j] for j in i]), len(i) <= 60                # one recording: at most one protocol run
    if hz == 60:
        PE_te[i], how = PF_te[i], "7 feature models"
    elif one:
        z0 = adapt.self_train(PC_te[i], [v[i] for v in V_te], **ST)
        P, q_top, anchored, _ = predict_file(T_te[i], RAW_te[i], PC_te[i], z0, starts, templates, models)
        for n in MEMBERS:
            PM_te[n][i] = P[n]
        PE_te[i] = (PC_te[i] * len(chosen) + sum(P[n] for n in MEMBERS)) / (len(chosen) + len(MEMBERS))
        FR["test"]["val"][int(f)] = q_top
        how = f"12 + 4 canonical members ({'anchored' if anchored else 'blind'} frame)"
    else:
        how = "12 members (file holds more than one recording)"
    z_te[i] = adapt.self_train(PE_te[i], [v[i] for v in V_te], **ST) if one else adapt.assign(np.log(np.clip(PE_te[i], 1e-9, None)))
    info.append(dict(file=f, actions=len(i), mains=hz, ensemble=how, decoding="self-training" if one else "protocol counts only"))
info = pd.DataFrame(info).set_index("file")
prev = pd.read_csv(ROOT / "submissions/exp022_C_selftrain.csv")
assert (prev.action_id.values == mte.action_id.values).all()
sub = pd.DataFrame({"action_id": mte.action_id, "gesture": np.array(CLASSES)[z_te]})
info["changed vs LB 0.902"] = pd.Series(sub.gesture.values != prev.gesture.values).groupby(fte).sum()
print("\n=== 5. test set: what each file gets (decided without labels) ===")
print(info.to_string())
print(pd.crosstab(fte, sub.gesture).reindex(columns=CLASSES, fill_value=0).to_string())
out = ROOT / "submissions/exp027_E_frames.csv"
sub.to_csv(out, index=False)
log(f"saved {out.name}: {(sub.gesture.values != prev.gesture.values).sum()} of {len(sub)} actions differ from exp022_C_selftrain.csv (LB 0.902)")

np.savez_compressed(OOF / "canonical_exp027.npz", names=np.array(list(MEMBERS)),
                    **{f"oof_{sch}_{j}": PM[sch][n] for sch in PM for j, n in enumerate(MEMBERS)},
                    **{f"test_{j}": PM_te[n] for j, n in enumerate(MEMBERS)})
joblib.dump(FR, OOF / "frames_exp027.joblib")
R.to_csv(ROOT / "experiments/exp027_frame_alignment.csv")
fin.to_csv(ROOT / "experiments/exp027_final.csv")
per.to_csv(ROOT / "experiments/exp027_per_recording.csv")
site.to_csv(ROOT / "experiments/exp027_by_site.csv")
mem60.to_csv(ROOT / "experiments/exp027_members_by_site.csv")
info.to_csv(ROOT / "experiments/exp027_test_files.csv")
log("done")
