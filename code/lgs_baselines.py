"""Baselines B0-B3, B6, B7 and the shared, fold-safe image preprocessing.

Every function has the signature
    f(w, tr, te, origin, img, rng) -> (w_samples[n_te, S], bcs_samples[n_te, S])
and fits *only* on the training rows `tr`. Nothing from the target visit of the
test animals is read, and nothing from visit 3 is ever used as an input.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from lgs_data import Origin
from lgs_metrics import gaussian_samples

S = 2000
warnings.filterwarnings("ignore", category=UserWarning)


# ----------------------------------------------------------------------------------------
# Feature sets
# ----------------------------------------------------------------------------------------
def tab_features(w: pd.DataFrame, o: Origin) -> pd.DataFrame:
    base = ["birth_weight", "age_days_m1", "male", "frac_friesian", "frac_sahiwal", "frac_brahman",
            "weight_m1", "body_length_m1", "leg_length_m1", "bcs_m1", "adg_b1"]
    if o.last == 2:
        base += ["weight_m2", "body_length_m2", "leg_length_m2", "bcs_m2", "adg12"]
    cols = [c for c in base]
    # leakage guard: nothing measured after the forecast origin
    for t in range(o.last + 1, 4):
        assert not any(c.endswith(f"_m{t}") for c in cols), "leakage"
    assert not any(c in ("adg23", "adg13") for c in cols) and (o.last == 2 or "adg12" not in cols), "leakage"
    return w[cols].astype(float)


def targets(w: pd.DataFrame, o: Origin):
    adg = w[o.adg_col].values
    dbcs = (w[f"bcs_m{o.target}"] - w[f"bcs_m{o.last}"]).values
    return adg, dbcs


def _to_samples(w, te, o, adg_hat, dbcs_hat, sd_adg, sd_bcs, rng):
    days = w[o.days_col].values[te]
    w_last = w[f"weight_m{o.last}"].values[te]
    adg_s = gaussian_samples(adg_hat, sd_adg, S, rng)
    w_s = w_last[:, None] + days[:, None] * adg_s
    b_s = gaussian_samples(w[f"bcs_m{o.last}"].values[te] + dbcs_hat, sd_bcs, S, rng)
    return w_s, b_s


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


# ----------------------------------------------------------------------------------------
# Simple baselines
# ----------------------------------------------------------------------------------------
def b0_carry_forward(w, tr, te, o, img, rng):
    adg, db = targets(w, o)
    return _to_samples(w, te, o, np.zeros(len(te)), np.zeros(len(te)), _rms(adg[tr]), _rms(db[tr]), rng)


def b1_mean_gain(w, tr, te, o, img, rng):
    adg, db = targets(w, o)
    return _to_samples(w, te, o, np.full(len(te), adg[tr].mean()), np.full(len(te), db[tr].mean()),
                       adg[tr].std(ddof=1), db[tr].std(ddof=1), rng)


def _past_trend(w, o):
    """Most recent observed ADG and BCS slope (per day) before the forecast origin."""
    if o.last == 2:
        return w["adg12"].values, ((w.bcs_m2 - w.bcs_m1) / w.days12).values
    return w["adg_b1"].values, np.zeros(len(w))


def b2_linear_trend(w, tr, te, o, img, rng):
    adg, db = targets(w, o)
    trend, bslope = _past_trend(w, o)
    days = w[o.days_col].values
    pred_db = bslope * days
    return _to_samples(w, te, o, trend[te], pred_db[te], _rms(adg[tr] - trend[tr]), _rms(db[tr] - pred_db[tr]), rng)


def b2s_shrunk_trend(w, tr, te, o, img, rng):
    """Reliability-shrunk trend: mean + rho_hat * (trend - mean), rho_hat = OLS slope on
    training animals. The nested family between B1 (rho = 0) and B2 (rho = 1)."""
    adg, db = targets(w, o)
    trend, _ = _past_trend(w, o)
    x, y = trend[tr], adg[tr]
    rho = np.cov(x, y)[0, 1] / np.var(x, ddof=1)
    pred = y.mean() + rho * (trend - x.mean())
    sd = _rms(y - pred[tr])
    return _to_samples(w, te, o, pred[te], np.full(len(te), db[tr].mean()), sd, db[tr].std(ddof=1), rng)


# ----------------------------------------------------------------------------------------
# B3: machine-learning regressors on tabular features
# ----------------------------------------------------------------------------------------
def _ml(model_factory, sd_folds=5):
    def f(w, tr, te, o, img, rng):
        x = tab_features(w, o).values
        adg, db = targets(w, o)
        preds, sds = [], []
        for y in (adg, db):
            inner = KFold(sd_folds, shuffle=True, random_state=0)
            m = model_factory()
            oof = cross_val_predict(m, x[tr], y[tr], cv=inner)
            m = model_factory().fit(x[tr], y[tr])
            preds.append(m.predict(x[te]))
            sds.append(_rms(y[tr] - oof))
        return _to_samples(w, te, o, preds[0], preds[1], sds[0], sds[1], rng)
    return f


def _ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))


def _rf():
    return RandomForestRegressor(n_estimators=500, min_samples_leaf=5, max_features=0.5, random_state=0, n_jobs=-1)


def _gbm():
    return GradientBoostingRegressor(n_estimators=300, learning_rate=0.03, max_depth=2, subsample=0.8, random_state=0)


def _svr():
    return GridSearchCV(make_pipeline(StandardScaler(), SVR(kernel="rbf")),
                        {"svr__C": [0.03, 0.1, 0.3, 1, 3], "svr__epsilon": [0.01, 0.05]},
                        cv=KFold(5, shuffle=True, random_state=1), scoring="neg_mean_squared_error")


# --- extended, nested-CV-tuned learners (hyper-parameters chosen inside each training fold only) ---
_INNER = KFold(5, shuffle=True, random_state=2)


def _enet():
    from sklearn.linear_model import ElasticNetCV
    return make_pipeline(StandardScaler(), ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9, 1.0], n_alphas=40, cv=_INNER,
                                                        max_iter=20000))


def _huber():
    from sklearn.linear_model import HuberRegressor
    return GridSearchCV(make_pipeline(StandardScaler(), HuberRegressor(max_iter=2000)),
                        {"huberregressor__epsilon": [1.35, 1.75, 2.5], "huberregressor__alpha": [1e-3, 1e-1, 1, 10]},
                        cv=_INNER, scoring="neg_mean_absolute_error")


def _gp():
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    k = ConstantKernel(1.0) * RBF(length_scale=np.full(16, 3.0), length_scale_bounds=(1e-1, 1e3)) + WhiteKernel(1.0)
    class GP(GaussianProcessRegressor):   # ARD kernel sized to the feature count at fit time
        def fit(self, X, y):
            self.kernel = ConstantKernel(1.0) * RBF(np.full(X.shape[1], 3.0), (1e-1, 1e3)) + WhiteKernel(1.0)
            return super().fit(X, y)
    return make_pipeline(StandardScaler(), GP(kernel=k, normalize_y=True, n_restarts_optimizer=2, random_state=0))


def _rf_tuned():
    return GridSearchCV(RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=4),
                        {"min_samples_leaf": [5, 15], "max_features": [0.3, 1.0]},
                        cv=_INNER, scoring="neg_mean_squared_error")


def _gbm_tuned():
    return GridSearchCV(GradientBoostingRegressor(random_state=0, subsample=0.8),
                        {"n_estimators": [50, 150, 300], "learning_rate": [0.01, 0.05], "max_depth": [1, 2]},
                        cv=_INNER, scoring="neg_mean_squared_error")


def _stack():
    from sklearn.ensemble import StackingRegressor
    from sklearn.linear_model import LinearRegression
    return StackingRegressor([("ridge", _ridge()), ("svr", _svr()), ("enet", _enet())],
                             final_estimator=make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))),
                             cv=_INNER)


b3_ridge = _ml(_ridge)
b3_rf = _ml(_rf)
b3_gbm = _ml(_gbm)
b3_svr = _ml(_svr)


# ----------------------------------------------------------------------------------------
# Fold-safe image preprocessing (shared with LGS-MV)
# ----------------------------------------------------------------------------------------
def prep_images(img: dict, tr: np.ndarray, n_visits: int, k: int = 4, views=None, use_emb=True, use_sil=True,
                sil_keep: dict | None = None):
    """Per view: PCA (k comps) of DINOv2 masked embeddings and standardised silhouette traits,
    with PCA and scaling fitted on the TRAINING animals' photos only (visits 1..n_visits).
    Returns dict view -> array [n_animals, n_visits, q]."""
    views = views or list(img.keys())
    out = {}
    for v in views:
        emb, sil, names = img[v]
        emb, sil = emb[:, :n_visits], sil[:, :n_visits]
        if sil_keep is not None:
            sil = sil[..., [names.index(s) for s in sil_keep[v]]]
        parts = []
        if use_emb:
            n, t, d = emb.shape
            flat_tr = emb[tr].reshape(-1, d)
            sc = StandardScaler().fit(flat_tr)
            pca = PCA(n_components=k, random_state=0).fit(sc.transform(flat_tr))
            z = pca.transform(sc.transform(emb.reshape(-1, d))).reshape(n, t, k)
            z = z / z[tr].reshape(-1, k).std(0)
            parts.append(z)
        if use_sil:
            s = sil.copy()
            mu = np.nanmean(s[tr].reshape(-1, s.shape[-1]), 0)
            sd = np.nanstd(s[tr].reshape(-1, s.shape[-1]), 0) + 1e-9
            s = (s - mu) / sd
            s = np.where(np.isfinite(s), s, 0.0)
            parts.append(s)
        out[v] = np.concatenate(parts, axis=-1)
    return out


def _flat_img(feats: dict, visits: list[int]) -> np.ndarray:
    """Concatenate all views for the given 0-based visit indices -> [n, sum q]."""
    return np.concatenate([feats[v][:, t] for t in visits for v in sorted(feats)], axis=1)


def b6_fusion(w, tr, te, o, img, rng):
    """Change-aware fusion: tabular + per-view image PCA at each visit + visit-to-visit change."""
    feats = prep_images(img, tr, o.last, k=4)
    blocks = [tab_features(w, o).values, _flat_img(feats, list(range(o.last)))]
    if o.last == 2:
        blocks.append(_flat_img(feats, [1]) - _flat_img(feats, [0]))
    x = np.concatenate(blocks, axis=1)
    adg, db = targets(w, o)
    preds, sds = [], []
    for y in (adg, db):
        oof = cross_val_predict(_ridge(), x[tr], y[tr], cv=KFold(5, shuffle=True, random_state=0))
        preds.append(_ridge().fit(x[tr], y[tr]).predict(x[te]))
        sds.append(_rms(y[tr] - oof))
    return _to_samples(w, te, o, preds[0], preds[1], sds[0], sds[1], rng)


def b7_image_weight_trend(w, tr, te, o, img, rng):
    """Two-step, photo-only pipeline: (1) regress scale weight and BCS on photo features
    (training animals, visits <= origin), (2) extrapolate the image-estimated weights.
    Training residual SDs come from out-of-fold image estimates."""
    feats = prep_images(img, tr, o.last, k=8)
    n = len(w)
    w_hat = np.zeros((n, o.last))
    b_hat = np.zeros((n, o.last))
    for t in range(o.last):
        x = _flat_img(feats, [t])
        for target, store in ((w[f"weight_m{t + 1}"].values, w_hat), (w[f"bcs_m{t + 1}"].values, b_hat)):
            store[tr, t] = cross_val_predict(_ridge(), x[tr], target[tr], cv=KFold(5, shuffle=True, random_state=0))
            store[te, t] = _ridge().fit(x[tr], target[tr]).predict(x[te])
    days = w[o.days_col].values
    if o.last == 2:
        adg_hat = (w_hat[:, 1] - w_hat[:, 0]) / w.days12.values
    else:
        adg_hat = (w_hat[:, 0] - w.birth_weight.values) / w.age_days_m1.values
    w_target = w_hat[:, -1] + days * adg_hat
    yw = w[f"weight_m{o.target}"].values
    yb = w[f"bcs_m{o.target}"].values
    sd_w = _rms(yw[tr] - w_target[tr])
    sd_b = _rms(yb[tr] - b_hat[tr, -1])
    w_s = gaussian_samples(w_target[te], sd_w, S, rng)
    b_s = gaussian_samples(b_hat[te, -1], sd_b, S, rng)
    return w_s, b_s


BASELINES = {
    "B0 Carry-forward": b0_carry_forward,
    "B1 Mean gain": b1_mean_gain,
    "B2 Linear trend": b2_linear_trend,
    "B2s Shrunk trend": b2s_shrunk_trend,
    "B3 Ridge": b3_ridge,
    "B3 RF": b3_rf,
    "B3 GBM": b3_gbm,
    "B3 SVR": b3_svr,
}
EXTENDED = {
    "E1 Elastic net (nested CV)": _ml(_enet),
    "E2 Huber robust (nested CV)": _ml(_huber),
    "E3 Gaussian process (ARD)": _ml(_gp),
    "E4 Random forest (nested CV)": _ml(_rf_tuned, sd_folds=3),
    "E5 Gradient boosting (nested CV)": _ml(_gbm_tuned, sd_folds=3),
    "E6 Stacked ensemble (nested CV)": _ml(_stack, sd_folds=3),
}
IMAGE_BASELINES = {
    "B6 CNN fusion": b6_fusion,
    "B7 Image-weight trend": b7_image_weight_trend,
}
