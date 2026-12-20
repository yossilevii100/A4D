"""A4D: Attack- and Architecture-Agnostic Adversarial Detector (zero-shot, via CLIP).

Reference implementation of

    H. Krakover, M. Y. Levi, E. Gofer, G. Gilboa,
    "A Classifier-Agnostic Zero-Shot Adversarial Attack Detection via CLIP",
    arXiv:2606.30342.

Method (Sec. 3.3 - 3.4 of the paper)
------------------------------------
1. A fixed dictionary of N = 10 text prompts ("An image with noise", ...,
   Table 2, see ``prompts.py``) is embedded with CLIP.
2. A small *clean* representative set of M = 200 images is embedded with CLIP
   and the matrix P (M x N), P_ij = cos(z_I^(i), z_T^(j)), is computed.
3. P is standardised column-wise (mean 0, std 1) -> P~, and PCA is applied to
   P~. v1 is the first principal direction.
4. A new image X' gives u'_j = cos(z_I', z_T^(j)); u' is standardised with the
   statistics of step 3 -> u~', and the detection score is

        s' = u~'^T v1                                        (Eq. 1)

   Higher s' = more likely to be adversarial. (The sign of a principal
   direction is arbitrary; we orient v1 so that it points towards *higher*
   similarity to the corruption prompts, i.e. sum(v1) > 0. This needs no
   adversarial data, so the detector stays zero-shot.)

No classifier, no attack and no adversarial examples are used to build the
detector. A classifier + attack are only needed to *evaluate* it (AUROC of clean
vs. attacked images).

Quick start
-----------
Python::

    from A4D import A4D
    det = A4D().fit(clean_images)      # ~200 clean PIL images or file paths
    det.score(image)                   # s' (Eq. 1), higher = more suspicious
    det.predict(image)                 # True if s' > threshold (5% FPR on clean)

    # The full evaluation protocol of the paper in one call (no checkpoint needed
    # with the default ImageNet DeiT-Small classifier):
    from A4D import run
    run("data/imagenette2-320/val", attack="pgd")

Command line::

    python A4D.py --img_dir data/imagenette2-320/val --attack pgd

    # with one of the paper's classifiers / checkpoints
    python A4D.py --model_type deit --model_path checkpoints/deit_small_tinyimagenet.pth \\
        --img_dir data/tiny-imagenet-200/val --attack fgsm

Outputs (all inside ``out_dir``, default ``results/``)
------------------------------------------------------
* ``saved_embeddings/<run>_<attack>_eps<eps>_<clip>.pt``   CLIP embedding cache
* ``detector_<run>_<clip>.pt``                             fitted A4D detector
* ``results_<run>_<clip>.xlsx``                            per-prompt AUROCs
* ``results_pca_<run>_<clip>.xlsx``                        A4D (PCA) AUROC per run
* ``histograms/hist_*.png``                                score histogram
"""

import argparse
import glob
import importlib
import os
import random
import sys

import clip
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torchattacks  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from torchvision import transforms  # noqa: E402

from prompts import DEFAULT_PROMPTS  # noqa: E402

# -----------------------------------------------------------------------------
# Constants (paper values)
# -----------------------------------------------------------------------------
N_FIT = 200            # clean representative set used to fit scaler + PCA (Sec. 3.4)
N_TEST = 200           # images that are attacked and evaluated (Sec. 4.3, 5.3)
EPSILON = 8 / 255      # L_inf budget for FGSM / PGD / BIM / AutoAttack / Square (Sec. 4.2)
DEFAULT_CLIP = "ViT-L/14"
THRESHOLD_PERCENTILE = 95  # decision threshold for predict(): 5% FPR on clean images

ATTACKS = ["fgsm", "pgd", "autoattack", "bim", "cw", "deepfool", "square", "jsma"]
PAPER_ATTACKS = ["fgsm", "pgd", "autoattack", "bim", "cw", "deepfool", "square"]
# "imagenet": ImageNet-1k pretrained DeiT-Small from timm; needs no checkpoint.
MODEL_TYPES = ["imagenet", "deit", "street", "wrn28", "resnet", "efficientnetv2"]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Classifier input transforms (images in [0, 1]; attacks operate in this space)
RESNET_TRANSFORM = transforms.Compose([
    transforms.Resize(32),
    transforms.ToTensor(),
])
TINY_IMAGENET_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])
IMAGENET_TRANSFORM = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])


# -----------------------------------------------------------------------------
# Small utilities
# -----------------------------------------------------------------------------
def load_image(path_or_img):
    if isinstance(path_or_img, Image.Image):
        return path_or_img.convert("RGB")
    return Image.open(path_or_img).convert("RGB")


def tensor_to_pil(x):
    """(1|C, H, W) float tensor in [0, 1] -> uint8 PIL image (rounded, not truncated)."""
    x = x.detach().squeeze(0).clamp(0, 1).mul(255).round().byte().cpu()
    return Image.fromarray(x.permute(1, 2, 0).numpy())


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _as_list(images):
    single = isinstance(images, (str, os.PathLike, Image.Image))
    return ([images] if single else list(images)), single


# -----------------------------------------------------------------------------
# CLIP helpers
# -----------------------------------------------------------------------------
@torch.no_grad()
def clip_encode_images(clip_model, clip_preprocess, images, device, batch_size=32):
    """List of PIL images / paths -> (n, d) float32 numpy array of CLIP embeddings."""
    out = []
    for i in range(0, len(images), batch_size):
        batch = torch.stack([clip_preprocess(load_image(im)) for im in images[i:i + batch_size]])
        out.append(clip_model.encode_image(batch.to(device)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, clip_model.visual.output_dim), np.float32)


@torch.no_grad()
def clip_encode_texts(clip_model, texts, device):
    return clip_model.encode_text(clip.tokenize(texts).to(device)).float().cpu().numpy()


def _unit_rows(a):
    a = np.asarray(a, dtype=np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def cosine_similarity_matrix(image_embs, text_embs):
    """(n_images, d) x (n_texts, d) -> (n_images, n_texts) cosine similarities."""
    return _unit_rows(image_embs) @ _unit_rows(text_embs).T


# -----------------------------------------------------------------------------
# The detector
# -----------------------------------------------------------------------------
class A4D:
    """Zero-shot adversarial-image detector of arXiv:2606.30342.

    >>> det = A4D().fit(clean_images)     # clean representative set (M ~ 200)
    >>> det.score(img)                    # s' = u~'^T v1 (Eq. 1)
    >>> det.predict(img)                  # s' > threshold
    """

    def __init__(self, clip_model=DEFAULT_CLIP, prompts=None, device=None, batch_size=32,
                 clip_bundle=None):
        self.device = device or default_device()
        self.clip_name = clip_model
        self.prompts = list(prompts) if prompts else list(DEFAULT_PROMPTS)
        self.batch_size = batch_size
        if clip_bundle is None:
            clip_bundle = clip.load(clip_model, device=self.device)
        self.clip_model, self.clip_preprocess = clip_bundle
        self.clip_model.eval()
        self.text_embs = clip_encode_texts(self.clip_model, self.prompts, self.device)  # Z_T
        self.scaler = None
        self.v1 = None
        self.threshold = None
        self.fit_scores = None

    # --- embeddings / similarities -------------------------------------------
    def embed(self, images):
        images, _ = _as_list(images)
        return clip_encode_images(self.clip_model, self.clip_preprocess, images,
                                  self.device, self.batch_size)

    def similarities(self, images=None, embeddings=None):
        """Prompt-similarity vectors u (one row per image, N columns)."""
        if embeddings is None:
            embeddings = self.embed(images)
        return cosine_similarity_matrix(embeddings, self.text_embs)

    # --- fitting (clean images only) -----------------------------------------
    def fit(self, clean_images=None, embeddings=None, threshold_percentile=THRESHOLD_PERCENTILE):
        """Fit the standardisation + first principal direction on clean images."""
        P = self.similarities(clean_images, embeddings)          # (M, N)
        if len(P) < 2:
            raise ValueError("Need at least 2 clean images to fit A4D (paper: 200).")
        self.scaler = StandardScaler().fit(P)                     # column mean 0 / std 1
        P_tilde = self.scaler.transform(P)
        v1 = PCA(n_components=1).fit(P_tilde).components_[0]
        if v1.sum() < 0:  # orient: higher score = more similar to the corruption prompts
            v1 = -v1
        self.v1 = v1.astype(np.float64)
        self.fit_scores = P_tilde @ self.v1
        self.threshold = float(np.percentile(self.fit_scores, threshold_percentile))
        return self

    # --- inference -----------------------------------------------------------
    def _check_fitted(self):
        if self.v1 is None:
            raise RuntimeError("A4D is not fitted yet: call .fit(clean_images) first.")

    def score_similarities(self, U):
        """Eq. (1): s' = standardise(u')^T v1 for every row u' of U."""
        self._check_fitted()
        return self.scaler.transform(np.atleast_2d(U)) @ self.v1

    def score(self, images=None, embeddings=None):
        """Detection score(s) s'. Higher = more likely adversarial."""
        single = False
        if embeddings is None:
            images, single = _as_list(images)
        s = self.score_similarities(self.similarities(images, embeddings))
        return float(s[0]) if single else s

    def predict(self, images=None, embeddings=None, threshold=None):
        thr = self.threshold if threshold is None else threshold
        s = self.score(images, embeddings)
        return (s > thr) if np.ndim(s) else bool(s > thr)

    # --- persistence ---------------------------------------------------------
    def state_dict(self):
        self._check_fitted()
        return {"clip_model": self.clip_name, "prompts": self.prompts, "scaler": self.scaler,
                "v1": self.v1, "threshold": self.threshold, "fit_scores": self.fit_scores}

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(self.state_dict(), path)

    def load_state_dict(self, state):
        if state["prompts"] != self.prompts or state["clip_model"] != self.clip_name:
            raise ValueError("Saved detector was fit with different prompts / CLIP model.")
        self.scaler, self.v1 = state["scaler"], state["v1"]
        self.threshold, self.fit_scores = state["threshold"], state["fit_scores"]
        return self

    @classmethod
    def load(cls, path, device=None, **kwargs):
        state = torch.load(path, map_location="cpu", weights_only=False)
        det = cls(clip_model=state["clip_model"], prompts=state["prompts"], device=device, **kwargs)
        return det.load_state_dict(state)


# -----------------------------------------------------------------------------
# Classifier loading (only needed to *evaluate* the detector with attacks)
# -----------------------------------------------------------------------------
def _from_local(module_name, attr):
    """Import ``attr`` from one of *your own* model files (not part of PyPI)."""
    try:
        return getattr(importlib.import_module(module_name), attr)
    except ImportError as err:
        raise ImportError(
            f"Could not import '{attr}' from '{module_name}'. This is the project's own "
            f"model code: put '{module_name.split('.')[0]}' in the repository root or pass "
            f"its folder with --extra_code_dir. ({err})"
        ) from err


def load_checkpoint(model, ckpt_path, device):
    """Load a checkpoint into ``model``.

    Handles a bare state_dict as well as dicts with 'model_state_dict',
    'state_dict' or 'net', and strips a leading 'module.' (DataParallel).
    Tries a strict load first and falls back to a partial load with a warning.
    """
    # weights_only=False because training checkpoints may hold more than tensors.
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    state = ckpt
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "state_dict", "net"):
            if key in ckpt:
                state = ckpt[key]
                break
    state = {k.removeprefix("module."): v for k, v in state.items()}

    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as err:
        print(f"WARNING: strict load failed ({err}); retrying with strict=False")
        model.load_state_dict(state, strict=False)
    return model


def load_classifier(family, model_path=None, device="cpu"):
    """Build the classifier of type ``family`` (inputs in [0, 1]) and load its weights."""
    if family != "imagenet" and not model_path:
        raise ValueError(f"model_type '{family}' needs --model_path (a checkpoint).")

    if family == "imagenet":
        import timm
        net = timm.create_model("deit_small_patch16_224", pretrained=True)
        model = nn.Sequential(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD), net)

    elif family == "deit":
        import timm
        model = timm.create_model("deit_small_patch16_224", pretrained=False)
        model.head = nn.Linear(model.head.in_features, 200)  # Tiny-ImageNet: 200 classes
        model = load_checkpoint(model, model_path, device)

    elif family == "street":
        import timm
        model = timm.create_model("convnext_tiny", pretrained=False, num_classes=5)
        model = load_checkpoint(model, model_path, device)

    elif family == "wrn28":
        load_wrn28_10_tiny = _from_local("models.wrn", "load_wrn28_10_tiny")
        model = load_wrn28_10_tiny(device=device)
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))

    elif family == "resnet":
        ResNet34 = _from_local("models", "ResNet34")
        model = ResNet34(num_c=200)
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))

    elif family == "efficientnetv2":
        import timm
        model = timm.create_model("tf_efficientnetv2_s", pretrained=False, num_classes=10)
        model = load_checkpoint(model, model_path, device)

    else:
        raise ValueError(f"Unknown model family: {family}")

    return model.to(device).eval()


def get_input_transform(family):
    if family == "resnet":
        return RESNET_TRANSFORM
    if family == "imagenet":
        return IMAGENET_TRANSFORM
    return TINY_IMAGENET_TRANSFORM


@torch.no_grad()
def num_classes_of(classifier, transform, device):
    probe = transform(Image.new("RGB", (64, 64))).unsqueeze(0).to(device)
    return classifier(probe).shape[1]


# -----------------------------------------------------------------------------
# Attacks (torchattacks, Sec. 4.2)
# -----------------------------------------------------------------------------
def build_attacker(name, model, eps=EPSILON, n_classes=None, seed=0):
    """Attack configurations of Sec. 4.2 (eps = 8/255; alpha_PGD = alpha_BIM = eps/4)."""
    factories = {
        # official implementation, default parameters except eps
        "autoattack": lambda: torchattacks.AutoAttack(model, norm="Linf", eps=eps, version="standard",
                                                      n_classes=n_classes or 10, seed=seed),
        # The paper does not give CW's parameters ("configured following the original
        # paper / official implementation"), so we use torchattacks' defaults.
        "cw": lambda: torchattacks.CW(model, c=1, kappa=0, steps=50, lr=0.01),
        "fgsm": lambda: torchattacks.FGSM(model, eps=eps),
        "pgd": lambda: torchattacks.PGD(model, eps=eps, alpha=eps / 4, steps=10, random_start=True),
        "deepfool": lambda: torchattacks.DeepFool(model),
        "bim": lambda: torchattacks.BIM(model, eps=eps, alpha=eps / 4, steps=10),
        # official implementation, default parameters except eps
        "square": lambda: torchattacks.Square(model, eps=eps, norm="Linf", n_queries=5000, seed=seed),
        "jsma": lambda: torchattacks.JSMA(model, theta=1.0, gamma=0.1),  # not used in the paper
    }
    if name not in factories:
        raise ValueError(f"Attack '{name}' not implemented. Choose from {sorted(factories)}")
    return factories[name]()


def attack_image(image, classifier, attacker, transform, device):
    """Attack one image in the classifier's input space.

    Returns (clean_pil, adv_pil, pred_clean, pred_adv). The clean and the
    attacked image go through exactly the same resize/quantisation pipeline,
    so the only difference CLIP sees is the adversarial perturbation.
    """
    x = transform(load_image(image)).unsqueeze(0).to(device)
    with torch.no_grad():
        pred_clean = classifier(x).argmax(dim=1)
    x_adv = attacker(x, pred_clean)  # untargeted, w.r.t. the classifier's own prediction
    clean_pil, adv_pil = tensor_to_pil(x), tensor_to_pil(x_adv)
    with torch.no_grad():  # predict on the image as it will be stored / seen by CLIP
        x_adv_q = transforms.functional.to_tensor(adv_pil).unsqueeze(0).to(device)
        pred_adv = classifier(x_adv_q).argmax(dim=1)
    return clean_pil, adv_pil, int(pred_clean.item()), int(pred_adv.item())


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------
IMAGE_PATTERNS = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")


def list_images(root):
    """All image files below ``root``, sorted (``set`` de-duplicates on case-insensitive FS)."""
    files = set()
    for pattern in IMAGE_PATTERNS:
        files.update(glob.glob(os.path.join(root, "**", pattern), recursive=True))
    return sorted(files)


def split_fit_test(img_dir, n_fit=N_FIT, n_test=N_TEST, seed=0):
    """Randomly sample a disjoint clean representative set and a test set."""
    paths = list_images(img_dir)
    if len(paths) < n_fit + n_test:
        raise ValueError(f"Found only {len(paths)} images in '{img_dir}', need {n_fit + n_test} "
                         f"({n_fit} clean images to fit A4D + {n_test} to attack).")
    rng = random.Random(seed)
    chosen = rng.sample(paths, n_fit + n_test)
    return chosen[:n_fit], chosen[n_fit:]


# -----------------------------------------------------------------------------
# Scoring / reporting
# -----------------------------------------------------------------------------
def auroc(negatives, positives):
    """AUROC for separating ``negatives`` (label 0) from ``positives`` (label 1)."""
    labels = np.concatenate([np.zeros(len(negatives)), np.ones(len(positives))])
    scores = np.concatenate([np.ravel(negatives), np.ravel(positives)])
    return roc_auc_score(labels, scores)


def save_histogram(scores_clean, scores_adv, auc, hist_path, title="", bins=50):
    os.makedirs(os.path.dirname(hist_path) or ".", exist_ok=True)
    plt.figure(figsize=(5, 4))
    plt.hist(scores_clean, bins=bins, alpha=0.6, label="Clean", density=True)
    plt.hist(scores_adv, bins=bins, alpha=0.6, label="Adversarial", density=True)
    plt.title(f"{title} A4D score (AUROC = {auc:.3f})".strip())
    plt.xlabel("A4D score s' (projection on PC1)")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(hist_path, dpi=200)
    plt.close()


def append_to_excel(path, rows):
    """Append a list of dict rows to an Excel file (created if missing)."""
    df = pd.DataFrame(rows)
    if os.path.exists(path):
        df = pd.concat([pd.read_excel(path), df], ignore_index=True)
    df.to_excel(path, index=False)


# -----------------------------------------------------------------------------
# One-call experiment (the evaluation protocol of the paper)
# -----------------------------------------------------------------------------
CACHE_FORMAT = 2  # bump when the cache content changes (old caches are ignored)


def run(img_dir, model_type="imagenet", model_path=None, attack="fgsm", epsilon=EPSILON,
        clip_model=DEFAULT_CLIP, prompts=None, out_dir="results", seed=0,
        n_fit=N_FIT, n_test=N_TEST, extra_code_dir=(), device=None, verbose=True):
    """Fit A4D on clean images, attack test images, and report the AUROC.

    Only ``img_dir`` is required; by default an ImageNet-pretrained DeiT-Small is
    attacked with FGSM (eps = 8/255). Returns a dict with the A4D AUROC (all
    attacked images and successful attacks only), the attack success rate and
    the per-prompt AUROCs.
    """
    log = print if verbose else (lambda *a, **k: None)
    for extra in extra_code_dir or ():
        sys.path.append(extra)
    seed_everything(seed)
    device = device or default_device()
    prompts = list(prompts) if prompts else list(DEFAULT_PROMPTS)

    clip_tag = clip_model.replace("/", "")
    run_name = (os.path.splitext(os.path.basename(model_path))[0] if model_path
                else f"{model_type}_deit_small")
    eps_tag = f"{epsilon:.4f}"
    cache_path = os.path.join(out_dir, "saved_embeddings",
                              f"{run_name}_{attack}_eps{eps_tag}_{clip_tag}.pt")
    detector_path = os.path.join(out_dir, f"detector_{run_name}_{clip_tag}.pt")
    per_prompt_xlsx = os.path.join(out_dir, f"results_{run_name}_{clip_tag}.xlsx")
    pca_xlsx = os.path.join(out_dir, f"results_pca_{run_name}_{clip_tag}.xlsx")
    hist_path = os.path.join(out_dir, "histograms",
                             f"hist_{run_name}_{attack}_eps{eps_tag}_{clip_tag}.png")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)

    # --- models ----------------------------------------------------------------
    classifier = load_classifier(model_type, model_path, device)
    transform = get_input_transform(model_type)
    n_classes = num_classes_of(classifier, transform, device)
    attacker = build_attacker(attack, classifier, epsilon, n_classes=n_classes, seed=seed)
    detector = A4D(clip_model, prompts, device=device)

    fit_paths, test_paths = split_fit_test(img_dir, n_fit, n_test, seed)
    log(f"{len(fit_paths)} clean images to fit A4D, {len(test_paths)} test images")

    def to_classifier_space(path):
        return tensor_to_pil(transform(load_image(path)))

    # --- fit A4D on clean images only --------------------------------------------
    saved = torch.load(detector_path, weights_only=False) if os.path.exists(detector_path) else None
    if saved and saved.get("fit_paths") == fit_paths and saved["prompts"] == prompts:
        detector.load_state_dict(saved)
        log(f"Loaded fitted detector: {detector_path}")
    else:
        detector.fit([to_classifier_space(p) for p in fit_paths])
        torch.save({**detector.state_dict(), "fit_paths": fit_paths}, detector_path)
        log(f"Saved fitted detector to {detector_path}")

    # --- attack the test images (on-disk cache of CLIP embeddings) -------------
    cache = torch.load(cache_path, map_location="cpu", weights_only=False) \
        if os.path.exists(cache_path) else {}
    if cache.get("format") != CACHE_FORMAT:
        cache = {"format": CACHE_FORMAT, "entries": {}}
    entries = cache["entries"]

    todo = [p for p in test_paths if p not in entries]
    for i, path in enumerate(todo, start=1):
        clean_pil, adv_pil, pred_clean, pred_adv = attack_image(
            path, classifier, attacker, transform, device)
        e_clean, e_adv = detector.embed([clean_pil, adv_pil])
        entries[path] = {"orig": e_clean, "adv": e_adv, "success": int(pred_adv != pred_clean)}
        if i % 25 == 0 or i == len(todo):
            log(f"  attacked {i}/{len(todo)}")
            torch.save(cache, cache_path)
    log(f"Embedding cache: {cache_path}")

    emb_orig = np.stack([entries[p]["orig"] for p in test_paths])
    emb_adv = np.stack([entries[p]["adv"] for p in test_paths])
    success = np.array([entries[p]["success"] for p in test_paths], dtype=bool)
    log(f"Attack success rate: {success.mean():.1%}")

    # --- per-prompt similarities -------------------------------------------------
    sim_orig = detector.similarities(embeddings=emb_orig)  # (n_test, N)
    sim_adv = detector.similarities(embeddings=emb_adv)
    rows = []
    for j, text in enumerate(prompts):
        s_o, s_a = sim_orig[:, j], sim_adv[:, j]
        rows.append({
            "attack": attack, "epsilon": epsilon, "text": text,
            "auc_all": auroc(s_o, s_a),
            "auc_succeeded": auroc(s_o, s_a[success]) if success.any() else np.nan,
            "num_original": len(s_o), "num_succeeded": int(success.sum()),
            "num_failed": int((~success).sum()),
        })
    append_to_excel(per_prompt_xlsx, rows)
    log(f"Saved per-prompt results to {per_prompt_xlsx}")

    # --- A4D (PCA) detector --------------------------------------------------------
    scores_orig = detector.score_similarities(sim_orig)
    scores_adv = detector.score_similarities(sim_adv)
    auc = auroc(scores_orig, scores_adv)
    auc_succ = auroc(scores_orig, scores_adv[success]) if success.any() else np.nan
    tpr = float((scores_adv > detector.threshold).mean())
    fpr = float((scores_orig > detector.threshold).mean())
    save_histogram(scores_orig, scores_adv, auc, hist_path, title=attack.upper())
    log(f"A4D AUROC ({attack}, eps={epsilon:.4f}): {auc:.4f}  "
        f"[successful attacks only: {auc_succ:.4f}]  "
        f"TPR/FPR @ threshold: {tpr:.1%}/{fpr:.1%}")

    append_to_excel(pca_xlsx, [{"run_name": attack, "epsilon": epsilon, "auc": auc,
                                "auc_succeeded": auc_succ, "attack_success_rate": success.mean()}])
    return {"attack": attack, "epsilon": epsilon, "auc": auc, "auc_succeeded": auc_succ,
            "attack_success_rate": float(success.mean()), "tpr_at_threshold": tpr,
            "fpr_at_threshold": fpr, "per_prompt": rows, "histogram": hist_path}


def main(args):
    return run(img_dir=args.img_dir, model_type=args.model_type, model_path=args.model_path,
               attack=args.attack, epsilon=args.epsilon, clip_model=args.clip_model,
               prompts=args.texts, out_dir=args.out_dir, seed=args.seed,
               n_fit=args.n_fit, n_test=args.n_test, extra_code_dir=args.extra_code_dir)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--img_dir", required=True,
                        help=f"Folder with images (searched recursively; needs >= {N_FIT + N_TEST})")
    parser.add_argument("--model_type", default="imagenet", choices=MODEL_TYPES,
                        help="Classifier to attack ('imagenet' needs no checkpoint)")
    parser.add_argument("--model_path", default=None, help="Classifier checkpoint")
    parser.add_argument("--attack", default="fgsm", choices=ATTACKS)
    parser.add_argument("--epsilon", type=float, default=EPSILON, help="default: 8/255")
    parser.add_argument("--clip_model", default=DEFAULT_CLIP)
    parser.add_argument("--texts", nargs="+", default=None,
                        help="Custom prompts (default: the 10 prompts of Table 2, prompts.py)")
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n_fit", type=int, default=N_FIT)
    parser.add_argument("--n_test", type=int, default=N_TEST)
    parser.add_argument("--extra_code_dir", nargs="*", default=[],
                        help="Folders to add to sys.path (where your model.py / models/ live)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
