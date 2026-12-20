"""Interactive demo of A4D (arXiv:2606.30342): zero-shot adversarial-image detection via CLIP.

    python demo.py                       # http://<host>:7860
    python demo.py --ref_dir my/clean/images --port 7861

What happens
------------
* A4D is fitted on M = 200 *clean* reference images only (default: Imagenette
  validation images). No classifier and no adversarial example is involved.
* To show what it catches, an independent ImageNet DeiT-Small classifier is
  attacked (FGSM / PGD / BIM / Square / ...). A4D never sees this classifier.
* The decision threshold is the 95th percentile of A4D scores of the clean
  reference images (i.e. ~5% false-positive rate on clean images).
"""

import argparse
import glob
import json
import os

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from A4D import (A4D, EPSILON, attack_image, build_attacker, default_device,  # noqa: E402
                 get_input_transform, load_classifier, load_image, num_classes_of,
                 seed_everything, split_fit_test, tensor_to_pil)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REF_DIR = os.path.join(HERE, "data", "imagenette2-320", "val")
CACHE_DIR = os.path.join(HERE, "demo_cache")

# Attacks offered in the demo (label -> torchattacks name). DeepFool is left out:
# on a 1000-class model it needs ~1000 backward passes per step (minutes on CPU).
ATTACK_CHOICES = {
    "FGSM": "fgsm",
    "PGD (10 steps)": "pgd",
    "BIM (10 steps)": "bim",
    "Square (black-box, slow on CPU)": "square",
    "CW (L2)": "cw",
    "AutoAttack (slow on CPU)": "autoattack",
}
GALLERY_ATTACKS = ["fgsm", "pgd", "bim"]
ATTACK_LABEL = {"fgsm": "FGSM", "pgd": "PGD", "bim": "BIM", "square": "Square",
                "cw": "CW", "autoattack": "AutoAttack"}
N_EXAMPLES = 6

CSS = """
.verdict-adv {background:#fde8e8;border-left:6px solid #d93025;padding:10px 14px;border-radius:8px}
.verdict-clean {background:#e6f4ea;border-left:6px solid #188038;padding:10px 14px;border-radius:8px}
footer {display:none !important}
"""


def imagenet_label(idx):
    try:
        from timm.data import ImageNetInfo
        return ImageNetInfo().index_to_description(idx).split(",")[0]
    except Exception:  # pragma: no cover - older timm
        return f"class {idx}"


def perturbation_image(clean, adv):
    """Amplified perturbation (adv - clean), mid-grey = no change."""
    d = np.asarray(adv, np.float32) - np.asarray(clean, np.float32)
    m = max(np.abs(d).max(), 1e-6)
    return Image.fromarray(np.uint8(np.clip(127.5 + 127.5 * d / m, 0, 255))), float(np.abs(d).max())


class DemoState:
    def __init__(self, ref_dir, device, seed=0):
        seed_everything(seed)
        torch.set_num_threads(os.cpu_count() or 4)
        self.device = device
        self.seed = seed
        os.makedirs(CACHE_DIR, exist_ok=True)

        print("Loading classifier (ImageNet DeiT-Small) ...")
        self.classifier = load_classifier("imagenet", None, device)
        self.transform = get_input_transform("imagenet")
        self.n_classes = num_classes_of(self.classifier, self.transform, device)

        print("Loading CLIP ViT-L/14 ...")
        self.det = A4D(device=device)

        fit_paths, pool = split_fit_test(ref_dir, n_fit=200, n_test=400, seed=seed)
        self.pool = pool
        self.fit_paths = set(fit_paths)
        det_path = os.path.join(CACHE_DIR, "detector.pt")
        saved = torch.load(det_path, weights_only=False) if os.path.exists(det_path) else None
        if saved and saved.get("fit_paths") == fit_paths:
            self.det.load_state_dict(saved)
            print(f"Loaded fitted detector from {det_path}")
        else:
            print("Fitting A4D on 200 clean reference images (one-off, cached) ...")
            self.det.fit([self.to_input(p) for p in fit_paths])
            torch.save({**self.det.state_dict(), "fit_paths": fit_paths}, det_path)
        print(f"Threshold (95th pct of clean scores): {self.det.threshold:.3f}")

        self.examples = self._load_or_build_examples()

    # -- helpers ----------------------------------------------------------------
    def to_input(self, img):
        """Resize / crop to the classifier input space (224x224) as a PIL image."""
        return tensor_to_pil(self.transform(load_image(img)))

    def attacker(self, name, eps):
        seed_everything(self.seed)
        return build_attacker(name, self.classifier, eps, n_classes=self.n_classes, seed=self.seed)

    def predict_label(self, pil):
        x = self.transform(pil).unsqueeze(0).to(self.device)
        with torch.no_grad():
            p = self.classifier(x).softmax(1)[0]
        i = int(p.argmax())
        return imagenet_label(i), float(p[i])

    # -- curated examples (cached) ---------------------------------------------------
    def _load_or_build_examples(self):
        ex_dir = os.path.join(CACHE_DIR, "examples")
        meta_path = os.path.join(ex_dir, "examples.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                return json.load(f)
        os.makedirs(ex_dir, exist_ok=True)
        print("Building example gallery (one-off, cached) ...")
        attackers = {a: self.attacker(a, EPSILON) for a in GALLERY_ATTACKS}
        examples, used_classes = [], set()
        ranked = self._rank_candidates()
        for path in ranked + [p for p in self.pool if p not in set(ranked)]:
            cls = os.path.basename(os.path.dirname(path))
            if cls in used_classes:
                continue
            clean = self.to_input(path)
            s_clean = self.det.score(clean)
            if s_clean > self.det.threshold:
                continue
            item = {"name": os.path.splitext(os.path.basename(path))[0], "clean_score": s_clean,
                    "clean_label": self.predict_label(clean)[0], "attacks": {}}
            advs = {}
            for a, atk in attackers.items():
                _, adv, pc, pa = attack_image(clean, self.classifier, atk, self.transform, self.device)
                s_adv = self.det.score(adv)
                if s_adv <= self.det.threshold or pa == pc:
                    break  # keep only images where the attack works *and* A4D catches it
                advs[a] = adv
                item["attacks"][a] = {"file": os.path.join(ex_dir, f"{item['name']}_{a}.png"),
                                      "score": s_adv, "label": imagenet_label(pa)}
            if len(advs) < len(attackers):
                continue
            for a, adv in advs.items():
                adv.save(item["attacks"][a]["file"])
            item["clean_file"] = os.path.join(ex_dir, f"{item['name']}_clean.png")
            clean.save(item["clean_file"])
            examples.append(item)
            used_classes.add(cls)
            print(f"  example {len(examples)}/{N_EXAMPLES}: {item['clean_label']}", flush=True)
            if len(examples) == N_EXAMPLES:
                break
        with open(meta_path, "w") as f:
            json.dump(examples, f, indent=1)
        return examples

    def _rank_candidates(self):
        """Order images by how clearly A4D separates them, using the embedding caches of
        ``python A4D.py --attack ...`` runs (results/saved_embeddings) if they exist."""
        thr, margins = self.det.threshold, {}
        for a in GALLERY_ATTACKS:
            name = f"imagenet_deit_small_{a}_eps{EPSILON:.4f}_ViT-L14.pt"
            found = sorted(glob.glob(os.path.join(HERE, "results", "**", name), recursive=True))
            found = [f for f in found if "tinyimagenet" not in f]
            if not found:
                return []
            path = found[0]
            entries = torch.load(path, weights_only=False).get("entries", {})
            for p, e in entries.items():
                if p in self.fit_paths:
                    continue
                m = min(self.det.score(embeddings=e["adv"][None])[0] - thr,
                        thr - self.det.score(embeddings=e["orig"][None])[0])
                if not e["success"]:
                    m = -np.inf
                margins.setdefault(p, []).append(m)
        good = {p: min(m) for p, m in margins.items() if len(m) == len(GALLERY_ATTACKS)}
        return sorted((p for p in good if good[p] > 0), key=lambda p: -good[p])

    # -- plots ---------------------------------------------------------------------------
    def score_plot(self, marks):
        """Clean reference distribution + threshold + markers [(label, score, color)]."""
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        ax.hist(self.det.fit_scores, bins=30, color="#8ab4f8", alpha=0.85,
                label="clean reference images")
        ax.axvline(self.det.threshold, color="#5f6368", ls="--", lw=1.5, label="threshold")
        ymax = ax.get_ylim()[1]
        for k, (label, s, color) in enumerate(marks):
            ax.axvline(s, color=color, lw=2.5)
            ax.text(s, ymax * (0.92 - 0.12 * k), f" {label}", color=color,
                    fontsize=9, fontweight="bold")
        lo = min([self.det.fit_scores.min()] + [m[1] for m in marks]) - 0.5
        hi = max([self.det.fit_scores.max()] + [m[1] for m in marks]) + 0.5
        ax.set_xlim(lo, hi)
        ax.set_xlabel("A4D score s'  (higher = more likely adversarial)")
        ax.set_yticks([])
        ax.legend(loc="upper left", fontsize=8, frameon=False)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        fig.tight_layout()
        return fig

    def prompt_plot(self, pils, names, colors):
        """Standardised similarity to each prompt (u~) - why A4D flags an image."""
        U = self.det.scaler.transform(self.det.similarities(pils))
        n = len(self.det.prompts)
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        h = 0.8 / len(pils)
        for k, (u, name, c) in enumerate(zip(U, names, colors)):
            ax.barh(np.arange(n) + k * h, u, height=h, color=c, label=name)
        ax.set_yticks(np.arange(n) + h * (len(pils) - 1) / 2)
        ax.set_yticklabels([p.replace("An image ", "… ") for p in self.det.prompts], fontsize=8)
        ax.invert_yaxis()
        ax.axvline(0, color="#5f6368", lw=0.8)
        ax.set_xlabel("standardised CLIP similarity (σ from clean mean)")
        ax.legend(fontsize=8, frameon=False, loc="lower right")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        fig.tight_layout()
        return fig

    def gallery_items(self):
        items = []
        for ex in self.examples:
            items.append((ex["clean_file"], f"CLEAN · “{ex['clean_label']}” · s'={ex['clean_score']:.2f} ✅"))
            for a in GALLERY_ATTACKS:
                r = ex["attacks"][a]
                items.append((r["file"], f"{ATTACK_LABEL[a]} · “{r['label']}” · s'={r['score']:.2f} 🚨"))
        return items

    def overview_plot(self):
        fig, ax = plt.subplots(figsize=(7, 3.2))
        ax.hist(self.det.fit_scores, bins=30, color="#8ab4f8", alpha=0.85, density=True,
                label="clean reference (fit set)")
        ax.axvline(self.det.threshold, color="#5f6368", ls="--", lw=1.5, label="threshold (5% FPR)")
        cmap = {"clean": "#188038", "fgsm": "#d93025", "pgd": "#e37400", "bim": "#a142f4",
                "square": "#c5221f"}
        ax.scatter([e["clean_score"] for e in self.examples], np.full(len(self.examples), 0.02),
                   color=cmap["clean"], s=60, zorder=3, label="examples: clean")
        for k, a in enumerate(GALLERY_ATTACKS):
            ax.scatter([e["attacks"][a]["score"] for e in self.examples],
                       np.full(len(self.examples), 0.06 + 0.04 * k), color=cmap[a], s=60,
                       marker="^", zorder=3, label=f"examples: {ATTACK_LABEL[a]}")
        ax.set_xlabel("A4D score s'")
        ax.set_yticks([])
        ax.legend(fontsize=7, frameon=False, ncol=2)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        fig.tight_layout()
        return fig

    # -- main interaction ----------------------------------------------------------------
    def analyse(self, image, mode, attack_label, eps255):
        if image is None:
            raise gr.Error("Please upload an image (or click one of the examples).")
        clean = self.to_input(image)
        s_clean = self.det.score(clean)
        lab_clean, p_clean = self.predict_label(clean)
        thr = self.det.threshold

        def verdict(s):
            return ("🚨 **ADVERSARIAL**", "adv") if s > thr else ("✅ **clean**", "clean")

        if mode.startswith("Only detect"):
            v, cls = verdict(s_clean)
            md = (f"<div class='verdict-{cls}'>\n\n### {v}\n\n"
                  f"A4D score s' = **{s_clean:.2f}** (threshold {thr:.2f})<br>"
                  f"Classifier sees: “{lab_clean}” ({p_clean:.0%})\n\n</div>")
            return (clean, None, None, md,
                    self.score_plot([("your image", s_clean, "#d93025" if cls == "adv" else "#188038")]),
                    self.prompt_plot([clean], ["your image"], ["#1a73e8"]))

        attack = ATTACK_CHOICES[attack_label]
        eps = float(eps255) / 255
        _, adv, pc, pa = attack_image(clean, self.classifier, self.attacker(attack, eps),
                                      self.transform, self.device)
        s_adv = self.det.score(adv)
        lab_adv, p_adv = self.predict_label(adv)
        pert, linf = perturbation_image(clean, adv)
        v_c, c_c = verdict(s_clean)
        v_a, c_a = verdict(s_adv)
        fooled = "✔️ fooled the classifier" if pa != pc else "✖️ did not change the prediction"
        md = (
            f"<div class='verdict-{c_a}'>\n\n### Attacked image → {v_a}\n\n"
            f"A4D score s' = **{s_adv:.2f}** (threshold {thr:.2f})<br>"
            f"{ATTACK_LABEL[attack]} (ε = {eps255:g}/255, max |δ| = {linf:.0f}/255) {fooled}: "
            f"“{lab_clean}” → “{lab_adv}” ({p_adv:.0%})\n\n</div>\n\n"
            f"<div class='verdict-{c_c}'>\n\nOriginal image → {v_c} &nbsp; (s' = {s_clean:.2f}, "
            f"classifier: “{lab_clean}” {p_clean:.0%})\n\n</div>"
        )
        plot = self.score_plot([("original", s_clean, "#188038"),
                                (f"{ATTACK_LABEL[attack]}", s_adv, "#d93025")])
        pplot = self.prompt_plot([clean, adv], ["original", ATTACK_LABEL[attack]],
                                 ["#188038", "#d93025"])
        return clean, adv, pert, md, plot, pplot


def build_ui(state):
    intro = (
        "# A4D — zero-shot adversarial attack detection with CLIP\n"
        "**A Classifier-Agnostic Zero-Shot Adversarial Attack Detection via CLIP** "
        "(Krakover, Levi, Gofer, Gilboa — [arXiv:2606.30342](https://arxiv.org/abs/2606.30342))\n\n"
        "A4D embeds an image with CLIP, measures its cosine similarity to 10 prompts such as "
        "*“An image with noise”*, standardises the 10 similarities with statistics of 200 clean "
        "images and projects them on their first principal component: **s' = ũ'ᵀv₁**. "
        "It never sees the classifier or the attack. Here we attack an ImageNet DeiT-Small "
        f"(ε = 8/255) and flag images whose score exceeds the 95th percentile of clean scores "
        f"(threshold = {state.det.threshold:.2f})."
    )
    with gr.Blocks(title="A4D demo") as ui:
        gr.Markdown(intro)
        with gr.Tab("🔍 Try your own image"):
            with gr.Row():
                with gr.Column(scale=1):
                    inp = gr.Image(type="pil", label="Your image", height=300,
                                   sources=["upload", "clipboard", "webcam"])
                    mode = gr.Radio(
                        ["Attack it, then detect", "Only detect (image may already be attacked)"],
                        value="Attack it, then detect", label="Mode")
                    atk = gr.Dropdown(list(ATTACK_CHOICES), value="PGD (10 steps)", label="Attack")
                    eps = gr.Slider(1, 16, value=8, step=1, label="ε (×1/255, L∞ attacks)")
                    btn = gr.Button("Run A4D", variant="primary")
                    gr.Examples([[ex["clean_file"]] for ex in state.examples]
                                + [[ex["attacks"]["pgd"]["file"]] for ex in state.examples[:2]],
                                inputs=[inp], label="Example images (the last ones are already "
                                                    "PGD-attacked — try 'Only detect')")
                with gr.Column(scale=2):
                    verdict_md = gr.Markdown()
                    with gr.Row():
                        out_clean = gr.Image(label="Original (classifier input, 224×224)", height=224)
                        out_adv = gr.Image(label="Attacked (download & re-upload it!)", height=224,
                                           format="png")
                        out_pert = gr.Image(label="Perturbation (amplified)", height=224)
                    with gr.Row():
                        out_plot = gr.Plot(label="Where the scores fall")
                        out_pplot = gr.Plot(label="Per-prompt evidence")
            btn.click(state.analyse, [inp, mode, atk, eps],
                      [out_clean, out_adv, out_pert, verdict_md, out_plot, out_pplot])
            mode.change(lambda m: [gr.update(interactive=m.startswith("Attack"))] * 2,
                        mode, [atk, eps])

        with gr.Tab("🖼️ Examples A4D catches"):
            gr.Markdown(
                "Each row: a clean Imagenette image (not in the fit set) and three attacks on the "
                "ImageNet DeiT-Small classifier, all at ε = 8/255. Every attack changes the "
                "classifier's prediction (shown in quotes), the perturbation is invisible — yet "
                "A4D's score jumps above the threshold. (Examples were selected among images "
                "where all three attacks are caught; see the paper for AUROCs over full test sets.)")
            gr.Gallery(state.gallery_items(), columns=1 + len(GALLERY_ATTACKS), height="auto",
                       object_fit="contain", label="clean | FGSM | PGD | BIM")
            gr.Plot(state.overview_plot(), label="Scores of the examples vs. clean reference")

        with gr.Tab("ℹ️ Prompts & method"):
            gr.Markdown(
                "### Prompt dictionary (Table 2)\n"
                + "\n".join(f"{i}. *{p}*" for i, p in enumerate(state.det.prompts, 1))
                + "\n\n### Algorithm\n"
                "1. P ∈ ℝ^{M×N}: cosine similarities of M = 200 clean images to the N = 10 prompts.\n"
                "2. Standardise each column of P → P̃; v₁ = first principal direction of P̃.\n"
                "3. For a new image: u'ⱼ = cos(z_I', z_Tⱼ) → standardise → **s' = ũ'ᵀ v₁**.\n\n"
                "The threshold used for the verdict is the 95th percentile of s' on the clean "
                "fit set (≈5% false positives); the paper reports threshold-free AUROC.\n\n"
                "*Note:* A4D models the distribution of the clean reference images; very "
                "different images (screenshots, drawings, heavy JPEG, tiny images) can be "
                "flagged even when they were not attacked.")
    return ui


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref_dir", default=DEFAULT_REF_DIR, help="folder of clean reference images")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    args = ap.parse_args()
    state = DemoState(args.ref_dir, default_device())
    build_ui(state).queue().launch(server_name=args.host, server_port=args.port, share=args.share,
                                   allowed_paths=[CACHE_DIR], css=CSS, theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
