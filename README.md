# A4D — Attack- and Architecture-Agnostic Adversarial Detector

Code for **"A Classifier-Agnostic Zero-Shot Adversarial Attack Detection via CLIP"**
(H. Krakover, M. Y. Levi, E. Gofer, G. Gilboa — [arXiv:2606.30342](https://arxiv.org/abs/2606.30342),
[project page](https://yossilevii100.github.io/A4D/)).

A4D embeds an image with CLIP, computes its cosine similarity to the 10 prompts of
Table 2 (`prompts.py`), standardises the similarity vector with statistics of
M = 200 clean images, and projects it on their first principal component:
`s' = ũ'ᵀ v₁` (Eq. 1). It uses no classifier, no attack and no adversarial examples.

## Files

| File | What it is |
|---|---|
| `A4D.py` | The detector (`A4D` class), the evaluation protocol (`run(...)`) and the CLI |
| `prompts.py` | The prompt dictionary of Table 2 |
| `demo.py` | Interactive Gradio demo (examples it catches + upload your own image) |
| `run_all.sh` / `summarize.py` | All 7 attacks × 2 datasets on all GPUs, then one summary table |
| `docs/` | Project page |

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128  # or /whl/cpu
.venv/bin/pip install "setuptools>=70,<81" wheel ftfy regex tqdm timm torchattacks==3.5.1 \
    scikit-learn pandas openpyxl matplotlib "gradio>=6"
.venv/bin/pip install --no-build-isolation git+https://github.com/openai/CLIP.git
```

> torch ≥ 2.10 removed `torch.jit.load`, which the OpenAI `clip` package needs to load
> its checkpoints. Use torch ≤ 2.9 (tested with 2.8).

## Use it

```python
from A4D import A4D
det = A4D().fit(clean_images)   # ~200 clean PIL images or paths from your data
det.score(img)                  # s' (higher = more likely adversarial)
det.predict(img)                # s' > 95th percentile of clean scores
det.save("a4d.pt"); det = A4D.load("a4d.pt")
```

One call for the paper's evaluation protocol (fit on 200 clean images, attack 200 test
images, report AUROC). Works out of the box with an ImageNet DeiT-Small:

```python
from A4D import run
run("data/imagenette2-320/val", attack="pgd")
```

```bash
python A4D.py --img_dir data/tiny-imagenet-200/val --attack fgsm
python A4D.py --model_type deit --model_path ckpt/deit_small_tiny.pth --img_dir data/tiny-imagenet-200/val --attack pgd
bash run_all.sh && python summarize.py     # everything, on all GPUs
```

## Results with this code

`bash run_all.sh && python summarize.py`: M = 200 clean images to fit, 200 attacked test
images, ε = 8/255, CLIP ViT-L/14. The attacked classifier here is an **ImageNet-pretrained
DeiT-Small** (timm), not the fine-tuned checkpoints of the paper. AUROC (%):

| Dataset | FGSM | PGD | AutoAttack | BIM | CW | DeepFool | Square |
|---|---|---|---|---|---|---|---|
| Tiny-ImageNet (val) | 97.82 | 97.64 | 98.45 | 97.70 | 77.04 | 53.32* | 90.40 |
| Imagenette (val, 320px) | 95.04 | 80.68 | 84.48 | 84.02 | 54.21 | *running* | 96.23 |
| Paper, Table 3 (Tiny-ImageNet, DeiT-Small) | 99.24 | 98.16 | 98.39 | 97.76 | 77.31 | 78.62 | 97.84 |

\* DeepFool finds a *minimal* perturbation (most pixels change by < 1/255). Once the attacked
image is stored as an 8-bit image, which is what CLIP and the classifier see here, the perturbation
mostly rounds away: the attack success rate drops to 0% and nothing is left to detect.

On Tiny-ImageNet the numbers are close to the paper. On higher-resolution images
(Imagenette) the iterative L∞ attacks are harder to detect.

## Demo

```bash
python demo.py            # http://<host>:7860
```

Data: `data/imagenette2-320` (https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz) and
`data/tiny-imagenet-200` (http://cs231n.stanford.edu/tiny-imagenet-200.zip).
