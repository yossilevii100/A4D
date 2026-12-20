"""Dictionary of text prompts used by A4D (Table 2 of arXiv:2606.30342, N = 10).

The order matches the prompt IDs in the paper (Table 2 / Fig. 5).
Note: CLIP's tokenizer lower-cases its input, so capitalisation does not matter.
"""

DEFAULT_PROMPTS = [
    "An image with noise",                      # 1
    "An image with unnatural texture",          # 2
    "An image with digital distortions",        # 3
    "An image with corrupted pixels",           # 4
    "An image with adversarial perturbations",  # 5
    "An image that was modified artificially",  # 6
    "An image with strange visual artifacts",   # 7
    "An image with high-frequency noise",       # 8
    "An image that contains tampering",         # 9
    "An image with pixel-level manipulation",   # 10
]
