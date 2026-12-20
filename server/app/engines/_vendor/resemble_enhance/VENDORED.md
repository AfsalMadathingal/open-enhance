Vendored from resemble-enhance 0.0.1 (https://github.com/resemble-ai/resemble-enhance), MIT License (see LICENSE).
Only inference code is kept. Changes: removed deepspeed/omegaconf/rich/matplotlib/pandas/tqdm imports
(training-only), hparams YAML read with PyYAML, torch.load(weights_only=False) for torch>=2.6,
torch.jit.script decorator removed (gone in torch 2.16), alias_free_torch depthwise convs rewritten as
batch-folded convs (oneDNN aarch64 crash), enhancer/inference.py takes an explicit run_dir (weights fetched by scripts/download_models.py).
