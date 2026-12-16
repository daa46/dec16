# Image Denoising — Denali Archer

CSCI E-89 Topic 72. The project compares a residual convolutional autoencoder, validation-tuned Gaussian blur, and untouched noisy input on CIFAR-10. The submitted notebook is executed from saved outputs; `experiment.py` reproduces training.

## Offline demo from the ZIP (no CIFAR-10 required)

Create a Python 3.10 environment, install `requirements.txt`, and run `python experiment.py demo` in the extracted project directory. This loads `outputs/best_weights.pt` and `samples/clean_sample.npy`, checks all methods against `outputs/demo_expected.npz`, and writes `demo.png`. No paths need editing.

## Full experiment

Download the official CIFAR-10 Python archive from https://www.cs.toronto.edu/~kriz/cifar.html into `data/cifar-10-python.tar.gz` and extract it there. Verify MD5 `c58f30108f718f92721af3b95e74349a`.

Run: `python experiment.py run --train-count 20000 --val-count 2000 --test-count 2000 --test-offset 2000 --epochs 25 --batch-size 128 --threads 6`.

To regenerate the separate salt-and-pepper experiment after training, run `python generalization.py`. Both models use the same held-out subset. The network weights and blur setting stay fixed.

The `data/` directory is deliberately excluded from the ZIP. Config, history, summary, paired intervals, per-image scores, weights, sample and figures are included. Exploratory pilot summaries and settings are under `outputs/exploratory/`; those first 2,000 selected official-test images are disjoint from the final held-out 2,000. Python, PyTorch, torchvision and Jupyter are used. Tested environment details are in `outputs/config.json`. The code was developed with AI assistance (OpenAI Codex) under student review.

With the full CIFAR-10 archive extracted, `python verify_results.py` independently recomputes selected saved metrics and checks split separation. Its verified result is saved in `outputs/verification.json`.

## Video links

- Short presentation — [SHORT_YOUTUBE_URL]
- Full walkthrough — [LONG_YOUTUBE_URL]

The package is a draft until both video links are replaced. To update them without retraining, run `python build_submission.py --short-url ACTUAL_SHORT_URL --long-url ACTUAL_LONG_URL` from the project root.
