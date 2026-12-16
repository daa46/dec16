"""Build and execute the results notebook from a completed experiment."""
import json
import os
import sys
from pathlib import Path

import nbformat as nbf
import nbconvert
from nbclient import NotebookClient
from nbconvert import HTMLExporter


def build(root: Path, output: Path, short_url: str, long_url: str):
    output.mkdir(parents=True, exist_ok=True)
    nb = nbf.v4.new_notebook()
    cells = []
    def md(s): cells.append(nbf.v4.new_markdown_cell(s))
    def code(s): cells.append(nbf.v4.new_code_cell(s))
    md("# Image Denoising: Restore Noisy Images\n**Denali Archer · CSCI E-89 Deep Learning · Fall 2026 · Topic 72**\n\nThis executed tutorial reads one completed CPU experiment. The full training command appears below; **the notebook execution displays and verifies saved outputs, it does not retrain**. All numbers and plots come from `outputs/`. Source data: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), 32×32 RGB images.")
    md("## 1. Reproduction and question\nHow much does a small convolutional autoencoder improve on leaving an image noisy or applying Gaussian smoothing, and how does that change with noise severity? Gaussian noise SDs are 0.05, 0.10 and 0.20 after scaling pixels to [0, 1]. For a fresh run, install the pinned requirements in a Python 3.10 environment, download the [official CIFAR-10 Python archive](https://www.cs.toronto.edu/~kriz/cifar.html) into `data/`, verify MD5 `c58f30108f718f92721af3b95e74349a`, extract it there, then run the printed command from the extracted ZIP root. The experiment downloads no data automatically. Earlier exploratory models were scored on a different 2,000-image subset of the official test split; the final subset below is disjoint and was held out from checkpoint and blur selection. This notebook runs offline from the saved final results included in the ZIP.")
    code("""from pathlib import Path
import sys, json, pandas as pd, numpy as np
from IPython.display import display, Image
ROOT = Path.cwd() if (Path.cwd()/'outputs/config.json').exists() else Path.cwd().parent
assert (ROOT/'outputs/config.json').exists(), 'Run from the extracted project root or submission/ directory.'
sys.path.insert(0, str(ROOT))
config = json.loads((ROOT/'outputs/config.json').read_text())
summary = pd.read_csv(ROOT/'outputs/summary.csv')
paired = pd.read_csv(ROOT/'outputs/paired_differences.csv')
history = pd.read_csv(ROOT/'outputs/history.csv')
print('Device:',config['device'],'| Train/validation/test:',config['train_count'],config['val_count'],config['test_count'])
print('Seed:',config['seed'],'| Epochs:',config['epochs'],'| Best epoch:',config['best_epoch'])
print('Measured total seconds:',config['total_seconds'])
print('Reproduce: python experiment.py run --train-count {train_count} --val-count {val_count} --test-count {test_count} --test-offset {test_offset} --epochs {epochs} --batch-size {batch_size} --threads {threads}'.format(**config))
print('Then run: python generalization.py and python verify_results.py')""")
    md("## 2. Data and split\nCIFAR-10 has 50,000 training and 10,000 test images. A seeded permutation of the training split reserves validation images; a second seeded permutation selects the official test subset. The split rule and counts are saved in `outputs/config.json`. Labels are not inputs to the model. Training creates new Gaussian noise each batch; validation and test use fixed noise per severity. Every method receives the same corrupted tensor at a given severity.")
    code("print(config['split_rule']); print('Noise SDs:',config['noise_sd']); print('Blur grid:',config['blur_grid'])")
    md("## 3. Network and training\nThe encoder maps **3×32×32 → 24×32×32 → 48×16×16 → 64×8×8**. The decoder upsamples through **48×16×16 → 24×32×32** to a 3-channel correction. Learned skip features at 16×16 and 32×32 preserve detail; a residual shortcut adds the noisy input before clipping to [0, 1]. The 8×8 bottleneck supplies broader context. No clean image or label is given as input. The complete original implementation is in `experiment.py`. We minimize RGB MSE with Adam at learning rate 0.001 and save the lowest validation-loss checkpoint. Course Lecture 13 introduces denoising autoencoders (slides 40–42); my HW06 Problem 5 used dropout corruption on grayscale MNIST. This project implements a separate RGB model and Gaussian-noise experiment; it does not reuse the HW06 model or results.")
    code("""from experiment import Denoiser
model = Denoiser()
assert sum(p.numel() for p in model.parameters()) == config['parameter_count']
print(model)
print('Trainable parameters:',config['parameter_count'])
print('Smoke test:', json.loads((ROOT/'outputs/smoke.json').read_text()))""")
    code("display(Image(data=(ROOT/'outputs/loss.png').read_bytes()))")
    md("## 4. Blur selection\nGaussian smoothing is a distinct method: its kernel width is **not** the injected noise SD. We choose one width per known severity from a small grid, using validation PSNR only. This gives blur a fair tuned baseline. The autoencoder is one model trained across all three severities and receives no explicit severity label.")
    code("print('Validation-selected blur SD:',config['selected_blur_sigma']); display(pd.DataFrame(config['blur_validation_psnr_db']).T.round(3))")
    md("## 5. Held-out evaluation\nEach image yields RGB MSE (lower is better), PSNR in dB (higher) and SSIM (higher). PSNR is computed from each image's MSE before averaging. SSIM uses `data_range=1` and `channel_axis=-1`. `skimage.metrics` supplies SSIM; a manual PSNR calculation was checked against `skimage.metrics.peak_signal_noise_ratio`. Paired differences compare the *same test image and noisy input* after blur and autoencoder. Bootstrap intervals resample image IDs within each severity; they are descriptive, not proof of population-wide superiority.")
    code("display(summary.round(4)); display(paired.round(4)); print(config['metric_reference_check'])")
    code("display(Image(data=(ROOT/'outputs/performance.png').read_bytes()))")
    md("## 6. Visual evidence and smallest gain\nThe top row is the image with autoencoder-versus-blur PSNR difference nearest the test median at SD 0.10; the bottom row has the smallest, still positive difference. IDs are official CIFAR-10 test indices. Each row uses the same clean target and noisy input. Smoothing removes texture along with noise; the autoencoder can also soften fine detail. PSNR and SSIM cannot decide whether a recovered detail is semantically faithful, and 32×32 images limit visual interpretation.")
    code("display(Image(data=(ROOT/'outputs/examples.png').read_bytes()))")
    md("## 7. Separate generalization test\nAfter finishing the Gaussian comparison, I froze the weights and independently assigned each RGB pixel location a 5% probability of black and a 5% probability of white. Neither the model nor blur was retrained or retuned; blur uses the validation-selected width for Gaussian SD 0.10. This is a distinct corruption and is not part of the Gaussian result table.")
    code("display(pd.read_csv(ROOT/'outputs/salt_pepper_summary.csv').round(4)); display(Image(data=(ROOT/'outputs/salt_pepper.png').read_bytes()))")
    md("## 8. Offline demo\nThe ZIP includes one small clean held-out sample and the best weights. This cell adds exactly the saved fixed noise, runs both methods, and asserts that all four arrays match the original run within numerical tolerance. It needs no CIFAR download or training.")
    code("""import torch
from experiment import fixed_noisy, gaussian_blur, model_batch
torch.set_num_threads(2)
model.load_state_dict(torch.load(ROOT/'outputs/best_weights.pt', map_location='cpu', weights_only=True))
sample = np.load(ROOT/'samples/clean_sample.npy')
clean = torch.from_numpy(sample.copy()).permute(2,0,1).float().unsqueeze(0)/255
noisy = fixed_noisy(clean, 0.10, config['seed']+9900)
blur = gaussian_blur(noisy, config['selected_blur_sigma']['0.1'])
auto = model_batch(model, noisy, 1)
expected = np.load(ROOT/'outputs/demo_expected.npz')
for name, tensor in [('clean',clean),('noisy',noisy),('blur',blur),('autoencoder',auto)]:
    error = np.max(np.abs(tensor.numpy()-expected[name]))
    assert error < 2e-5, (name,error)
print('Offline demo matches saved run.')
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1,4,figsize=(11,3))
for ax,title,tensor in zip(axs,['Clean','Noisy','Gaussian blur','Autoencoder'],[clean,noisy,blur,auto]):
    ax.imshow(tensor[0].permute(1,2,0).detach().numpy()); ax.set_title(title); ax.axis('off')
# Save explicitly because experiment.py uses the noninteractive Agg backend.
from io import BytesIO
fig.tight_layout()
with BytesIO() as buffer:
    fig.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    display(Image(data=buffer.getvalue(), format='png'))""")
    md(f"## 9. Interpretation, limits and references\nThis comparison is limited to a fixed CIFAR-10 subset, synthetic corruption, one compact architecture, and one blur grid. Per-image scores and the selected smallest Gaussian gain are available in `outputs/per_image_scores.csv`. The network beat tuned blur on every scored Gaussian test image at all three severities, but the frozen network lost to blur on the separate salt-and-pepper test. The model was not tested on real camera noise or larger images. These findings should not be generalized to other corruptions without testing.\n\n**Sources:** course Lecture 13, *Image Generation Models*, slides 40–42; Archer HW06 Problem 5 (prior course context, no model or results reused); [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html) and [Krizhevsky (2009), *Learning Multiple Layers of Features from Tiny Images*](https://cave.cs.toronto.edu/kriz/learning-features-2009-TR.pdf); PyTorch and torchvision APIs; Wang et al., “Image quality assessment: from error visibility to structural similarity,” IEEE TIP 2004 (SSIM); scikit-image metric implementation. I used OpenAI Codex to assist with implementation and analysis.\n\n**Short video:** {short_url}  \n**Long video:** {long_url}")
    nb.cells = cells
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.10"}}
    spec = root / "kernelspecs/kernels/denoising"
    spec.mkdir(parents=True, exist_ok=True)
    (spec / "kernel.json").write_text(json.dumps({"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                                              "display_name": "Image Denoising (Python 3)", "language": "python",
                                              "env": {"MPLCONFIGDIR": str(root / ".mplconfig")}}))
    # The selected Python may share packages with another environment; locate
    # nbconvert's installed templates as well as this project's kernelspec.
    template_root = next((base / "share/jupyter" for base in Path(nbconvert.__file__).resolve().parents
                          if (base / "share/jupyter/nbconvert/templates/lab").is_dir()), None)
    paths = [str(root / "kernelspecs")]
    if template_root is not None:
        paths.append(str(template_root))
    os.environ["JUPYTER_PATH"] = os.pathsep.join(paths)
    for name, path in (("JUPYTER_RUNTIME_DIR", root / ".jupyter_runtime"), ("IPYTHONDIR", root / ".ipython")):
        path.mkdir(exist_ok=True)
        os.environ[name] = str(path)
    nb = NotebookClient(nb, timeout=600, kernel_name="denoising", resources={"metadata": {"path": str(root)}}).execute()
    demo = next(cell for cell in nb.cells if cell.cell_type == "code" and "Offline demo matches saved run." in cell.source)
    assert any(o.get("data", {}).get("image/png") for o in demo.outputs), "The offline demo must display its image."
    ipynb = output / "ImageDenoising_ArcherDenali.ipynb"
    nbf.write(nb, ipynb)
    exporter = HTMLExporter()
    exporter.exclude_input = False
    html, _ = exporter.from_notebook_node(nb)
    (output / "ImageDenoising_ArcherDenali.html").write_text(html)
    assert not any(out.get("output_type") == "error" for cell in nb.cells for out in cell.get("outputs", []))
    assert "data:image/png;base64" in html
    return ipynb
