"""Generate Canvas files from measured outputs; never retrains the model.

URL update: python build_submission.py --short-url URL --long-url URL
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from pptx import Presentation
from pptx.dml.color import RGBColor as PPTColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches as PInches, Pt as PPt

from make_notebook import build as build_notebook

ROOT = Path(__file__).resolve().parent
STEM = "ImageDenoising_ArcherDenali"
TITLE = "Image Denoising: Restore Noisy Images"
NAME = "Denali Archer"
NAVY, TEAL = RGBColor(20, 45, 69), RGBColor(3, 119, 134)


def read_results():
    config = json.loads((ROOT / "outputs/config.json").read_text())
    with (ROOT / "outputs/summary.csv").open() as f: summary = list(csv.DictReader(f))
    with (ROOT / "outputs/paired_differences.csv").open() as f: paired = list(csv.DictReader(f))
    def s(level, method):
        return next(r for r in summary if abs(float(r["noise_sd"]) - level) < 1e-8 and r["method"] == method)
    def p(level): return next(r for r in paired if abs(float(r["noise_sd"]) - level) < 1e-8)
    return config, s, p


def smallest_gaussian_gain(level):
    with (ROOT / "outputs/per_image_scores.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if abs(float(r["noise_sd"]) - level) < 1e-8]
    blur = {r["test_id"]: float(r["psnr_db"]) for r in rows if r["method"] == "blur"}
    return min(float(r["psnr_db"]) - blur[r["test_id"]] for r in rows if r["method"] == "autoencoder")


def set_doc_style(doc):
    sec = doc.sections[0]
    sec.top_margin = Inches(.72); sec.bottom_margin = Inches(.68)
    sec.left_margin = Inches(.78); sec.right_margin = Inches(.78)
    sec.header_distance = Inches(.34); sec.footer_distance = Inches(.34)
    style = doc.styles["Normal"]
    style.font.name = "Aptos"; style.font.size = Pt(10)
    style.paragraph_format.space_after = Pt(6)
    for name, size in (("Title", 20), ("Heading 1", 15), ("Heading 2", 11.5)):
        st = doc.styles[name]; st.font.name = "Aptos Display"; st.font.size = Pt(size); st.font.color.rgb = NAVY
    sec.header.paragraphs[0].text = f"{NAME}  |  {TITLE}"
    sec.header.paragraphs[0].style = "Caption"
    sec.header.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT


def add_page_number(doc):
    p = doc.sections[0].footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p.add_run("Denali Archer  ·  Page ")
    field = OxmlElement("w:fldSimple"); field.set(qn("w:instr"), "PAGE")
    p._p.append(field)


def abstract_paragraphs(config, s, p, short_url, long_url):
    a1, b1, n1 = (s(.10, m) for m in ("autoencoder", "blur", "noisy"))
    a2, b2 = s(.20, "autoencoder"), s(.20, "blur")
    d1, d2 = p(.10), p(.20)
    all_won = all(float(p(level)["autoencoder_win_fraction"]) == 1.0 for level in (.05, .10, .20))
    conclusion = "The network had higher PSNR than blur on every scored Gaussian image and the separate salt-and-pepper test favored blur." if all_won else "The network's Gaussian gains varied by image; the separate salt-and-pepper test favored blur."
    return [
        ("Problem and question", "Can a small neural network restore noisy natural images better than leaving them noisy or applying a tuned Gaussian blur? I tested this at three synthetic noise levels, with the same corrupted images and clean targets for every method."),
        ("Data and method", f"The data are public 32×32 RGB CIFAR-10 images (https://www.cs.toronto.edu/~kriz/cifar.html), scaled to [0, 1]. I used {config['train_count']:,} training, {config['val_count']:,} validation and {config['test_count']:,} test images. The final test set was separate from the images scored in pilot runs. I trained one compact residual convolutional autoencoder with fresh Gaussian noise at SD 0.05, 0.10 and 0.20. The best validation checkpoint was tested after blur widths were selected on validation data alone."),
        ("Measured results", f"At SD 0.10, mean PSNR was {float(n1['mean_psnr_db']):.2f} dB for the noisy input, {float(b1['mean_psnr_db']):.2f} dB for blur and {float(a1['mean_psnr_db']):.2f} dB for the autoencoder (n={config['test_count']:,}). The paired autoencoder–blur difference was {float(d1['mean_psnr_gain_vs_blur_db']):+.2f} dB (bootstrap 95% interval {float(d1['ci95_low_db']):+.2f} to {float(d1['ci95_high_db']):+.2f}). At SD 0.20, that difference was {float(d2['mean_psnr_gain_vs_blur_db']):+.2f} dB. {conclusion}"),
        ("Use, benefit and limits", "Denoising can make low-resolution photographs easier to inspect. The neural model learns a data-dependent correction, while Gaussian blur is simple and fast. This study uses synthetic Gaussian noise and a small CIFAR-10 subset; results do not establish performance on real camera noise. PSNR and SSIM summarize fidelity but do not guarantee visually faithful detail."),
        ("Working demo", "The ZIP contains compact weights and one held-out sample. Its offline demo reloads the weights, adds fixed noise, renders all methods, and checks the outputs against the saved experiment without retraining."),
        ("Videos", f"2-minute video: {short_url}\n15-minute video: {long_url}"),
    ]


def add_abstract(doc, config, s, p, short_url, long_url):
    doc.add_heading(TITLE, 0)
    by = doc.add_paragraph(f"{NAME}  ·  Harvard Extension School  ·  CSCI E-89 Deep Learning  ·  Fall 2026")
    by.style = "Subtitle"
    for heading, content in abstract_paragraphs(config, s, p, short_url, long_url):
        h = doc.add_paragraph(); h.style = "Heading 2"; h.add_run(heading)
        if heading == "Videos": h.paragraph_format.space_before = Pt(96)
        doc.add_paragraph(content)


def make_docs(output, config, s, p, short_url, long_url):
    with (ROOT / "outputs/salt_pepper_summary.csv").open() as f: salt = {r["method"]: r for r in csv.DictReader(f)}
    abstract = Document(); set_doc_style(abstract)
    add_abstract(abstract, config, s, p, short_url, long_url)
    abstract.save(output / f"{STEM}.docx")
    doc = Document(); set_doc_style(doc); add_page_number(doc)
    add_abstract(doc, config, s, p, short_url, long_url)
    doc.add_page_break()
    doc.add_heading("Reproducible tutorial", 0)
    doc.add_heading("1. Research question and design", 1)
    doc.add_paragraph("I compare a learned denoiser with two practical baselines: the unchanged noisy image and Gaussian smoothing. A fair paired comparison uses the identical noisy tensor and clean target for all three methods at each level. This is a technology demonstration, not a clinical or production restoration claim.")
    doc.add_heading("2. Data, setup and exact commands", 1)
    doc.add_paragraph(f"Source: CIFAR-10 Python version, https://www.cs.toronto.edu/~kriz/cifar.html. The official archive MD5 is c58f30108f718f92721af3b95e74349a. Training uses {config['train_count']:,} images, validation {config['val_count']:,} from the 50,000-image training split, and testing {config['test_count']:,} from the official 10,000-image test split. {config['split_rule']}. Pixels are converted from uint8 RGB to float32/[0,1]. Labels are unused.")
    doc.add_paragraph("On a machine with Python 3.10, create a virtual environment and install requirements.txt. Download the official CIFAR-10 Python archive into data/, check its MD5, and extract it in data/. Run these commands from the extracted project root. Stop if the checksum fails.")
    for line in ["python3.10 -m venv .venv", ".venv/bin/python -m pip install -r requirements.txt", "mkdir -p data && curl -L -o data/cifar-10-python.tar.gz https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz", "echo 'c58f30108f718f92721af3b95e74349a  data/cifar-10-python.tar.gz' | md5sum -c -", "tar -xzf data/cifar-10-python.tar.gz -C data", f".venv/bin/python experiment.py run --train-count {config['train_count']} --val-count {config['val_count']} --test-count {config['test_count']} --test-offset {config['test_offset']} --epochs {config['epochs']} --batch-size {config['batch_size']} --threads {config['threads']}", ".venv/bin/python generalization.py", ".venv/bin/python verify_results.py", ".venv/bin/python experiment.py demo"]:
        para = doc.add_paragraph(line); para.style = "No Spacing"
        for run in para.runs: run.font.name = "Consolas"; run.font.size = Pt(8)
    doc.add_paragraph(f"Tested here on CPU, {config['threads']} threads, PyTorch {config['torch_version']}, torchvision {config['torchvision_version']}, NumPy {config['numpy_version']} and scikit-image {config['skimage_version']}. End-to-end runtime: {config['total_seconds']:.1f} seconds. The data archive is excluded from the submission; the included sample and weights run offline.")
    doc.add_heading("3. Architecture and learning", 1)
    doc.add_paragraph("Course context: Lecture 13 introduces Gaussian-noise denoising autoencoders (slides 40–42). My HW06 Problem 5 used dropout corruption on grayscale MNIST with a Lab 6 autoencoder. This project implements a separate RGB CIFAR-10 model and evaluation: three Gaussian noise levels, learned skip features, a residual correction, validation-tuned blur, paired held-out metrics and an offline demo. No HW06 model or result is reused here.")
    doc.add_paragraph(f"The encoder shapes are 3×32×32 → 24×32×32 → 48×16×16 → 64×8×8. The decoder upsamples through 48×16×16 and 24×32×32 features to a 3-channel correction. Learned same-resolution skips and an input residual shortcut preserve detail; clipping limits output to [0,1]. There are {config['parameter_count']:,} trainable parameters. One model sees fresh noise at SD 0.05, 0.10 or 0.20 per sample during training. Adam minimizes RGB MSE at learning rate 0.001 for {config['epochs']} epochs, batch size {config['batch_size']}; the lowest fixed-validation MSE checkpoint was epoch {config['best_epoch']}.")
    doc.add_paragraph(f"The smoke test verified that a gradient step changes weights, losses are finite, outputs are in range, and saved weights reload identically. A timed batch and the first epoch informed the CPU budget. In exploratory pilot scoring at SD 0.10, a plain bottleneck reached 21.09 dB versus blur's 24.98 dB (1,000 images); adding an input residual reached 23.53 dB versus blur's 24.99 dB (2,000 images), but still struggled at higher noise. Pilot summaries and settings are archived in outputs/exploratory/. These scored pilot images informed the final architecture, so the final evaluation draws a fresh, disjoint {config['test_count']:,}-image subset beginning at permutation position {config['test_offset']}. This final subset was scored only after the architecture, checkpoint and blur settings were fixed.")
    doc.add_picture(str(ROOT / "outputs/loss.png"), width=Inches(5.8))
    doc.add_paragraph("Figure 1. Training and fixed-validation MSE by epoch; lower is better.", style="Caption")
    doc.add_heading("4. Baseline tuning and metrics", 1)
    selected = "; ".join(f"noise SD {level:.2f} → width {config['selected_blur_sigma'][str(level)]}" for level in (.05, .10, .20))
    doc.add_paragraph(f"The Gaussian blur candidate widths are {', '.join(map(str,config['blur_grid']))} pixels. Validation PSNR selected {selected}. Blur width is distinct from injected noise SD. Blur is given the known test severity for selecting its preset width, whereas the single autoencoder receives no explicit severity label. Both use the exact same noisy tensor.")
    doc.add_paragraph("For each image, RGB MSE averages over channels and pixels. PSNR = −10 log10(MSE), in dB; SSIM is calculated with data_range=1 and the RGB channel axis. Reported PSNR is the mean of per-image PSNR, not PSNR of mean MSE. A manual PSNR calculation was checked against scikit-image. Paired bootstrap intervals resample image IDs 2,000 times within each severity; higher PSNR/SSIM and lower MSE are better.")
    doc.add_page_break()
    doc.add_heading("5. Held-out results", 1)
    table = doc.add_table(rows=1, cols=5); table.style = "Light Shading Accent 1"
    for cell, label in zip(table.rows[0].cells, ["Noise SD", "Method", "MSE", "PSNR dB", "SSIM"]): cell.text = label
    for level in (.05,.10,.20):
        for method in ("noisy","blur","autoencoder"):
            row = s(level,method)
            for cell, value in zip(table.add_row().cells,[f"{level:.2f}",method,f"{float(row['mean_mse']):.4f}",f"{float(row['mean_psnr_db']):.2f}",f"{float(row['mean_ssim']):.3f}"]): cell.text=value
    doc.add_paragraph(f"Each row averages {config['test_count']:,} distinct held-out images. The paired autoencoder-minus-blur PSNR differences are " + "; ".join(f"SD {level:.2f}: {float(p(level)['mean_psnr_gain_vs_blur_db']):+.2f} dB (95% bootstrap {float(p(level)['ci95_low_db']):+.2f}, {float(p(level)['ci95_high_db']):+.2f})" for level in (.05,.10,.20)) + ". Negative values favor blur. Individual-image outcomes are in outputs/per_image_scores.csv.")
    doc.add_picture(str(ROOT / "outputs/performance.png"), width=Inches(5.8))
    doc.add_paragraph("Figure 2. Mean PSNR on the official held-out test subset, by noise severity.", style="Caption")
    doc.add_heading("6. Visual inspection and offline demo", 1)
    doc.add_paragraph("Figure 3 uses the same clean target and corrupted input across columns. At SD 0.10 the typical example is nearest the median autoencoder-versus-blur PSNR difference; the second has the smallest positive gain. Its sample IDs are printed in the figure. At this resolution, denoising can remove texture as well as noise; inspect both sharpness and residual speckle. A metric score alone cannot guarantee preservation of semantically meaningful detail.")
    doc.add_picture(str(ROOT / "outputs/examples.png"), width=Inches(6.2))
    doc.add_paragraph("Figure 3. Fixed held-out images: clean, noisy, Gaussian blur and network output.", style="Caption")
    doc.add_paragraph("Run python experiment.py demo from the extracted ZIP. This loads the best weights and bundled held-out sample, adds fixed Gaussian noise, applies the selected blur and model, checks arrays against outputs/demo_expected.npz, and writes demo.png. It needs neither the full CIFAR-10 dataset nor retraining. The executed notebook repeats this check with visible output.")
    doc.add_heading("7. Separate salt-and-pepper generalization test", 1)
    doc.add_paragraph(f"Only after the Gaussian experiment was fixed, I gave each pixel location in the same held-out subset a 5% probability of becoming black and a 5% probability of becoming white, across all RGB channels. Neither model weights nor blur width were retuned; blur uses the validation-selected Gaussian SD 0.10 width. Mean PSNR was {float(salt['corrupt']['mean_psnr_db']):.2f} dB for the corrupted input, {float(salt['gaussian_blur']['mean_psnr_db']):.2f} dB for blur and {float(salt['autoencoder']['mean_psnr_db']):.2f} dB for the autoencoder (n={config['test_count']:,}). This different-noise result is descriptive and separate from the Gaussian comparison.")
    doc.add_picture(str(ROOT / "outputs/salt_pepper.png"), width=Inches(5.8))
    doc.add_paragraph("Figure 4. Fixed salt-and-pepper corruption; weights and blur were unchanged.", style="Caption")
    doc.add_page_break()
    doc.add_heading("8. What worked, what failed, and limitations", 1)
    doc.add_paragraph(f"The data pipeline, checkpoint reload, fixed noise, paired scoring and offline demo worked. The plain-bottleneck pilot lost detail; a residual pilot still struggled at higher noise. Those findings motivated learned skip features in the final design. The network beat tuned blur on {100*float(p(.10)['autoencoder_win_fraction']):.1f}% of scored Gaussian images at SD 0.10, although the smallest paired difference was only {smallest_gaussian_gain(.10):+.2f} dB. In the separate salt-and-pepper test, blur beat the frozen network, showing that this Gaussian-trained model does not generalize automatically to a different corruption. Further limits are the restricted blur grid, one training seed, synthetic independent Gaussian noise, small image size and subset sampling. Real sensor noise, motion blur and larger images need new training and evaluation. Blur is cheap and deterministic; the network adds training cost and domain dependence.")
    doc.add_heading("9. Independent checks and how to reproduce", 1)
    doc.add_paragraph("After the run, verify_results.py recomputed 45 saved image/method/severity metric rows with scikit-image and checked every summary mean, paired difference, finite score and final/pilot test-ID separation. All checks passed; the record is outputs/verification.json. Separately, the submitted notebook was executed in a fresh local kernel from saved outputs. The ZIP was extracted to a new directory, and its offline demo reproduced the saved arrays within numerical tolerance without the CIFAR archive. The HTML has embedded figures and no notebook error outputs. These checks support the reported run; they do not replace an independent rerun of all 25 training epochs on another machine.")
    doc.add_paragraph("To reproduce the full training experiment, use the exact setup and command in Section 2. To reproduce the lightweight demonstration, extract the ZIP, install requirements.txt in Python 3.10, and run python experiment.py demo. To audit the saved final metrics against the full CIFAR archive, extract the official data under data/ and run python verify_results.py. The project records its seed, split rule, chosen blur widths, checkpoint epoch, library versions and elapsed time in outputs/config.json.")
    doc.add_heading("10. Attribution, references and video links", 1)
    doc.add_paragraph("Project implementation and analysis were developed with AI assistance (OpenAI Codex) under student review. Code is original to this project; no online denoising notebook was copied. Course context: Djordjevic, Lecture 13, 'Image Generation Models,' slides 40–42; Archer, HW06, Problem 5. Dataset: Krizhevsky, A. (2009), 'Learning Multiple Layers of Features from Tiny Images,' https://cave.cs.toronto.edu/kriz/learning-features-2009-TR.pdf; CIFAR-10 download, https://www.cs.toronto.edu/~kriz/cifar.html. Methods: PyTorch/torchvision API documentation, https://pytorch.org/docs/; Wang et al., 2004, 'Image quality assessment: from error visibility to structural similarity,' IEEE Transactions on Image Processing; scikit-image metrics documentation, https://scikit-image.org/docs/stable/api/skimage.metrics.html.")
    doc.add_paragraph(f"2-minute video: {short_url}\n15-minute video: {long_url}")
    doc.save(output / f"{STEM}_report.docx")


def add_text(slide, text, left, top, width, height, size=20, bold=False, color=(20,45,69), align=None):
    box = slide.shapes.add_textbox(PInches(left), PInches(top), PInches(width), PInches(height))
    tf = box.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = text
    if align: p.alignment = align
    for run in p.runs:
        run.font.name = "Aptos"; run.font.size = PPt(size); run.font.bold = bold; run.font.color.rgb = PPTColor(*color)
    return box


def make_slides(output, config, s, p, short_url, long_url):
    with (ROOT / "outputs/salt_pepper_summary.csv").open() as f: salt = {r["method"]: r for r in csv.DictReader(f)}
    # The original template is local. A fresh clone has the already formatted title in submission/.
    template = next((f for f in (ROOT / "FinalProject_PPT_Template_e89.pptx",
                                 ROOT / "sources" / "FinalProject_PPT_Template_e89.pptx",
                                 ROOT / "submission" / f"{STEM}.pptx") if f.is_file()), None)
    if template is None:
        raise FileNotFoundError("Provide the course PowerPoint template or the committed presentation.")
    prs = Presentation(str(template))
    # Preserve the title slide and rebuild the remaining slides from the saved data.
    for sid in list(prs.slides._sldIdLst)[1:]:
        prs.part.drop_rel(sid.rId); prs.slides._sldIdLst.remove(sid)
    first = prs.slides[0]
    for shape in first.shapes:
        if not shape.has_text_frame: continue
        for para in shape.text_frame.paragraphs:
            for run in para.runs:
                if run.text == " Your ":
                    run.text = " " + TITLE
                    run.font.size = PPt(25)
                elif run.text == "Topic Name":
                    run.text = ""
                else:
                    run.text = run.text.replace("Your Last Name, Your First Name", "Archer, Denali").replace("@Your Name", "Denali Archer")
    blank = prs.slide_layouts[6]
    W, H = prs.slide_width / 914400, prs.slide_height / 914400
    def slide(title, subtitle=""):
        sl = prs.slides.add_slide(blank)
        sl.background.fill.solid(); sl.background.fill.fore_color.rgb = PPTColor(255,255,255)
        add_text(sl,title,.55,.35,W-1.1,.55,28,True)
        if subtitle: add_text(sl,subtitle,.57,.95,W-1.14,.5,14,False,(80,93,105))
        add_text(sl,f"CSCI E-89  ·  Denali Archer                                      {len(prs.slides)}",.55,H-.38,W-1.1,.24,9,False,(100,110,120))
        return sl
    def bullets(sl, items, top=1.6, size=21):
        y=top
        for item in items:
            add_text(sl,"•  "+item,.85,y,W-1.7,.65,size,False)
            y+=.77
    def pic(sl,path,left,top,width): sl.shapes.add_picture(str(path),PInches(left),PInches(top),width=PInches(width))
    sl=slide("The question","Can a compact neural denoiser beat Gaussian blur?")
    bullets(sl,["Same noisy CIFAR-10 images for every method", "Three Gaussian noise levels: 0.05, 0.10, 0.20", "One learned model; blur tuned only on validation data"])
    sl=slide("Data and split","Public 32×32 RGB CIFAR-10 images")
    bullets(sl,[f"{config['train_count']:,} train · {config['val_count']:,} validation · {config['test_count']:,} official test", "Seeded, disjoint subsets; labels unused", "Pixel scale [0, 1]; clean images are the targets"])
    sl=slide("Fair comparison","One fixed corruption per held-out image and severity")
    bullets(sl,["Noisy input: do nothing", "Gaussian blur: tuned width by validation PSNR", "Autoencoder: trained on fresh noise across all levels", "Final test subset was held out from model and blur selection"],size=19)
    sl=slide("Residual autoencoder",f"{config['parameter_count']:,} trainable parameters")
    bullets(sl,["Encoder: 3×32×32 → 24×32×32 → 48×16×16", "Spatial bottleneck: 64×8×8", "Decoder predicts a 3-channel correction", "Skip features and noisy-image shortcut preserve detail"],size=19)
    sl=slide("Training","Adam + RGB mean squared error")
    pic(sl, ROOT/"outputs/loss.png", 1.3,1.45,min(W-2.6,7.6))
    add_text(sl,f"Best validation checkpoint: epoch {config['best_epoch']} of {config['epochs']}",.8,H-1.05,W-1.6,.4,17)
    sl=slide("Gaussian blur is tuned","Kernel width is separate from noise standard deviation")
    bullets(sl,["Candidate widths: "+", ".join(map(str,config['blur_grid'])),"Chosen on validation PSNR: "+" · ".join(f"noise {lv:.2f} → blur {config['selected_blur_sigma'][str(lv)]}" for lv in (.05,.1,.2)),"Blur knows the evaluation severity; the model does not receive a severity label"],size=18)
    sl=slide("Held-out results","Mean PSNR (dB; higher is better)")
    headers=["Noise SD","Noisy","Blur","Autoencoder","AE − blur"]
    xs=[.55,1.9,3.35,4.9,7.35]
    for x,h in zip(xs,headers): add_text(sl,h,x,1.7,2,.45,18,True)
    for i,lv in enumerate((.05,.10,.20)):
        vals=[f"{lv:.2f}",f"{float(s(lv,'noisy')['mean_psnr_db']):.2f}",f"{float(s(lv,'blur')['mean_psnr_db']):.2f}",f"{float(s(lv,'autoencoder')['mean_psnr_db']):.2f}",f"{float(p(lv)['mean_psnr_gain_vs_blur_db']):+.2f}"]
        for x,v in zip(xs,vals): add_text(sl,v,x,2.35+i*.75,2,.5,20)
    add_text(sl,f"n = {config['test_count']:,} held-out images per severity; paired differences",.7,5.4,W-1.4,.5,16,False,(80,93,105))
    sl=slide("Performance changes with noise","The same three methods at each severity")
    pic(sl,ROOT/"outputs/performance.png",1.1,1.4,min(W-2.2,8.2))
    sl=slide("Look at the images","Typical and weakest autoencoder-minus-blur gain at SD 0.10")
    pic(sl,ROOT/"outputs/examples.png",.45,1.5,min(W-.9,10.8))
    sl=slide("What metrics miss","A better number can still mean softened texture")
    bullets(sl,["PSNR and SSIM compare pixels and local structure", "Look for remaining speckle and lost edges", f"Smallest paired difference at SD 0.10: {smallest_gaussian_gain(.10):+.2f} dB", "Blur wins on the separate salt-and-pepper test"],size=19)
    sl=slide("Offline working demo","No dataset download or retraining required")
    pic(sl,ROOT/"outputs/demo.png",.7,1.65,min(W-1.4,8.6))
    add_text(sl,"Weights + one sample → fixed noise → four aligned images → saved-output check",.7,5.15,W-1.4,.7,17)
    sl=slide("What I learned","A working baseline matters")
    bullets(sl,["Plain and residual pilots exposed detail-loss failures", "Final model adds learned skip features and more training", "Final test images were unseen in pilot scoring", "Limits: synthetic noise, small images, one seed"],size=18)
    sl=slide("Takeaway and next steps","Use the measured trade-off, not a blanket claim")
    bullets(sl,["The notebook and HTML expose all results and failure cases", "For real photos: test sensor noise and larger images", "CIFAR-10: cs.toronto.edu/~kriz/cifar.html"],size=18)
    sl=slide("A different corruption","Separate salt-and-pepper generalization test; no retraining")
    pic(sl,ROOT/"outputs/salt_pepper.png",.8,1.5,min(W-1.6,8.4))
    add_text(sl,"Mean PSNR:  " + "   ·   ".join(f"{name} {float(salt[key]['mean_psnr_db']):.2f} dB" for name,key in (("Input","corrupt"),("Blur","gaussian_blur"),("Network","autoencoder"))),.65,5.25,W-1.3,.75,15)
    sl=slide("Presentation videos")
    add_text(sl,"2-minute presentation",.9,1.8,W-1.8,.45,21,True)
    add_text(sl,short_url,.9,2.35,W-1.8,.8,18)
    add_text(sl,"15-minute walkthrough",.9,3.55,W-1.8,.45,21,True)
    add_text(sl,long_url,.9,4.1,W-1.8,.8,18)
    add_text(sl,"Project code developed with AI assistance; reviewed and presented by Denali Archer.",.9,5.5,W-1.8,.55,12,False,(95,105,115))
    prs.save(output/f"{STEM}.pptx")
    return len(prs.slides)


def make_prep(config, s, p):
    prep=ROOT/"presentation"; prep.mkdir(exist_ok=True)
    a,b,n=(s(.1,m) for m in ("autoencoder","blur","noisy"))
    gain=float(p(.1)["mean_psnr_gain_vs_blur_db"])
    (prep/"short_narration.md").write_text(f"""# Two-minute core narration (record this version)

**0:00–0:15 · slides 1–2.** I’m Denali Archer. My question is whether a compact neural network can restore noisy images better than leaving them noisy or using Gaussian blur.

**0:15–0:35 · slide 3.** I used public CIFAR-10 pictures, 32 by 32 pixels. I trained on {config['train_count']:,} images, selected on {config['val_count']:,} validation images, and held out {config['test_count']:,} official test images. Each method got the exact same corrupted input.

**0:35–0:55 · slide 5.** The model is a small convolutional autoencoder. It compresses spatial features to an 8-by-8 bottleneck, predicts a correction, and keeps a shortcut to preserve detail. I trained one model across three noise levels and retained the best validation checkpoint.

**0:55–1:20 · slides 8–9.** I tuned blur only on validation images. At noise 0.10, the test PSNRs were {float(n['mean_psnr_db']):.2f} for the noisy input, {float(b['mean_psnr_db']):.2f} for blur and {float(a['mean_psnr_db']):.2f} decibels for the network. The paired network-minus-blur difference was {gain:+.2f} decibels. Higher is better.

**1:20–1:45 · slides 10 and 12.** Here are the same held-out images side by side, including the smallest Gaussian gain. The offline demo reloads the weights and produces these comparisons without retraining. Look for both residual speckle and blurred detail.

**1:45–2:00 · slides 14 and 16.** The network wins on the Gaussian test, while blur wins on the separate salt-and-pepper test. These are tiny images with synthetic noise, so real-camera use needs more testing. Thank you.

## Optional extension to three minutes (only if the presentation slot permits)

**2:00–3:00 · slides 8–15.** Explain that PSNR is computed per image and averaged; SSIM uses RGB channels and data range one. Point out the smallest positive gain selected by paired PSNR, describe how the initial plain-bottleneck pilot lost detail, then show the separate salt-and-pepper failure and its limits.
""")
    (prep/"long_walkthrough.md").write_text(f"""# 15-minute walkthrough and speaking script

Keep the executed notebook open beside the slides. Cell numbers below are 1-based, including Markdown cells. Use the saved outputs during recording; a full 25-epoch retraining would take too long for the video. The ZIP demo is the live working-code segment.

## 0:00–1:00 · slides 1–2 · notebook cell 1

“I'm Denali Archer. My question is whether a small learned denoiser can do better than two simple choices: keep the noisy image or smooth it with Gaussian blur. The use case is restoring low-resolution photographs corrupted by synthetic noise. This is a measured technology demo, not a claim about camera pipelines.” Show the three methods on the question slide, then point to the title in cell 1.

## 1:00–2:30 · slides 3–4 · cells 2–5

“I used the public CIFAR-10 RGB images. Each is only 32 by 32 pixels, so the problem is manageable on a CPU but fine texture is hard to recover. The train, validation and final test counts are {config['train_count']:,}, {config['val_count']:,} and {config['test_count']:,}. A fixed seed defines their indices. Every method receives the *same* corrupted pixels and clean target. Training gets fresh Gaussian noise; validation and test get fixed noise at standard deviations 0.05, 0.10 and 0.20.” Show the printed config in cell 3 and split rule in cell 5. Clarify that earlier exploratory models used other official-test images; the final subset is disjoint.

## 2:30–4:00 · slide 5 · cells 6–7

“The encoder turns a 3 by 32 by 32 image into 24 full-resolution features, then 48 at 16 by 16 and 64 at 8 by 8. The decoder upsamples again and predicts a three-channel correction. Learned skip features pass detail across the bottleneck, and the input shortcut makes the network learn a correction instead of the whole image from scratch. The output is clipped to the valid pixel range.” Show the model printout and parameter count in cell 7. Mention that Lecture 13 and HW06 introduced denoising autoencoders, but this is a separate RGB architecture and experiment.

## 4:00–5:30 · slide 6 · cell 8

“I minimized mean squared RGB error with Adam. The smoke test checked that an optimization step really changes weights and that weights save and reload. The curve shows each training epoch and fixed-validation error. I selected the lowest-validation-error checkpoint, epoch {config['best_epoch']} of {config['epochs']}, before final testing. Training ran locally on CPU; the total measured run was {config['total_seconds']/60:.1f} minutes.” Point out the two lines in cell 8 and avoid claiming the last epoch was necessarily best.

## 5:30–7:00 · slide 7 · cells 9–10

“Gaussian blur is a strong baseline, so I did not pick a weak arbitrary setting. I tried widths 0.4, 0.7, 1.0 and 1.3 pixels, then chose the highest validation PSNR separately for each noise severity. Blur width is a smoothing-kernel parameter, distinct from the standard deviation of the injected noise. Blur is told which severity it is evaluating, while the single network is not given a severity label.” Show the selected widths in cell 10. Explain that final test images did not select widths or weights.

## 7:00–9:00 · slides 8–9 · cells 11–13

“For each held-out image I calculated MSE, PSNR and SSIM. Lower MSE and higher PSNR or SSIM are better. I average *per-image* PSNR, then compare model and blur on paired image IDs. At noise 0.10, mean PSNR is {float(n['mean_psnr_db']):.2f} dB for the noisy input, {float(b['mean_psnr_db']):.2f} for blur and {float(a['mean_psnr_db']):.2f} for the network. The paired network-minus-blur result is {gain:+.2f} dB. The interval in cell 12 resamples image IDs; it describes uncertainty in this subset, not every possible photograph.” Show the full table and then the performance curve. State plainly where blur wins if any row has a negative difference.

## 9:00–11:00 · slides 10–11 · cells 14–15

“These rows use exactly the same clean image and noisy input across methods. The first row is near the median model-minus-blur score at noise 0.10. The second has the smallest network gain, {smallest_gaussian_gain(.10):+.2f} dB; even that gain is positive. The sample IDs are printed on the figure. Notice that blur removes speckle but can soften edges. A good numerical score does not prove the original fine detail was recovered.” Zoom into one row if screen recording makes 32-pixel images hard to see.

## 11:00–12:30 · slide 12 · cells 18–19

Run `python experiment.py demo` in the extracted ZIP folder, or execute cell 19 in the notebook. “This loads the compact saved weights and one bundled held-out sample. It adds fixed noise, runs blur and the network, displays the four aligned images, and checks them against the saved experiment within numerical tolerance. The full CIFAR archive and retraining are not needed for this demo.” Show the success message and figure. If the command is slow to start during a recording, the already executed notebook output is the verified fallback.

## 12:30–14:00 · slides 13–15 · cells 16–17 and 20

“The first plain bottleneck lost detail; an input residual helped low noise but was still behind tuned blur at medium and high noise in exploratory scoring. I added learned skip features and evaluated the final design on a disjoint test subset. As a separate check, I applied 10 percent salt-and-pepper corruption without retraining or retuning; its results are on slide 15 and cell 17. That test is descriptive, not interchangeable with Gaussian noise. Limits include synthetic corruption, small images, one seed and one baseline grid. Real photos need their own evaluation.”

## 14:00–15:00 · slides 14 and 16 · cell 20

“My conclusion is the measured trade-off on these images, including any severity where simple blur wins. The notebook, HTML and ZIP give the figures, per-image scores, code and an offline demo so someone else can inspect the result. The last slide holds both public video links. Thank you.” End early enough to avoid running over 15 minutes, and be ready to answer the questions in `qa_practice.md`.
""")
    (prep/"qa_practice.md").write_text(f"""# One-minute Q&A practice

**Why a bottleneck?** The 8×8 latent aggregates spatial context. The residual shortcut keeps fine input detail; the decoder learns a correction.

**How is noise defined?** Independent zero-mean Gaussian values at SD 0.05, 0.10 or 0.20 on [0,1], then clipped. New noise each training batch; fixed noise for validation and test.

**Any leakage?** Training and validation are disjoint seeded subsets of the official training split. Earlier pilot models were scored on the first 2,000 selected official-test images and informed the architecture. The final test uses a disjoint 2,000-image subset, untouched until the final checkpoint and blur choices were frozen.

**Why blur?** It is a cheap, strong classical baseline. Width is tuned using validation PSNR, separately from noise SD.

**What do the metrics mean?** MSE lower is better; PSNR and SSIM higher are better. PSNR is computed per image before averaging.

**Did the network always win?** At SD 0.10 the network beat blur on {100*float(p(.1)['autoencoder_win_fraction']):.1f}% of held-out images; its mean paired difference was {float(p(.1)['mean_psnr_gain_vs_blur_db']):+.2f} dB. The selected weakest result is in the notebook.

**Can it denoise real photos?** The experiment does not establish that. Camera noise and resolution differ from synthetic CIFAR-10 corruption.

**How does this differ from HW06?** HW06 Problem 5 used dropout on grayscale MNIST and a Lab 6 autoencoder. This final project uses a new RGB CIFAR-10 model, fresh Gaussian noise at three levels, tuned blur and paired held-out metrics. No HW06 weights or results are reused.
""")
    (prep/"submission_checklist.md").write_text("""# Personal finish and upload checklist

1. Review the report, slides, notebook and measured claims; rehearse the offline demo and Q&A.
2. Record a public 2-minute short video and a public 15-minute walkthrough. Confirm both YouTube links open without signing in.
3. From the project root, run `MPLCONFIGDIR=.mplconfig .venv/bin/python build_submission.py --short-url ACTUAL_SHORT_URL --long-url ACTUAL_LONG_URL`. This updates the six Canvas files and ZIP without retraining.
4. Run `MPLCONFIGDIR=.mplconfig .venv/bin/python verify_package.py --short-url ACTUAL_SHORT_URL --long-url ACTUAL_LONG_URL` and check that the abstract remains one page after the longer links are inserted.
5. Upload all six files in `submission/` separately to Canvas. The ZIP is an additional upload, not a substitute for the notebook, HTML, abstract, report or slides.
6. Attend the live online presentation and be ready for a one-minute Q&A.

The written requirements state Wednesday 16 December 2026 at 6:00 p.m. EST; the Canvas screenshot says available until 19 December. Treat the earlier stated due time as the working deadline unless Canvas explicitly confirms otherwise. This checklist is private preparation material and is excluded from the ZIP.
""")


def make_readme(config, short_url, long_url):
    readme = f"""# Image Denoising — Denali Archer

CSCI E-89 Topic 72. The project compares a residual convolutional autoencoder, validation-tuned Gaussian blur, and untouched noisy input on CIFAR-10. The submitted notebook is executed from saved outputs; `experiment.py` reproduces training.

## Offline demo from the ZIP (no CIFAR-10 required)

Create a Python 3.10 environment, install `requirements.txt`, and run `python experiment.py demo` in the extracted project directory. This loads `outputs/best_weights.pt` and `samples/clean_sample.npy`, checks all methods against `outputs/demo_expected.npz`, and writes `demo.png`. No paths need editing.

## Full experiment

Download the official CIFAR-10 Python archive from https://www.cs.toronto.edu/~kriz/cifar.html into `data/cifar-10-python.tar.gz` and extract it there. Verify MD5 `c58f30108f718f92721af3b95e74349a`.

Run: `python experiment.py run --train-count {config['train_count']} --val-count {config['val_count']} --test-count {config['test_count']} --test-offset {config['test_offset']} --epochs {config['epochs']} --batch-size {config['batch_size']} --threads {config['threads']}`.

To regenerate the separate salt-and-pepper experiment after training, run `python generalization.py`. Both models use the same held-out subset. The network weights and blur setting stay fixed.

The `data/` directory is deliberately excluded from the ZIP. Config, history, summary, paired intervals, per-image scores, weights, sample and figures are included. Exploratory pilot summaries and settings are under `outputs/exploratory/`; those first 2,000 selected official-test images are disjoint from the final held-out 2,000. Python, PyTorch, torchvision and Jupyter are used. Tested environment details are in `outputs/config.json`. The code was developed with AI assistance (OpenAI Codex) under student review.

With the full CIFAR-10 archive extracted, `python verify_results.py` independently recomputes selected saved metrics and checks split separation. Its verified result is saved in `outputs/verification.json`.

## Video links

- Short presentation — {short_url}
- Full walkthrough — {long_url}
"""
    if "[" in short_url or "[" in long_url:
        readme += ("\nThe package is a draft until both video links are replaced. "
                   "To update them without retraining, run `python build_submission.py "
                   "--short-url ACTUAL_SHORT_URL --long-url ACTUAL_LONG_URL` "
                   "from the project root.\n")
    return readme


def package(output, readme):
    archive=output/f"{STEM}.zip"
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in ("experiment.py","generalization.py","verify_results.py","requirements.txt"):
            z.write(ROOT/name,name)
        z.writestr("README.md", readme)
        for sub in ("samples","outputs"):
            for path in sorted((ROOT/sub).rglob("*")):
                if path.is_file(): z.write(path,path.relative_to(ROOT))
        for path in sorted(output.glob(f"{STEM}.*")):
            if path.suffix != ".zip": z.write(path,path.name)
        path=output/f"{STEM}_report.docx"; z.write(path,path.name)
    assert archive.stat().st_size < 20_000_000, archive.stat().st_size
    return archive


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--short-url",default="[SHORT_YOUTUBE_URL]")
    ap.add_argument("--long-url",default="[LONG_YOUTUBE_URL]")
    ap.add_argument("--output-dir",default="submission")
    args=ap.parse_args()
    output=Path(args.output_dir).resolve(); output.mkdir(parents=True,exist_ok=True)
    config,s,p=read_results()
    readme = make_readme(config, args.short_url, args.long_url)
    if output == (ROOT / "submission").resolve():
        (ROOT / "README.md").write_text(readme)
        # Keep private rehearsal notes, which may have been edited since the first build.
        if not (ROOT / "presentation").exists():
            make_prep(config,s,p)
    build_notebook(ROOT,output,args.short_url,args.long_url)
    make_docs(output,config,s,p,args.short_url,args.long_url)
    count=make_slides(output,config,s,p,args.short_url,args.long_url)
    archive=package(output, readme)
    print("Built",count,"slides; ZIP",archive,archive.stat().st_size,"bytes")
    if "[" in args.short_url or "[" in args.long_url:
        print("PENDING: replace both YouTube URL placeholders before submission.")


if __name__=="__main__": main()
