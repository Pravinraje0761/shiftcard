# shiftcard

**A one-command report card for how your medical image classifier holds up when the hospital, camera or scanner changes.**

[![CI](https://github.com/Pravinraje0761/shiftcard/actions/workflows/ci.yml/badge.svg)](https://github.com/Pravinraje0761/shiftcard/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Pravinraje0761/shiftcard/blob/main/examples/quickstart.ipynb)

Your model scores 0.96 on its test set. Then it meets images from a different site: a darker
camera, another white balance, heavier compression. shiftcard tells you **which of those changes
break it, how badly, and whether its confidence still means anything**, before a reviewer or a
hospital finds out.

![shiftcard report card](docs/report_card.png)

## Quickstart

```bash
pip install git+https://github.com/Pravinraje0761/shiftcard
python -m shiftcard demo          # writes shiftcard_demo.html
```

Or try it in the browser with the [Colab notebook](https://colab.research.google.com/github/Pravinraje0761/shiftcard/blob/main/examples/quickstart.ipynb).

With your own model, all you need is a function from images to probabilities:

```python
from shiftcard import stress_test

report = stress_test(predict, test_images, test_labels, class_names=["benign", "malignant"])
print(report)                     # text summary
report.save_html("report.html")   # the report card
```

- `predict` takes a float32 batch shaped `(B, H, W, C)` with values in `[0, 1]` and returns
  `(B, num_classes)` probabilities or logits. Resize and normalise inside it.
- `test_images` can be uint8 or float, grayscale or RGB.

PyTorch:

```python
from shiftcard.adapters import torch_predictor

predict = torch_predictor(model, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), size=(224, 224))
report = stress_test(predict, images, labels)
```

## What it tests

Ten shifts, each at five severities, chosen because they differ between real sites and devices:

| Shift | What it stands for |
|---|---|
| `gaussian_noise` | Sensor noise: low dose, small sensors, poor light |
| `gaussian_blur` | Defocus, motion or a softer lens |
| `underexposure` | Darker acquisition |
| `low_contrast` | Washed-out images |
| `gamma` | A different scanner or display tone curve |
| `color_cast` | A camera with a different white balance (RGB only) |
| `gray_world` | Gray-world colour normalisation, a common preprocessing step (RGB only) |
| `jpeg` | Compression in PACS exports, telehealth or messaging apps |
| `low_resolution` | A lower-resolution device or a downsampled export |
| `zoom_crop` | A different field of view |

## What it measures

- **Macro-F1, balanced accuracy and accuracy** under every shift and severity.
- **Calibration (ECE)**: does the model's confidence still match how often it is right?
- **Abstention**: shiftcard finds the confidence threshold that keeps clean error at your
  target (default 5%), then shows what that same threshold does under shift. If coverage stays
  high while error climbs, the model is *confidently wrong*, and "refer uncertain cases to a
  human" will not save you.
- **AURC**, the area under the risk-coverage curve.

In the demo, a lesion classifier with 0.96 macro-F1 keeps answering 100% of cases under a
darker camera, and is wrong on 48% of them.

## Why this exists

Medical imaging models often lose much of their performance at hospitals they were not trained
on, and the causes are frequently mundane: colour, exposure, compression, a preprocessing step.
This came out of my research on exactly that. In one project, a single gray-world white-balance
step dragged a segmentation-guided polyp classifier down to 0.41 F1, while a plain classifier
on the same images scored 0.97 ([code](https://github.com/Pravinraje0761/POLYP-DETECTION)). shiftcard makes that kind of check
something you can run in a minute instead of a week.

## Limits

- Synthetic shifts approximate real site differences; they do not replace validation on data
  from a new site.
- It tests classifiers. Segmentation and detection are on the roadmap.
- Not a clinical validation tool.

## Roadmap

- [ ] Segmentation and detection metrics (Dice, IoU)
- [ ] Modality-specific shifts: MRI bias field, CT noise and windowing, ultrasound speckle
- [ ] Compare two models in one report card
- [ ] PyPI release
- [ ] Command-line runner for saved models and image folders

Contributions and new shifts are welcome; please open an issue first.

## Development

```bash
pip install -e ".[dev]"
pytest
```

## Citing

If shiftcard helps your work, please cite it using [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button).

## License

MIT
