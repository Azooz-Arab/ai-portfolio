# Reading Saudi license plates under distortion

University of Jeddah, CCAI 433. Team members were Saeed, Abdulaziz, Ghassan and Mohannad. My work covered YOLOv8n detection, OCR, a character CNN, distortion testing and hybrid routing.

We compared one clean condition with 17 distortions at two severity levels. The hybrid simulation kept a local CNN reading when confidence and plate syntax checks passed. Otherwise it used the stored Gemini reading.

| Strategy | Exact plate accuracy | Requests relative to always using Gemini |
| --- | ---: | ---: |
| Local CNN | 23.26% | 0% |
| Hybrid at 0.97 | 66.16% | 69.49% |
| Gemini | 67.98% | 100% |

See [threshold sweep](hybrid_cv_llm_sim.csv). These 331 matched images include repeated versions of the same plates. The result estimates request volume on this sample, not production costs.

## Local evaluation

Use a virtual environment. Install dependencies with `pip install -r requirements.txt`. Run `python src/metrics.py` for a small offline check. For training, obtain authorized images and matching Pascal VOC XML files from the Kaggle dataset `aamirhasankhan/ksa-license-plates-labled`. Use `data/raw/train` and `data/raw/test`. Supply a verified `data/ground_truth.csv` with columns `Image,Split,Ground Truth,Review Status`. Original labels are withheld for privacy.

```sh
python src/generate_distorted.py
python src/train_yolo.py
python src/train_recognizers.py
python src/run_cv_eval.py --models classical deep_cv deep_cnn
```

The optional LLM evaluation sends images to an external provider and can incur charges. Use only authorized data and local credentials. Full analysis needs matching LLM outputs.
