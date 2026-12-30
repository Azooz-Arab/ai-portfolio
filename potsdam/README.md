# Super-resolution and semantic segmentation

My contribution was the convolutional autoencoder. It reconstructs 4× aerial images and predicts six semantic classes. The second notebook shows the team pipeline, which uses reconstruction error to route images to ESPCN, SRResNet or a blend before DeepLabV3 segmentation.

| Recorded validation run | PSNR (dB) | SSIM | Mean IoU |
| --- | ---: | ---: | ---: |
| Autoencoder, 50 epochs | 28.34 | 0.7543 | 0.3035 |
| Routed system | 26.28 | 0.7202 | 0.5707 |

The autoencoder scored higher on reconstruction. The routed system scored higher on segmentation. Both were evaluated on 480 validation patches, with 1,680 training and 240 reserved test patches. These are recorded notebook results.

Install with `pip install -r requirements.txt` and launch Jupyter from this directory. Provide licensed ISPRS Potsdam patches as `patches/images/Image_1.png` and matching `patches/labels/Label_1.png`, continuing by index. Run 01 in order to train the autoencoder. A CUDA GPU is recommended.

Notebook 02 additionally needs trusted team checkpoints named `autoencoder_best.pth`, `best_espcn_potsdam.pth` and `best_model_potsdam.pth.zip`. Adjust the configuration cell if needed. No weights are distributed. Outputs have been cleared and pairing now skips unmatched images together with their missing labels.
