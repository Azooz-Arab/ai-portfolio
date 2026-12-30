"""Train Mohannad's HOG+SVM / SIFT+SVM and Abdulaziz's Custom CNN on real train plate chars."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

import dataset_utils
import metrics
import recognition


def evaluate_on_gt_crops(name, recognizer, gt_df):
    preds, truths, confs = [], [], []
    t0 = time.perf_counter()
    for _, row in gt_df.iterrows():
        boxes = dataset_utils.load_xml_boxes(row["xml_path"])
        if not boxes:
            continue
        img = cv2.imread(row["image_path"])
        if img is None:
            continue
        x, y, w, h = boxes[0]
        plate = img[y:y + h, x:x + w]
        pred, conf = recognizer(plate)
        preds.append(pred)
        truths.append(row["plate_text"])
        confs.append(conf)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(preds))
    epa = metrics.exact_plate_accuracy(preds, truths)
    mcer = metrics.mean_cer(preds, truths)
    print(
        f"{name:18s} | n={len(preds):2d} | EPA={epa*100:5.1f}% | "
        f"CER={mcer:.4f} | mean_conf={np.mean(confs):.2f} | {dt_ms:.1f} ms/plate"
    )
    return {"name": name, "n": len(preds), "epa": epa, "cer": mcer, "ms": dt_ms}


def main():
    imgs, lbls, stats = recognition.extract_real_char_dataset(
        split="train", augment_copies=4, min_per_char=40, seed=42
    )
    print("Extracted real train character dataset:", stats)

    # 85/15 stratified internal validation split on train characters (test plates never touched)
    X_tr, X_val, y_tr, y_val = train_test_split(
        imgs, lbls, test_size=0.15, stratify=lbls, random_state=42
    )

    # 1. HOG + SVM (validation then refit on all train chars)
    hog_val = recognition.HogSvmRecognizer()
    hog_val.fit(X_tr, y_tr)
    hog_acc = float(np.mean(hog_val.clf.predict([recognition.hog_features(c) for c in X_val]) == np.array(y_val)))

    hog_full = recognition.HogSvmRecognizer()
    hog_full.fit(imgs, lbls)
    hog_full.save("models/hog_svm.joblib")

    # 2. SIFT + BoVW + SVM
    sift_val = recognition.SiftSvmRecognizer(n_clusters=48)
    sift_val.fit(X_tr, y_tr)
    X_val_sift = np.array([sift_val._bovw_hist(recognition._dense_sift_descriptors(c)) for c in X_val])
    sift_acc = float(np.mean(sift_val.clf.predict(X_val_sift) == np.array(y_val)))

    sift_full = recognition.SiftSvmRecognizer(n_clusters=48)
    sift_full.fit(imgs, lbls)
    sift_full.save("models/sift_svm.joblib")

    # 3. Custom PyTorch CNN (Abdulaziz)
    cnn_val = recognition.CustomCnnRecognizer()
    cnn_val.fit(X_tr, y_tr, epochs=35, batch_size=64, seed=42)
    val_preds, _ = cnn_val.predict_chars(X_val)
    cnn_acc = float(np.mean(np.array(val_preds) == np.array(y_val)))

    cnn_full = recognition.CustomCnnRecognizer()
    cnn_full.fit(imgs, lbls, epochs=40, batch_size=64, seed=42)
    cnn_full.save("models/custom_cnn.pt")

    print(
        f"Char val accuracy (train split) -> "
        f"HOG+SVM: {hog_acc*100:.1f}% | SIFT+SVM: {sift_acc*100:.1f}% | Custom CNN: {cnn_acc*100:.1f}%"
    )
    print("Saved models -> models/hog_svm.joblib, models/sift_svm.joblib, models/custom_cnn.pt")

    # Evaluate on held-out verified test GT plate crops (oracle detection)
    gt_test = dataset_utils.load_ground_truth(split="test", verified_only=True)
    print("\n--- Clean Test GT-Crop Recognition Benchmark ---")
    evaluate_on_gt_crops("HOG+SVM", hog_full, gt_test)
    evaluate_on_gt_crops("SIFT+SVM", sift_full, gt_test)
    evaluate_on_gt_crops("Custom CNN", cnn_full, gt_test)
    try:
        easyocr_rec = recognition.EasyOCRRecognizer()
        evaluate_on_gt_crops("EasyOCR (tuned)", easyocr_rec, gt_test)
    except Exception as e:
        print(f"EasyOCR skipped: {e}")


if __name__ == "__main__":
    main()
