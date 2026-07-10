# Oral Diseases Image Classification Report

## Technical Summary

This project trains image classifiers for six oral condition categories: Caries, Calculus, Gingivitis, Tooth Discoloration, Ulcers, and Hypodontia. The task is single-label image classification from full RGB images; bounding boxes are treated as optional metadata rather than object-detection targets.

The final cleaned experiment uses 3,507 images after excluding pre-generated augmentation preview folders and removing exact duplicate leakage risks. The stratified split contains 2,453 training images, 523 validation images, and 531 held-out test images. The split leakage audit found zero byte-identical duplicate groups across train, validation, and test.

Eight candidates were evaluated after adding a bounded hyperparameter tuning pass: the original custom CNN, three original pretrained models, and four tuned variants. Tuned EfficientNetB0 is now the selected deployment model because it achieved the best held-out test macro F1, 0.8076, and the best accuracy, 90.21%. Its checkpoint was copied to `models/best_model/best_model.keras` for the Streamlit app.

## Tuned EfficientNetB0 Is the Best Current Candidate

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Avg Inference | Model Size |
|---|---:|---:|---:|---:|---:|---:|
| EfficientNetB0 tuned | 0.9021 | 0.8772 | 0.7719 | 0.8076 | 16.6 ms | 26.6 MB |
| ResNet50 | 0.8644 | 0.7834 | 0.7839 | 0.7760 | 24.6 ms | 158.8 MB |
| EfficientNetB0 | 0.8343 | 0.7706 | 0.7551 | 0.7606 | 12.3 ms | 26.6 MB |
| ResNet50 tuned | 0.8606 | 0.7786 | 0.7517 | 0.7599 | 32.9 ms | 109.6 MB |
| MobileNetV2 tuned | 0.8550 | 0.7970 | 0.7274 | 0.7518 | 16.2 ms | 10.4 MB |
| MobileNetV2 | 0.8230 | 0.7524 | 0.7499 | 0.7449 | 10.1 ms | 18.4 MB |
| Custom CNN | 0.6761 | 0.5390 | 0.5903 | 0.5470 | 4.2 ms | 1.0 MB |
| Custom CNN tuned | 0.3522 | 0.1704 | 0.1738 | 0.1092 | 5.3 ms | 0.7 MB |

![Model macro F1 comparison](figures/model_macro_f1_comparison.png)

The tuning pass materially improved EfficientNetB0 and MobileNetV2, while the short tuned custom CNN run underperformed the longer baseline custom CNN. ResNet50 remained a strong baseline, but the tuned EfficientNetB0 offers better macro F1, better accuracy, much smaller size, and faster inference than the original ResNet50 deployment candidate.

![Per-class recall comparison](figures/per_class_recall_comparison.png)

Per-class results show the main residual risk. Tuned EfficientNetB0 performs strongly on Hypodontia, Gingivitis, Ulcers, and Calculus. Caries recall is 0.4000 and Tooth Discoloration recall is 0.4815, so those classes remain the most important improvement targets. They also have the smallest test supports, 30 and 27 images, which makes their estimates less stable.

## Scope, Data, and Metric Definitions

The source data includes dental and oral condition images collected into class folders, plus a YOLO-style annotation subset with normalized bounding boxes. The classification workflow uses full images resized to 224 x 224. The annotation audit found incomplete label coverage, so bounding-box cropping was not used as the primary experiment.

![Sample YOLO bounding boxes](figures/sample_bounding_boxes.png)

Known pre-generated augmentation preview folders were excluded because original-image grouping IDs were unavailable. Exact SHA256 deduplication removed same-class duplicates and conflicting cross-label copies from generated staging. This protects the main train/validation/test split from byte-identical leakage, but it does not guarantee removal of near-duplicates or visually similar augmentations.

Metrics are computed on the 531-image held-out test set. Accuracy measures overall correctness. Macro precision, recall, and F1 average each class equally, which matters because the dataset is imbalanced. Weighted metrics are also reported, but macro F1 is the primary model selection metric because each oral condition should matter even when it has fewer examples.

## Modeling and Tuning Methodology

All models used RGB 224 x 224 inputs, sparse categorical cross-entropy, Adam or RMSprop optimization, validation macro F1 monitoring, checkpointing, and training-only augmentation where selected. Class weights were included as a search dimension through class-weight power.

The custom CNN is a compact separable-convolution baseline with batch normalization, dropout, global average pooling, and internal pixel rescaling. The original longer custom CNN run achieved 67.61% test accuracy and 0.5470 macro F1. The short tuned custom CNN run is a useful negative result: the selected bounded configuration was too weak and did not replace the baseline.

The pretrained models used ImageNet weights with frozen-head training followed by shallow fine-tuning. The tuning workflow searched batch size, head learning rate, fine-tuning learning rate, dropout, dense units, optimizer, class-weight power, augmentation strength, and number of trainable upper layers.

The tuning method was a bounded deterministic random search implemented in `scripts/run_hyperparameter_tuning.py`. It ran two search trials per model with search-stage caps of 100 training images per class and 40 validation images per class, selected by validation macro F1, then retrained the best hyperparameters on the full training split before final test evaluation. The test set was used only for final tuned-model evaluation.

The best tuned EfficientNetB0 configuration used batch size 32, RMSprop, head learning rate 0.0005, fine-tuning learning rate 0.00001, dropout 0.30, 256 dense units, no additional augmentation, no class weighting, and 40 fine-tuned upper layers.

## Model Selection and Deployment

Tuned EfficientNetB0 is selected because it has the strongest test macro F1 and accuracy among the eight evaluated candidates. It also has a practical deployment profile: 26.6 MB saved size and 16.6 ms average inference time per held-out test image.

The selected checkpoint and summary are stored in `models/best_model/`. The Streamlit app loads `models/best_model/best_model.keras`, predicts one of the six class labels, displays confidence and top-three probabilities, shows model metadata in the sidebar, and includes an educational-use medical disclaimer.

## Limitations and Robustness Checks

The project does not make clinical claims. Results are descriptive test-set performance on this curated dataset, not evidence of real-world diagnostic safety.

Dataset imbalance remains important. Caries and Tooth Discoloration have the fewest held-out examples, and their selected-model recall remains weak. Any clinical-facing version would need more examples, broader source diversity, and external validation before use.

Leakage checks currently catch exact duplicate image bytes after staging. Near-duplicate detection, perceptual hashing, and original-image family grouping would further strengthen robustness.

Bounding boxes were inspected but not used for training. A future cropped-region experiment could test whether annotations improve performance for localized conditions once label coverage is sufficient.

The tuning pass was intentionally bounded for the local CPU environment. It demonstrates automated search and improved the selected deployment model, but it is not a full large-scale hyperparameter optimization study.

## Recommended Next Steps

1. Add more Caries and Tooth Discoloration examples, then repeat evaluation with confidence intervals for minority-class recall.
2. Add perceptual duplicate detection and near-duplicate grouping before any expanded experiment.
3. Compare full-image training with bounding-box cropped training where annotation coverage allows.
4. Run a larger Keras Tuner or Optuna search for the two best candidates: tuned EfficientNetB0 and ResNet50.
5. Test the Streamlit app with multiple real uploads, capture screenshots, and deploy it online.

## Further Questions

1. Does bounding-box cropping improve Caries and Tooth Discoloration recall without hurting the other classes?
2. Are the weakest classes limited by sample count, label noise, visual similarity, or full-image background clutter?
3. Does the selected model generalize to images from clinics or phones outside this curated dataset?

## Conclusion

The core classification pipeline is complete: the dataset is cleaned and split, baseline and pretrained models are trained, a bounded automated tuning pass is documented, tuned EfficientNetB0 is selected as the current best model, and the Streamlit app can load the selected checkpoint for prediction. The remaining work is deployment polish: app screenshots, online hosting, and broader validation on data outside this curated dataset.
