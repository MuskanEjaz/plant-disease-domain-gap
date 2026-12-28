# Plant disease classification | Rehearsal script

Aim for 7 minutes 30 seconds including handoffs. Keep 30 seconds in reserve. The times are rehearsal targets. If behind, skip the architecture explanation on slide 6 and keep the external test and limitation. Use the remaining four minutes for questions.

## 1. Can a model recognize disease outside the lab?

**Muskan Ejaz  ·  0:00–0:35**

Imagine taking a photograph of a diseased leaf while it is still on the plant. Would a classifier that learned from isolated leaves recognize it? Look at these two examples of potato late blight. In the field picture, the visible damage and framing are very different. We wanted to measure how much performance changes when the disease categories stay the same but the photographs change.

## 2. We matched 12 disease labels across six crops

**Muskan Ejaz  ·  0:35–1:20**

We gave each photograph one crop and disease label. Potato late blight and tomato late blight count as different answers. We kept only categories we could test in both collections. PlantVillage supplied the controlled images. PlantDoc supplied field images, including 856 that we reserved for later training. We checked exact file matches and compared visual fingerprints to catch re-encoded copies. We even found identical potato photographs with conflicting labels and removed both training copies. We kept the test sets fixed and used validation images to choose checkpoints.

## 3. The same model lost 57.19 points in the field

**Muskan Ejaz  ·  1:20–2:25**

Our starting model was ResNet-18, pretrained on ImageNet. We kept its visual feature extractor fixed and trained only the final classifier for three passes through the lab data. We measured success with macro-F1. Precision asks how often a prediction is right. Recall asks how many real cases we find. F1 balances the two, and macro-F1 gives each disease category equal weight. The same model scored about 92 percent in the lab and 35 percent in the field. It predicted tomato late blight 58 times. Only ten were correct, so that one prediction accounted for 48 of our 66 errors. Zainab will explain how we tried to fix that.

## 4. More lab training did not close the gap

**Zainab Hashmi  ·  2:25–3:10**

First we asked whether three epochs were enough. We trained for up to thirty and picked epoch twenty-six using lab validation. Lab performance improved, but field F1 fell to 32 percent. Next we changed the training photos with crops, flips, rotations, colour changes and blur. Field performance rose only two tenths of a point above baseline. Rotating a clean photo still leaves us with an isolated leaf. We needed to test what actual field photographs could add.

## 5. Field-only training came at a cost

**Zainab Hashmi  ·  3:10–3:55**

We returned to the original model and continued training on labelled field images. With all 856 images, changing just the classifier raised field F1 to nearly 49 percent. Letting the final ResNet block adapt as well raised it to almost 60. Then we tested on the lab images again. Lab F1 had dropped from 92 to 44 percent. This is consistent with catastrophic forgetting. The model lost skills it previously had. We decided to keep both kinds of images in training and judge success on both.

## 6. We trained on both kinds of images together

**Zainab Hashmi  ·  3:55–5:00**

We compared five pretrained feature extractors by training a simple classifier on each. We ranked them using the average of lab and field validation F1. Swin Tiny narrowly led ConvNeXt Tiny, 80.39 versus 80.38. That is effectively a tie. We followed the validation rule even though ConvNeXt had the stronger field test score at this stage. Swin uses attention between image patches, shifting the groups of patches across layers. Each epoch we mixed all 856 field images with twice as many randomly sampled lab images. We updated the last two stages and the classifier, then kept the best validation checkpoint over twelve epochs. Juwairiya will show how it performed.

## 7. Joint training improved both test scores

**Juwairiya Haroon  ·  5:00–5:50**

We repeated training with three random seeds and averaged the results. Plain Swin reached about 98 percent macro-F1 on PlantVillage and 71 percent on PlantDoc. That is a field gain of about 36 points over the baseline. We also averaged predictions from each photograph and its mirror image. That version gave a slightly higher lab score but a lower field score of 69.51. These are two inference settings for the same trained models. Since we had just 99 field test photos, we wanted another check.

## 8. The improvement carried over to PlantWild

**Juwairiya Haroon  ·  5:50–6:45**

We started with 607 candidate images from a third collection. After screening for exact and visual matches, we kept 530. We used none of them to train, choose checkpoints or calibrate confidence. The original Swin weights were unavailable, so we reproduced training once with seed zero. Comparing the baseline with the flip version on the same images, correct answers increased from 133 to 315. Macro-F1 rose from roughly 22 to 60 percent. All twelve classes improved. We changed both the architecture and the training data, so we cannot credit the whole gain to the transformer.

## 9. What happens when the leaf is healthy?

**Juwairiya Haroon  ·  6:45–7:30**

Our main model has twelve disease choices. A healthy leaf still gets a disease label. We investigated this separately by adding five healthy categories to a lab-trained ResNet classifier. It called 193 of 212 healthy field photos diseased. That result belongs to the separate experiment. Our next step would be to include healthy field photos during joint training and measure false alarms on unseen farms. Our strongest finding is that learning from real field photos while continuing to see lab examples improved performance in both settings. Thank you.

# Four-minute Q&A | All members

Keep the notebooks open. Cell numbers below count Markdown cells from 1. Use the heading or filename search if the notebook changes.

| Slides | Where to point | What to explain |
|---|---|---|
| 1–2 | outputs/fig_domain_examples.png, outputs/split_counts.csv and Field_Analysis.ipynb sections 2–3 | Different photos with the same label. SHA-256 flags identical files. A 64-bit difference hash flags similar patterns within six bits. No screening method catches every duplicate. |
| 3 | Plant_Disease_Domain_Gap_Experiments.ipynb section 4 and Field_Analysis.ipynb cell 19 | 92.08 minus 34.89 gives 57.19 percentage points. 10 correct out of 58 predictions gives 17% precision. All ten true cases were found. |
| 4–5 | Experiments notebook sections 6–9, outputs/experiment_summary.csv | Compare E1, E2 and the 100% field subset for E3. E3 means cover three seeds. The full field training pool excludes validation and test photos. |
| 6 | Plant_Disease_Domain_Gap_Part2_Field_Improvement.ipynb P1 and P2, outputs/part2/p1_backbone_probes.csv | ResNet-18, ResNet-50, EfficientNet-B0, ConvNeXt-Tiny and Swin-T. ConvNeXt had better field test F1 in P1. Choosing by test score would bias evaluation. |
| 7 | Part 2 notebook P2, outputs/part2/p2_summary.csv | TTA False is plain, True averages flips. 71.05 is macro-F1, while accuracy was 70.37%. Three seeds measure training variation on the same images. |
| 8 | SwinT_Independent_Evaluation_Colab.ipynb section Evaluate, scripts/swin_evaluate.py line 98, SwinT_seed0_results/replica/comparison.csv | The flip comparison matches the external report. Plain Swin scored 59.83%. 315/530 is 59.43% accuracy. Macro-F1 is 59.52%. |
| 9 | scripts/healthy_train.py lines 60–75 and outputs/healthy17/health_status.csv | Five added healthy classes cover apple, corn, grape, potato and tomato. Only 19 of 212 healthy images received any healthy label. |

**Could a smaller gap mean a worse model?** Yes. Two low scores can be equal. We checked both absolute scores.

**Why use augmentation again?** E2 tested augmentation alone with frozen features. P2 used it alongside real field data. We would need a matched P2 run without augmentation to measure its effect.

**What changed across the final comparison?** Architecture, labelled field access, trainable layers and training recipe. All five frozen backbones gained field F1 with mixed training. We cannot isolate the effect of attention.

**Can a high confidence score be wrong?** Yes. On PlantDoc, 16 of 25 baseline predictions with at least 90% confidence were wrong. Temperature scaling changes probabilities but leaves the top class unchanged. See docs/Field_Analysis.md.

**What else failed?** Green cropping gave 33.07% field F1. Domain-adversarial learning on frozen features gave 30.36% versus 30.45% for its matched control. Neither provided a reliable gain.

**Can we deploy it?** We still need representative healthy and unknown examples, independent farm testing and a way to defer uncertain predictions. Web photos can share sources and the 99-image test set gives imprecise estimates.

