# Can a plant disease classifier leave the lab?

**A study guide for the project by Muskan Ejaz, Juwairiya Haroon and Zainab Hashmi**

This first-person account reconstructs the research logic from the midterm report, notebooks, literature notes and saved experiments. The order groups related questions together. The repository does not document private team discussions or the exact date each idea arose.

## 1. The question that started the project

Imagine we photograph a diseased tomato leaf twice. In the first photograph, someone has picked the leaf, placed it against a plain background and filled the frame. In the second, it is still attached to the plant, partly shaded, surrounded by other leaves. A person examining the same leaf would expect the disease to stay the same. Would our classifier give the same answer?

That thought experiment captures the problem. Our actual study compares collections of different photographs. We did not photograph individual leaves twice, so we cannot isolate the effect of changing the background alone.

Our literature review gave us a reason to ask. The entry for Mohanty and colleagues describes very high accuracy within PlantVillage and far lower accuracy on outside photographs. The PlantDoc paper explored whether exposure to field images could help. These studies motivated two questions we could test under one consistent evaluation procedure.

1. How much performance did we lose when we took a lab-trained model into field conditions?
2. Could we recover field performance with a limited supply of labelled field images while preserving what worked in the lab?

In machine learning, a **domain** is the environment and distribution from which examples come. Differences in framing, lighting, background, symptom severity, label quality and class frequency can all produce **domain shift**. The measured change in performance is the **domain gap**. A model can do well on unseen images from a familiar collection and struggle on unseen images from another collection.

**Our proposed approach** was to measure the gap first, test inexpensive explanations, introduce real field examples, then check whether the improvement survived on an outside dataset. The original midterm established the first part. The later experiments developed the solution.

## 2. Making the comparison fair

We asked the model to assign one crop-and-disease label to a whole image. Potato late blight and tomato late blight count as different answers. We did no lesion tracing, disease severity estimation or treatment recommendation. The main model always chooses one of 12 diseases paired with their crops, even when none fits.

| Crop | Allowed answers |
|---|---|
| Apple | Apple scab |
| Corn | Gray leaf spot |
| Grape | Black rot |
| Potato | Early blight, late blight |
| Squash | Powdery mildew |
| Tomato | Bacterial spot, early blight, late blight, leaf mold, mosaic virus, Septoria leaf spot |

We matched labels by meaning across both collections. A generic label like “tomato” does not identify a disease. Tomato two-spotted spider mite had no PlantDoc test example. Including unmatched categories would mix up two questions, recognizing familiar diseases under new conditions and recognizing previously unseen categories.

| Collection | How we used it |
|---|---|
| PlantVillage, controlled images | 9,796 for learning, 1,729 for validation, 2,757 for testing |
| PlantDoc, field-style images | 856 for adaptation, 215 for validation, 99 for testing |
| PlantWild v1, external web images | 530 screened disease images reserved for evaluation |

**Training** changes what the model learns. **Validation** helps choose a model or stopping point. **Testing** measures the selected model on held-out examples. The baseline learned from PlantVillage alone. PlantDoc training images entered later experiments. PlantWild never supplied training examples or calibration targets for these models.

### Why cleaning was a research step

Imagine revising from an exam paper that accidentally contains some of tomorrow's questions. An exact or re-encoded photo appearing on both sides of a split creates a similar problem. We checked that images opened, used SHA-256 to recognize identical files and compared perceptual fingerprints called dHash to flag similar pictures even after re-encoding. The latter compares rough patterns of brightness. We flagged up to six differing bits out of 64. Similarity screening can make mistakes in both directions.

* PlantVillage lost three training files matching test files and five extra training copies. We reserved 15% of the cleaned training pool for validation, keeping class proportions similar. This is a stratified split.
* PlantDoc started with 1,083 candidate training files. Six overlapped source or test images, four looked like re-encoded test copies, and two copies of one potato image had conflicting early and late blight labels. Removing all twelve left 1,071. We split these into 856 and 215 using a fixed random seed of 42. We kept the 99 test images intact.
* Two near-duplicate pairs disagreed even about potato versus tomato. We could establish disagreement without knowing which annotation was correct. Such noise limits how confidently we can interpret individual errors.

## 3. The midterm experiment gave us the problem in numbers

We started with **transfer learning**. ResNet-18 had already learned visual patterns from ImageNet. Its convolutional layers detect increasingly complex patterns, and residual connections give information a shorter path through the network. We used this relatively small, established model to get a reproducible reference point.

Think of the **backbone** as the part that describes what it sees and the **head** as the part that turns the description into one of twelve answers. We froze the backbone, including its batch normalization statistics, and trained a new linear head. That let us ask how much a simple classifier could do with existing visual features.

We used standardized 224 by 224 inputs, batches of 32 and three passes through the training data. Each pass is an **epoch**. Cross-entropy penalized putting too little probability on the correct answer. Adam adjusted the head with learning rate 0.001. Lab validation macro-F1 rose from 86.59% to 90.37% to 92.41%. We saved the third epoch and evaluated those same weights in both settings.

| B0 baseline | Accuracy | Macro-F1 |
|---|---:|---:|
| PlantVillage | 92.46% | 92.08% |
| PlantDoc | 33.33% | 34.89% |

**The central result was a 57.19 percentage point drop in macro-F1.** We reproduced the baseline and matched all 99 original field predictions. That made it a dependable comparison point.

### How to explain the metrics using one real mistake pattern

Accuracy asks how many photographs we got right. On PlantDoc we got 33 out of 99. But what if a model keeps choosing one disease?

It predicted tomato late blight **58 times**. Only **10** were correct, and those were all 10 true cases.

* **Precision** asks how often that prediction was right. Here it was 10/58, about 17%.
* **Recall** asks how many actual cases it caught. Here it was 10/10, or 100%.
* **F1** combines both using their harmonic mean, 2 × precision × recall / (precision + recall). Here it was about 29%. Perfect recall hid a huge false-alarm problem.
* **Macro-F1** calculates F1 separately for each of the twelve classes and averages them equally. This gives a rare class as much influence as a common one. A class represented by very few photos can also make the score unstable.

The 48 false alarms accounted for 48 of 66 mistakes, or 72.7%. Nine tomato mosaic virus photos and seven potato late blight photos received that same prediction. One mistake confuses diseases on the same crop. The other preserves the disease name but misses the crop.

## 4. Testing explanations for the failure

### E1. Did we simply stop too soon?

We kept the feature extractor frozen and trained the head for 30 epochs. We could reuse the same image descriptions because the extractor stayed fixed. Epoch 26 won on lab validation. Lab test macro-F1 improved to **95.08%**, while field macro-F1 fell to **32.00%**. Field accuracy stayed at 33.33%. The distribution of correct and incorrect answers across classes had changed.

More practice with the same kind of photograph helped the familiar task. This experiment gave little support to insufficient training time as the main explanation. It does not prove ordinary overfitting, since performance on unseen lab images improved too.

### E2. Could we imitate field conditions cheaply?

For 15 epochs we showed the frozen model random crops, flips, rotations up to 25 degrees, colour changes and blur while learning the head. The idea was to make exact position, orientation and lighting less dependable. Lab macro-F1 fell to **89.15%**. Field macro-F1 reached **35.09%**, only 0.20 points above baseline.

Rotating a clean leaf still leaves us with a clean leaf. These transformations do little to create overlapping plants, unrelated objects or genuinely different symptoms. A crop might even remove useful damage. These are plausible explanations. The experiment establishes that this particular recipe with frozen features gave little field benefit.

### Related investigations. Was the model looking in the wrong place?

**Grad-CAM** produces a heatmap showing which spatial regions contributed to a class score. In a nine-image review, two wrong decisions emphasized damaged tissue. A document image labelled tomato leaf mold produced a strong response on a greenhouse and a 99.21% confident tomato late blight prediction. That gives us a case to review. Heatmaps alone cannot establish causal reasoning or explain all 66 errors.

**Green cropping** tried to focus on plant material. Field macro-F1 fell to **33.07%** and lab macro-F1 to **88.40%**. Brown or yellow damage may be useful evidence, and green background plants may be irrelevant. A colour rule has no way to distinguish them reliably. More precise leaf segmentation remains a separate idea to test.

**Domain-adversarial training (DANN)** asked whether unlabelled field images could help. One classifier learned disease labels from lab examples. Another tried to recognize whether features came from lab or field. A gradient reversal step encouraged a trainable projection to make domain recognition difficult while retaining disease information. The original visual encoder stayed frozen.

Across three runs the field mean was **30.36%** versus **30.45%** for the same projection without reversal. Two runs lost ground and one improved. We found no consistent benefit. Making domains harder to distinguish does not automatically align the correct disease categories. We did not test every version of DANN.

## 5. The turning point. Let the model learn from real field examples

**E3** started from the original lab model. We gave it increasing amounts of labelled PlantDoc data and chose the stopping point using field validation. We compared changing only the decision head with changing the last ResNet block and the head. The latter could revise the features themselves. Each number below averages three runs.

| Field training images | Head only, field F1 | Last block + head, field F1 |
|---:|---:|---:|
| 86 | 43.66% | 42.31% |
| 215 | 45.68% | 52.08% |
| 430 | 46.26% | 53.18% |
| 856 | 48.60% | 59.63% |

Even 86 labelled examples helped. With the smallest set, the simpler head had a slightly higher mean. With more examples, adapting deeper features became more useful. We cannot infer an exact minimum number of field images from four measurements.

Then we checked the lab again. With all 856 examples, the head-only model retained **72.99%** lab macro-F1. Adapting the last block left only **43.92%**. This is consistent with **catastrophic forgetting**, where learning a new task or distribution erodes previously useful behaviour.

This result changed how we defined success. Imagine a model scoring 40% in both environments. Its gap would be zero and its performance poor. We needed high scores in both environments. We therefore kept lab examples in training and gave both validation sets a vote.

## 6. Choosing the final approach

### P1. Does a better visual model solve the problem?

We compared five pretrained backbones with their visual weights frozen. For each, we trained a simple classifier on lab images alone and then a separate classifier with both domains weighted equally. This is called a linear probe. It measures how useful the existing features are to a simple decision layer.

| Backbone | Field test F1 with lab training | Field test F1 with mixed training | Mixed mean validation F1 across domains |
|---|---:|---:|---:|
| ResNet-18 | 31.18% | 53.69% | 74.10% |
| ResNet-50 | 28.90% | 44.87% | 76.20% |
| EfficientNet-B0 | 39.61% | 57.45% | 78.66% |
| ConvNeXt-Tiny | 32.16% | 62.10% | 80.38% |
| Swin-T | 34.86% | 51.68% | 80.39% |

Read across each row. Every backbone improved on the field test when exposed to labelled field examples. This is some of our strongest evidence for the value of the data. The ResNet-18 probe used its own training schedule, so its first score differs from the three-epoch baseline.

**Why choose Swin-T when ConvNeXt scored 62.10%?** We chose by the average of lab and field validation macro-F1. Swin-T averaged 95.35% lab and 65.43% field validation to reach 80.39%. ConvNeXt was practically tied. Choosing based on the field test column would turn test data into a selection tool. A fair follow-up would fully fine-tune both architectures under identical conditions.

### P2. Keeping the old skills while learning the new ones

Swin-T is the tiny variant of the Swin Transformer. It divides an image into patches. Attention lets nearby patches weigh information from one another. Shifting the windows between layers lets information cross previous boundaries. Later stages combine information over larger areas. This makes it plausible that a model could relate small spots to broader leaf structure. Our experiments do not establish that attention caused the gain.

Here is how one training epoch worked.

1. Include all 856 labelled field training images and randomly sample 1,712 lab images. Resampling gives continued exposure to lab diversity while keeping the much larger lab pool from overwhelming the field examples.
2. Apply training augmentation. Update the last two Swin stages and the classifier. Keep the earlier stages fixed. This gives later features room to adapt with limited data.
3. Use AdamW, which includes weight decay, with a smaller learning rate for the pretrained stages (0.0001) than the head (0.001). Label smoothing of 0.1 softens the training targets. A cosine schedule gradually reduces the learning rate.
4. Evaluate both validation sets. Over twelve epochs, retain the checkpoint with the best arithmetic mean of their macro-F1 scores. This gives equal importance to the two environments despite their different sizes.
5. Repeat with three random seeds to see how much the result changes with training randomness. Evaluate each selected model normally and with horizontal flip averaging, also called test-time augmentation or TTA. This combines two views at prediction time and requires no further learning.

| Three-run results | Lab accuracy | Lab macro-F1 | Field accuracy | Field macro-F1 |
|---|---:|---:|---:|---:|
| Plain Swin-T | 98.21% | 98.37% | 70.37% | **71.05%** |
| Swin-T with flips | 98.28% | **98.45%** | 68.35% | 69.51% |

The report highlights the flip version. It improved field macro-F1 by **34.62 points** over B0 and lab macro-F1 by **6.37 points**. The gap fell from 57.19 to 28.94 points. Plain inference achieved the highest observed PlantDoc macro-F1, **36.16 points above B0**. Flipping was an experiment with mixed results. We cannot establish a meaningful advantage from the small difference between inference modes.

## 7. Could we trust a confident answer?

A useful confidence score of 80% should mean that roughly eight out of ten comparable predictions are correct. **Calibration** measures that agreement. Expected calibration error (ECE) groups predictions by confidence, measures the absolute confidence–accuracy difference within each group and averages those gaps weighted by group size. Lower is better. Negative log likelihood penalizes assigning very little probability to the true class.

B0 averaged 73.39% confidence on PlantDoc while getting 33.33% right. Of 25 predictions with at least 90% confidence, 16 were wrong.

We fitted one positive number, a **temperature**, on validation data. Dividing the model's scores by a temperature above one softens its probabilities. Below one sharpens them. Their order stays unchanged, so the winning label, accuracy and F1 stay the same.

| B0 temperature source | Lab ECE in points | Field ECE in points |
|---|---:|---:|
| Original | 5.38 | 40.52 |
| Lab validation, T = 0.7003 | 0.92 | 49.71 |
| Field validation, T = 3.5879 | 51.85 | 11.04 |

Lab calibration made an already overconfident field model even more confident. Field calibration brought field confidence down to 29.92% and made lab predictions far too cautious. Confidence itself suffered domain shift. A well-calibrated model can still be wrong often if it accurately communicates low confidence.

## 8. Would this work outside PlantDoc?

After multiple comparisons on the same 99 images, a fresh dataset was particularly valuable. PlantWild v1 offered web images from another collection. We screened 607 candidates, excluding 12 exact PlantDoc matches, 35 perceptual PlantDoc matches, 23 perceptual PlantVillage matches and seven within-collection matches. We retained 530 images from 512 normalized source URLs. A similarity flag does not prove duplication, and different URLs can share photographs.

The original P2 weights were unavailable for this evaluation. We reproduced the joint protocol with seed 0, selecting epoch 9 by lab and PlantDoc validation. PlantWild stayed outside training, checkpoint selection and temperature fitting. This is a separate single run.

| PlantWild model | Accuracy | Macro-F1 | Raw ECE, points | Field-calibrated ECE, points |
|---|---:|---:|---:|---:|
| B0 | 25.09% | 21.91% | 45.39 | 5.49 |
| Swin-T plain | 60.00% | 59.83% | 7.10 | 6.20 |
| Swin-T with flips | 59.43% | 59.52% | 6.61 | 4.18 |

B0 predicted tomato late blight 321 times, with 48 correct. The flip model got **315 images right overall versus 133** for B0. That is **182 additional correct answers** on the same photographs. F1 improved for all twelve classes. The gain using unrounded macro-F1 was **37.60 percentage points**, with a paired 95% bootstrap interval from **33.05 to 41.98**. Subtracting the rounded table entries gives 37.61 because each was rounded separately.

**What the interval means.** We repeatedly resampled photographs within classes, keeping each photograph's two predictions paired, and recalculated the gain. This estimates how much the gain could vary with the test sample under those assumptions. It does not capture every possible farm, shared image source or retraining variation. The positive interval supports improvement on this benchmark.

**What the three seeds mean.** The reported 69.51 ± 1.40% on PlantDoc with flips describes variation across training runs on the same test images. A test set of 99 introduces separate uncertainty. For example, the original seed-0 flip model gained 33.02 points on PlantDoc with a paired interval of 24.07 to 42.22. These intervals and the three-run standard deviation answer different questions.

## 9. The healthy-leaf question

An examiner might hand us a healthy tomato leaf. The original system has no healthy option, so it must name a disease. We explored this separately with **H17**, a frozen ResNet-18 and a new lab-trained classifier adding healthy apple, corn, grape, potato and tomato. This was a baseline extension. The final Swin model still has twelve outputs.

On 3,755 lab test photos H17 achieved **93.33% macro-F1**. On 742 PlantWild photos it scored **18.17%**. It recognized only 19 of 212 healthy field images as healthy in any crop. Of the 193 false disease alarms, 158 were tomato late blight. On the original 530 diseased field photos it reached 22.16% versus B0's 21.91%.

Adding a healthy answer to the menu barely helped disease recognition outdoors. The next experiment should include labelled healthy field images in joint training and evaluate false alarms on a separate collection. The current evidence cannot establish how a jointly trained 17-class Swin model would perform.

## 10. Questions to practise aloud

**What is the contribution if other researchers already studied domain shift?**  
We measured it with a common twelve-class definition, audited overlaps, compared interventions on fixed splits, measured forgetting and confidence, and checked transfer on a screened third collection. Our contribution is the experimental comparison and evidence. We used existing architectures.

**Was the final approach supervised or unsupervised?**  
Supervised adaptation. We needed labelled field examples. The DANN side experiment omitted field labels from its training loss. Only the lab-only experiments directly measure transfer without field training.

**Which change mattered most?**  
The clearest repeated pattern was the benefit of labelled field exposure across all five frozen backbones. Mixed training with partial fine-tuning achieved the strongest combined results. The final comparison changes several factors together, so we cannot assign a precise share of the gain to each one.

**Why did augmentation appear again after E2 failed?**  
E2 tested whether transformations of lab photos were sufficient with frozen features. P2 used augmentation alongside real field images and trainable features. A matched P2 run without augmentation would be needed to measure its individual contribution.

**Why could a bigger network still perform badly?**  
ResNet-50 trained on lab features reached 97.59% lab F1 and 28.90% field F1. More capacity or a richer representation cannot guarantee the head learns distinctions that hold in another environment.

**Can the model be recognizing the crop alone?**  
For four crops, identifying the crop uniquely determines the available disease label. Six tomato classes and two potato classes require finer distinctions. A good follow-up would report within-crop performance and include multiple diseases and healthy examples for every crop.

**Why keep questionable test photos?**  
Removing difficult images after inspecting predictions could inflate the reported result. We documented suspicious cases, preserved the benchmark and would use independent annotation review for a revised benchmark.

**Does 71.05% mean 71 out of 99 were correct?**  
No. It is a three-run mean of class-balanced F1. The corresponding mean accuracy is 70.37%. Accuracy is the metric directly connected to the number correct.

**Did the model solve the field problem?**  
It reduced the gap substantially. Even plain Swin got 40% of external images wrong. The web collections do not represent every region, camera, growth stage or disease. Unknown conditions, healthy leaves and multiple simultaneous diseases remain problems.

**What would we do with another semester?**  
First compare Swin and ConvNeXt under identical joint fine-tuning. Then measure how much lab replay helps by changing only the mixture. Use grouped splits by source or plant where possible, collect expert-reviewed healthy and diseased photos across farms, reserve whole farms for external testing, and evaluate a low-confidence referral option. Report how often the system declines and how often accepted predictions are wrong.

## 11. A one-minute answer

“We wanted to know whether a plant disease classifier trained on clean leaf images could recognize the same diseases in field photographs. We matched twelve crop-and-disease classes and screened for duplicate images. Our ResNet-18 baseline scored 92% macro-F1 in the lab and only 35% in the field. Nearly three quarters of its mistakes were false tomato late blight predictions. Longer training and artificial image changes barely helped the field problem. Real labelled field examples raised performance to about 60%, but the model forgot much of its lab training. We therefore kept both kinds of image in training and selected a model using validation performance in both environments. Jointly fine-tuned Swin-T reached about 98% lab and 71% field macro-F1 with ordinary inference. On a separate collection, a reproduced model reached about 60% compared with 22% for the baseline. We showed that representative field data and retaining lab exposure can improve transfer. The remaining errors and healthy-leaf failures show why further field validation is essential.”

## Evidence to open during revision

* [Literature notes](Literature_Matrix_Verified.md) and [original midterm](README_midterm_baseline_original.md)
* [Lab and field examples](../outputs/fig_domain_examples.png) and [near duplicates](../outputs/fig_near_duplicates.png)
* [Early experiment results](../outputs/experiment_summary.csv) and [field sample sizes](../outputs/fig_field_fraction.png)
* [Error analysis and calibration](Field_Analysis.md) and [baseline confusion matrix](../outputs/fig_confusion_baseline.png)
* [Backbone comparison](../outputs/part2/p1_backbone_probes.csv), [joint training summary](../outputs/part2/p2_summary.csv) and [paired field comparison](../outputs/paired_field_gain.csv)
* [PlantWild evaluation](PlantWild.md), [external per-class chart](../outputs/plantwild/swin_class_comparison.png) and [healthy extension](Healthy17.md)
