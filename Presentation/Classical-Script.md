# Classical ML | 7 minutes 30 seconds

Keep 30 seconds for handovers and four minutes for questions.

## 1. Can a leaf classifier work outside the lab?

Muskan Ejaz  |  0:00–0:35

Look at the potato leaves in the middle. Both examples show late blight, yet the visible damage is quite different. The top row comes from controlled photographs and the bottom row shows field images. Even when the label stays the same, lighting, framing and background change. We asked how much of a classifier’s lab performance survives that change and whether a small amount of labelled field data can help.

## 2. We matched 12 crop and disease labels

Muskan Ejaz  |  0:35–1:25

We matched both crop and disease names. Calling potato late blight tomato late blight is an error, even though the disease sounds right. We started with existing test assignments. We checked file fingerprints for identical pictures and compared small grayscale patterns to catch re-encoded copies. One pair of identical potato photographs even had conflicting labels, so we excluded both training copies. We split the remaining training pools by class to keep proportions similar. Training examples fit the model, validation examples guide selection, and test examples measure performance.

## 3. Each photograph becomes 46 measurements

Muskan Ejaz  |  1:25–2:25

We measured each photo directly. Six numbers describe the average and spread of red, green and blue. Twenty-four more count the proportions of different hues, saturation levels and brightness values. The last sixteen describe how sharply brightness changes between neighbours in the horizontal and vertical directions. We standardized these features using the training set and fitted logistic regression. For evaluation, precision asks how often a prediction is correct. Recall asks how many actual cases we find. F1 balances both. We average each class score equally because some conditions have far more examples than others. Zainab will explain the comparisons.

## 4. Does a more flexible model generalize better?

Zainab Hashmi  |  2:25–3:15

A linear classifier gives us a simple starting point. A tree can express combinations of thresholds, for instance testing brightness only after a colour threshold has been crossed. Our depth-twelve tree fitted the training set better than logistic regression but validated much worse. That suggests overfitting. We tried averaging 150 randomized trees, requiring two observations per leaf. This forest reached the highest lab validation score. But we had only answered how well these models work on more lab photographs. The important comparison was still ahead.

## 5. What changed when we added field photos?

Zainab Hashmi  |  3:15–4:10

We trained each of the three algorithms twice, once with lab images and once with 856 field images added. We chose the best average of lab and field validation F1 so neither dataset could dominate through its size. Look at the forest. Without field examples, it went from first in the lab to last in the field among lab-only models. Mixing raised field validation from 4.91 to 17.32 percent with almost no change in lab performance. Yet the forest fitted its field training images at nearly one hundred percent. This large difference suggests it memorized details that rarely recur.

## 6. Which measurements helped in the field?

Zainab Hashmi  |  4:10–5:00

To see what the forest used, we trained it again with colour alone and texture alone. Colour received about 73 percent of split importance in the full forest, but there are more colour features. Removing a whole feature group is a stronger check. Texture improved lab validation when we added it to colour. Field validation actually fell about one point. We treated that small difference as exploratory, keeping our original full-feature selection rule. Juwairiya will show how it performed on held-out images.

## 7. What happened on unseen photographs?

Juwairiya Haroon  |  5:00–5:50

The baseline reached 85 percent macro-F1 in the lab and just under six percent in the field. The selected forest reached 90.60 percent in the lab and 14.13 percent in the field. The field gain was 8.29 percentage points. We resampled the same photos in pairs within each class, giving a 95 percent interval of 2.54 to 13.63 points for that gain. Both the algorithm and training data changed. We can see improvement, but we still got 83 field predictions wrong.

## 8. Which errors kept recurring?

Juwairiya Haroon  |  5:50–6:45

Tomato late blight drew 32 predictions. Only three were right. Five apple scab photos and five tomato mosaic photos went into that category. Even tomato bacterial spot, our most common lab training class, had no correct field predictions. Look at the upper left image. The model called this spotted tomato leaf squash mildew. The next mistake shows a fairly isolated leaf. Clutter alone cannot explain these examples. Global histograms measure how much of each colour appears, but they do not tell us whether a brown patch is on a leaf or in the background.

## 9. What would make the next test stronger?

Juwairiya Haroon  |  6:45–7:30

The test includes only four corn images, so one decision changes recall by 25 points. Our twelve labels also force a disease prediction even for a healthy leaf. We would hold out whole farms, include healthy cases and compare full photographs with verified crops of the same leaves. We would also test simpler trees to see whether they memorize fewer field examples. The main conclusion is that real field data helped the forest, but these global features remain unreliable for field diagnosis. Thank you.