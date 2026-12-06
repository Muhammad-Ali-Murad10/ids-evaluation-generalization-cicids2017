# Why I investigated IDS evaluation

While working with intrusion detection models, I became curious about the very high scores they sometimes produce. I wanted to know what those numbers actually tell us about the model, especially if the network traffic or attack types are different from what it learned.

I used CIC-IDS2017 and LightGBM to explore this. I compared a random train/test split with a cross-day split, removed two features to see whether the score changed, tested attack categories that were excluded from training, and looked at multiclass performance beyond overall accuracy.

The results gave me more questions than I expected. The random group-disjoint ROC-AUC was about 0.9999, but it was about 0.517 when I evaluated on later days with different attack categories. I learned that this cannot be explained simply as a time effect because the traffic and attack distribution also changed. Some unseen attack categories were easier to distinguish than others, and overall multiclass accuracy did not tell the full story about minority classes.

The most useful thing I learned was to question the evaluation itself. A high score is not enough unless I understand how the data was split, what the model was tested on, and what conclusions the test can actually support. I tried to document these observations in a research manuscript, including the limitations rather than just the strongest numbers.
