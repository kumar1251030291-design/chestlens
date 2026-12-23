# ChestLens: 2-minute pitch

Open the app and load nothing. Practise until it fits in two minutes.

## 0:00 The problem (20 seconds)

> Imagine your child has a cough and you are handed a chest X-ray. You cannot
> read it, and you may wait hours for someone who can. AI could help, but most
> AI tools give you an answer without showing why.

## 0:20 The demo (60 seconds)

1. Click **scan 2**. "ChestLens looks for signs of pneumonia. Here it finds them."
2. Drag the **heatmap** slider from left to right. "This is what influenced it,
   so a doctor can see whether it looked somewhere sensible."
3. Point at the questions. "It does not give a diagnosis. It helps you talk to
   the doctor."
4. Click **scan 7**. "And this is my favourite part: it says when it is not sure."

## 1:20 Why believe it (25 seconds)

> We tested it once, on 624 scans it had never seen. When forced to answer, it
> was right 93% of the time and missed 1 of 390 pneumonia cases. Its weak spot
> is false alarms: 41 of 234 normal scans. Letting it say "not sure" cut those
> to 21, and it missed none, but it passed 75 scans to a doctor.

## 1:45 Honest ending (15 seconds)

> It learned from young children at one hospital, so it is not ready for
> patients. Next we would test it on adults and other hospitals, with a
> radiologist checking the heatmaps.

## Questions judges may ask

**Is the model really looking at the lungs?**
We noticed the pneumonia scans looked more zoomed in, so the model could have
been cheating. We trained with random zoom, then zoomed the test scans in by 15%
and 30%. Accuracy stayed between 93% and 95%. That is reassuring, but it does
not prove the model uses only the lungs. On scan 7, for example, part of the
heatmap falls below the lungs. That is why we show it: people can spot when the
model looks in the wrong place.

**Why does it raise false alarms?**
It learned from about three pneumonia scans for every normal one, and the test
scans are a different mix. We did not adjust it after seeing the test results,
because that would make the score unfair.

**Is 93% good?**
The dataset's authors reported about 86% with the same type of model, but theirs
used scans shrunk to 28 x 28 pixels and ours sees 224 x 224. So it is not a fair
race, and we should not claim to have beaten them.

**What about privacy?**
The scan is analysed on the same computer and not kept.

**What did you build yourselves?**
Be open about it: the starting model (ResNet-18) and the dataset are public, and
an AI assistant wrote the code. Make sure you can explain how each part works.
