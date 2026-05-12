# Beyond Accuracy: Evaluation, Calibration, and Threshold Selection

Most introductory ML tutorials end with a model achieving X% accuracy on a test set. This is where the interesting work begins. Understanding *evaluation* properly — what your metrics mean, where they lie, and how to turn raw model outputs into useful decisions — separates someone who can run a fine-tuning script from someone who can deploy a model people actually rely on. For a binary classifier shipped as a web tool, this knowledge isn't optional; it's the difference between a demo and a product.

This document is longer than the others because the subject deserves it. Read it once now, refer back during your evaluation phase.

## Why accuracy lies

Accuracy is the percentage of predictions the model got right. It's the first metric every tutorial reports and it is, in most real-world situations, useless on its own.

Consider: your dataset is 52% Threepenny and 48% other. A model that predicts "Threepenny" for every single input achieves 52% accuracy. It is a useless model — it cannot distinguish anything — but it scores above 50%. If your true model scores 78%, the question is: how much of that is the model doing real work, and how much is the trivial baseline?

The deeper problem: accuracy collapses two different kinds of error into one number. When the model is wrong, *what kind of wrong* matters enormously, and accuracy hides it.

## The confusion matrix

The foundational tool. For a binary classifier, it's a 2×2 table:

```
                    Predicted: Threepenny    Predicted: Not
Actually Threepenny:    True Positive (TP)    False Negative (FN)
Actually Not:           False Positive (FP)   True Negative (TN)
```

Every metric you care about can be derived from these four numbers. Memorize the matrix. Sketch it before computing any metric.

The four numbers tell distinct stories. False positives are pieces that aren't Threepenny but the model thinks they are. False negatives are Threepenny pieces the model misses. These errors have very different *meanings* and different *costs*. A real evaluation begins by deciding which kind of error is worse for the use case.

For your web app: which is worse, telling a user their writing is Threepenny-like when it isn't (false positive — falsely encouraging), or telling them it isn't when it is (false negative — falsely discouraging)? There's no universal answer. The choice depends on what you want the tool to *do* for the user.

## Precision and recall

These are the two metrics that decompose accuracy into something meaningful.

**Precision** = TP / (TP + FP)
*Of the pieces I called Threepenny, what fraction actually were?*

A high-precision classifier is conservative: when it says yes, it's usually right. The cost is that it says no a lot, missing real cases.

**Recall** = TP / (TP + FN)
*Of all the actual Threepenny pieces, what fraction did I catch?*

A high-recall classifier is generous: it catches most of the real cases. The cost is that it says yes a lot, including to things that aren't really Threepenny.

You can almost always trade one for the other. The question is what trade you want.

For your tool: think about a writer pasting in a draft and getting back a score. If you optimize for precision, the tool is sparing with praise but trustworthy. If you optimize for recall, it's encouraging but easily fooled. The honest version probably weights them roughly equally, but you should know which lever you're pulling.

## F1 and when not to use it

**F1** is the harmonic mean of precision and recall. It's a single number that punishes you for ignoring either dimension. It's better than accuracy when classes are imbalanced.

But F1 has a quiet flaw: it weights precision and recall equally, which is a value judgment baked into the math. If false positives cost you ten times more than false negatives (or vice versa), F1 lies to you. The fix is **Fβ**, which lets you weight one over the other. β = 2 favors recall; β = 0.5 favors precision.

For your project, F1 is probably fine to report — it's the convention, and your costs aren't wildly asymmetric. But say *why* you're using it, and consider reporting both precision and recall alongside, not instead.

## The threshold question (where most tutorials stop)

Here's what your trained classifier actually outputs: a number between 0 and 1. Call it the model's *score*. To get a binary prediction — yes or no — you compare the score to a *threshold*. By default this is 0.5. If score > 0.5, predict Threepenny.

But 0.5 is a convention, not a discovery. The threshold is a free parameter, and choosing it is part of your job, not the model's.

If you raise the threshold to 0.7, the model only predicts Threepenny when very confident. Precision goes up; recall goes down. You catch fewer real cases but make fewer false claims.

If you lower the threshold to 0.3, the opposite: recall up, precision down.

There is no "correct" threshold in the abstract. There's only the threshold that's correct for your use case — and choosing it intelligently is one of the most underappreciated skills in applied ML.

For your web app, the threshold doesn't just affect performance; it affects user experience. A 0.5 cutoff that returns a binary "yes / no" feels harsh. A continuous score with no threshold — "your piece scored 0.64" — feels meaningless without context. The interesting choice might be to show *both*: the score, and a calibrated interpretation of what that score means.

Which brings us to the deepest concept here.

## Calibration: what "75% confident" should mean

If your model says it's 75% confident that a piece is Threepenny, what does that mean?

In a well-calibrated model, it means exactly what it sounds like: out of all the pieces where the model said "75% Threepenny," approximately 75% of them really are. Confidence corresponds to frequency.

Most fine-tuned classifiers are **not** well calibrated. They tend to be overconfident — the model's "95% confident" predictions might only be right 80% of the time. This isn't a bug exactly; it's a known consequence of how cross-entropy loss interacts with deep networks. The numbers come out looking like probabilities, but they aren't probabilities in the strict statistical sense.

This matters for your web app. If you display "this piece is 92% Threepenny-like" and the underlying number is uncalibrated, you're lying to the user — even if accidentally. The lie compounds if users start making decisions based on those scores.

## Measuring calibration

Two tools:

**The reliability diagram (calibration curve).** Bin your test set predictions by score: 0-10%, 10-20%, etc. For each bin, compute the actual fraction of positive cases. Plot predicted confidence on the x-axis, actual frequency on the y-axis. A perfectly calibrated model lies on the y=x diagonal. Most models curve away from it — usually below the line in the high-confidence region (overconfidence).

**Brier score.** A single number that measures how close the model's probabilities are to the actual outcomes. Lower is better. Useful for comparing two models on the same data; less interpretable on its own. Use it alongside reliability diagrams, not instead.

`sklearn.calibration.calibration_curve` and `sklearn.metrics.brier_score_loss` both come standard.

## Fixing calibration: temperature scaling

If your model is uncalibrated, you can often fix it cheaply with **temperature scaling**. The technique: after training, fit a single scalar parameter T that divides the model's pre-softmax outputs (logits). When T > 1, the probabilities flatten — overconfident predictions become more humble. When T < 1, the opposite.

You fit T on the validation set by minimizing the negative log-likelihood. It's a one-parameter optimization that takes seconds. It doesn't change the model's *ranking* of inputs (so accuracy stays the same), only its confidence numbers. For most fine-tuned transformer classifiers, temperature scaling meaningfully improves calibration without harming any other metric.

A sketch of the implementation:

```python
import torch
import torch.nn.functional as F

def fit_temperature(logits, labels, max_iter=50):
    # logits: model outputs on validation set, shape (N, num_classes)
    # labels: true labels, shape (N,)
    temperature = torch.nn.Parameter(torch.ones(1) * 1.5)
    optimizer = torch.optim.LBFGS([temperature], lr=0.01, max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / temperature, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return temperature.item()
```

At inference time, divide your logits by the learned T before applying softmax. That's the whole technique. It's a small piece of code that gets disproportionate respect. Implementing it from scratch — even just once — is genuinely worth doing.

## ROC and precision-recall curves

These visualize the threshold trade-off across all possible thresholds.

**ROC curve** plots true positive rate against false positive rate as the threshold sweeps from 0 to 1. The area under the curve (AUC-ROC) summarizes overall discrimination ability, independent of threshold. AUC of 0.5 is random; 1.0 is perfect.

**Precision-recall curve** plots precision against recall as the threshold sweeps. Often more informative than ROC for imbalanced datasets.

Both are one line in scikit-learn. Include them in your writeup. They're the difference between "I report a number" and "I understand my model's behavior."

## Bringing this back to your web app

Here's what a serious evaluation looks like for your project. In your README and on your model card, report:

- Accuracy, with the trivial baseline alongside
- Precision and recall, separately
- F1, with a sentence about which way you'd shift it if costs were asymmetric
- A confusion matrix
- The PR curve (more useful than ROC for your case)
- A calibration plot, with the model both before and after temperature scaling
- The chosen threshold, and *why*

In the web app itself, decide whether to expose the raw score, a calibrated probability, a binary label, or some combination. There are reasonable choices in each direction; the indefensible choice is to expose the raw 0.5-threshold prediction with no awareness that the threshold is arbitrary.

A small UX suggestion that exercises everything in this document: show the user three things — (1) a calibrated probability with one decimal place, (2) a binary verdict using your chosen threshold, and (3) a small tooltip or "what does this mean?" link that explains the threshold was chosen to balance precision and recall on the validation set. That third element is what turns a toy into a tool. It also doubles as portfolio material: it demonstrates that you can communicate ML results to non-technical users without overstating them.

## What to put on your resume

Don't write "Fine-tuned a BERT classifier with 87% accuracy." Everyone writes that, and it tells the reader nothing about your competence.

Write something like: "Fine-tuned a DistilBERT classifier to distinguish house aesthetics across literary magazines; evaluated with precision/recall/F1 (0.84/0.79/0.81), calibrated via temperature scaling (Brier score reduced 0.18 → 0.11), and deployed as a Gradio app on HuggingFace Spaces."

The first sentence is interchangeable with a thousand other resumes. The second tells a careful reader that you know what you're doing — that you understand evaluation isn't a single number, that you've thought about probability calibration, and that you've shipped something real. In an interview, you'll have something concrete to talk about for thirty minutes.

## A short reading list

- *On Calibration of Modern Neural Networks* (Guo et al., 2017). The temperature scaling paper. Short, readable, foundational.
- *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets* (Saito & Rehmsmeier, 2015). Settles the ROC-vs-PR question for imbalanced data.
- The scikit-learn user guide on model evaluation. Free, well-written, and surprisingly deep. Read the calibration section in particular.

These three references will take you a weekend and put you ahead of most people who've trained a classifier.
