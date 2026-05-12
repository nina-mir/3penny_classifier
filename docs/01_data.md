# Building the Dataset

The classifier project lives or dies on the negative class. Your 500-600 Threepenny pieces are the easy half: they're already there, already labeled by being there. The work — both intellectual and practical — is deciding what the model has to distinguish them *from*. That choice silently determines what your classifier actually learns. Different negative classes produce different classifiers wearing the same name.

## What "negative class" means

In binary classification you're teaching a model a contrast. Label 1 is Threepenny; label 0 is everything else. But "everything else" is infinite, and the model can only learn from what you show it. If you show it grocery lists as the negative class, it will learn to distinguish literary prose from grocery lists — a task it would have aced before training. The pretraining already taught it that. You'd be wasting the run.

The principle: **the negative class defines what the classifier is allowed to mean.** Choose carefully.

## Three tiers of negatives

### Tier 1: Easy negatives (random web text)

Pull from Common Crawl, Reddit, news headlines, Wikipedia. Mix freely.

*Pros:* Trivial to gather. Will produce a 99%+ accuracy model that demos beautifully on a slide.

*Cons:* Learns nothing useful. The model will fixate on surface features — Reddit's posting conventions, Wikipedia's neutral register, news lede structures. It will tell you that a piece of literary writing isn't a Reddit post, which you already knew. Worse, it will fail the moment someone pastes in *any* careful prose, including their grandmother's letters, marking them "Threepenny-like" by default.

*Verdict:* Skip. Unless you want to demonstrate the failure mode in a writeup, in which case it's a useful contrast to Tier 2.

### Tier 2: Genre-matched negatives (other literary magazines)

Pull comparable pieces from Paris Review, n+1, Granta, Harper's, The Yale Review, Kenyon Review, A Public Space, Conjunctions, McSweeney's. Aim for similar essay/fiction/poetry distribution to your Threepenny set.

*Pros:* Now the classifier has to learn what makes Threepenny *specifically* Threepenny rather than "literary writing in general." The signal is real and recoverable. Editors at different magazines really do have detectable house aesthetics. Wendy Lesser's taste is not Lorin Stein's taste is not Christian Lorentzen's taste. Your model can pick this up if the data is clean.

*Cons:* Accuracy will be lower — probably 70-85% — and it should be. If you score 99% here, you've leaked something (more on that below). Lower accuracy is the price of a more honest classifier.

*Verdict:* This is the project. The interesting one. The one worth shipping.

### Tier 3: Hard negatives (workshop drafts, smaller magazines, Substack literary writers)

Pieces from MFA program journals, mid-tier magazines, literary Substacks, published-but-not-prestigious work.

*Pros:* Forces fine-grained discrimination. If a model can separate Threepenny from a competent MFA piece that wasn't quite accepted, that's a substantively interesting tool.

*Cons:* Hard to gather cleanly at scale. The label boundary is genuinely fuzzy — some Substack writers will eventually publish at Threepenny; some Threepenny contributors started in workshop journals. You'll be teaching the model a distinction that doesn't fully exist, which can hurt calibration. Best treated as a *follow-up* once the genre-matched baseline works.

*Verdict:* Phase 2.

## A practical recommendation

Start with Tier 2. Aim for roughly balanced classes: if you have 550 Threepenny pieces, gather around 500-600 negative pieces drawn from 5-6 other magazines, roughly 100 each. Avoid letting any single magazine dominate the negative class, or you'll secretly train a Threepenny-vs-Paris-Review classifier wearing the name "Threepenny detector."

Within each magazine, sample across years if possible. Editorial taste drifts over time; a 1995 Granta is not a 2023 Granta. If your Threepenny corpus spans 1996-2024, your negative class should span a comparable window.

## Splits

You need three subsets: training, validation, test.

**Training (~70%)** is what the model learns from. Updates happen here.

**Validation (~15%)** is what you check during training to tune things — learning rate, number of epochs, whether to stop early. The model never trains on this, but you do *select* based on it, which means information leaks into your choices over time. Validation results are honest but not pristine.

**Test (~15%)** is touched once, at the end. Sealed in an envelope until the project is done. This is your one shot at an unbiased estimate of how the model performs in the wild. If you peek at the test set during development — even just to see "how it's doing" — that number stops meaning what you want it to mean.

A clean way to enforce this: split your data immediately after gathering, write the test set to a separate file, and *don't load it* until the very end. Make it inconvenient to access. Sounds silly; works.

### Stratification

When you split, do it *stratified* — meaning each split should have roughly the same class balance as the whole dataset. If your overall data is 52% Threepenny / 48% other, every split should look like that. `sklearn.model_selection.train_test_split` has a `stratify=` argument for exactly this. Use it.

Also consider stratifying by genre within class. If 60% of your Threepenny pieces are essays, 30% fiction, 10% poetry, the splits should preserve that distribution. Otherwise you risk training on essays and testing on poetry, or vice versa — and the model's reported test accuracy stops describing the population it will see in deployment.

## Class balance

If your classes are within 60/40 of each other, you can mostly ignore imbalance. If they're more skewed — say 80/20 — you need to either:

- Resample (oversample the minority class or undersample the majority)
- Use class weights in the loss function (a single line in most training scripts)
- Be very careful which metric you report (accuracy becomes meaningless)

For the genre-matched version, you should be able to gather balanced classes, so this won't be a major issue. Note it in your writeup anyway — it shows you thought about it.

## Leakage: the silent project-killer

Leakage is when something in the data trivially identifies the class, and your model finds it before it finds anything interesting. If your accuracy is above 95% on the first try, suspect leakage before celebrating.

Common sources for your project:

- **Author names** in the text or metadata. Wendy Lesser writes editorials *in* Threepenny. If "Wendy Lesser" appears anywhere in your training data with the Threepenny label, the model will learn her name as a perfect predictor.
- **Magazine names** in headers, footers, citations, or "originally published in" lines. Search aggressively. A single stray "—The Threepenny Review" at the bottom of one piece is enough to teach the model a shortcut.
- **Issue numbers, dates, volume markers.**
- **Typographic conventions.** Each magazine has house style: em-dash spacing, quotation mark style (curly vs straight), section break glyphs, footnote formatting. A model can learn "this magazine uses spaced em-dashes" and stop there. Normalize aggressively: convert all punctuation to a single canonical form before training.
- **URLs, bylines, contributor bios, copyright lines.** Strip them all.
- **Title formatting.** If Threepenny titles tend to be lowercase and Paris Review titles tend to be title-cased, you've encoded the magazine in the title. Either strip titles or normalize their casing.

After cleaning, eyeball at least 30 random samples per class manually. Read them. If you can guess the source magazine from a 50-word excerpt with no name in it, the model probably can too — but you want it guessing from *style*, not from artifacts.

## A pre-training checklist

Before you click run on the first training job:

- [ ] Test set is split off and stored separately
- [ ] Splits are stratified by class (and ideally by genre)
- [ ] All bylines, magazine names, and issue metadata stripped
- [ ] Punctuation normalized to a single canonical form
- [ ] Titles handled (stripped or normalized)
- [ ] Class balance documented; weights or resampling configured if needed
- [ ] You have read ~30 random samples per class and confirmed no obvious tells remain
- [ ] You have a random baseline: what accuracy would you get by always predicting the majority class? (This is the floor; anything worse and your model is actively bad.)
- [ ] You have a heuristic baseline: what accuracy do you get from a simple TF-IDF + logistic regression? (This is the bar to beat; if your fine-tuned transformer can't beat it, something is wrong.)

The TF-IDF baseline is worth fifteen minutes of work and tells you whether the deep learning model is doing anything the simple model couldn't. Often it isn't. Either way, you've learned something — and a writeup that compares the two is more honest and more interesting than one that reports the transformer's number alone.
