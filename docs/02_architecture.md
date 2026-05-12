# Project Architecture: Where Each Piece Lives

This document describes how the project's moving parts fit together — what runs where, why, and how to keep your costs at zero beyond your Colab Pro subscription. Written for someone who can program in Python but hasn't trained a model before.

## The pipeline at a glance

Five stages, roughly in order:

1. **Data preparation** — converting your scraped JSON files plus the negative-class corpus into a clean, split, tokenizer-ready dataset.
2. **Training** — running the fine-tune on a GPU.
3. **Evaluation** — measuring how well the model actually works.
4. **Model storage** — saving the trained model somewhere persistent and shareable.
5. **Deployment** — wrapping the model in a web interface anyone can use.

Each stage has a natural home in the toolchain.

```
┌─────────────────────┐
│  Local machine /    │  ← Stage 1: data prep, runs locally or on Colab.
│  Google Drive       │      Final dataset lives in Drive.
└──────────┬──────────┘
           │
           ↓
┌─────────────────────┐
│  Google Colab Pro   │  ← Stage 2: training on A100/L4 GPU.
│  (A100 or L4 GPU)   │      Stage 3: evaluation on test set.
└──────────┬──────────┘
           │
           ↓
┌─────────────────────┐
│  HuggingFace Hub    │  ← Stage 4: trained model lives here.
│  (free, public)     │      Versioned, downloadable, shareable.
└──────────┬──────────┘
           │
           ↓
┌─────────────────────┐
│  HuggingFace Spaces │  ← Stage 5: web app, free CPU tier.
│  (free CPU tier)    │      Gradio interface.
└─────────────────────┘
```

Total spend: $0 above your existing Colab Pro.

## Stage 1: Data preparation

This is the unglamorous part that determines everything. You can do this work locally on your laptop (if your scraped corpus fits in memory, which it surely does — 1000 pieces of prose is a few megabytes) or in a Colab notebook. Either works.

**What lives here:**
- Reading the scraped JSON files
- Stripping bylines, magazine names, normalizing punctuation
- Splitting into train/val/test
- Saving the splits as a HuggingFace `Dataset` or as CSV/parquet files

**Where to store the output:** Google Drive, in a project folder. Drive mounts into Colab with two lines of code, so anything you put there is available from training notebooks without re-uploading.

```python
from google.colab import drive
drive.mount('/content/drive')
```

After this, `/content/drive/MyDrive/threepenny-classifier/data/` is just a normal directory you can read and write from your notebook.

**Tools:** `pandas` or `polars` for the data manipulation, `datasets` (from HuggingFace) for the final structured format. The `datasets` library has nice features — memory-mapping, automatic caching, integration with the rest of the HF stack — that make it worth using even though pandas could do the job alone.

## Stage 2: Training

This runs on Colab. Colab Pro gives you access to better GPUs than the free tier, but the assignment is non-deterministic — sometimes you get an A100 (fast, lots of memory), sometimes an L4 (also good), sometimes a T4 (slower but workable). For your project, any of these will be fine. A DistilBERT or RoBERTa classifier on 1000 pieces will train in well under an hour on any of them.

**What runs here:**
- Loading the pretrained model (DistilBERT, RoBERTa, or DeBERTa) from HuggingFace
- Tokenizing your data with the matching tokenizer
- Running the training loop — usually 3-5 epochs at most for text classification on a dataset this size
- Saving checkpoints to Drive periodically

**Tools:** `transformers` for the model, `datasets` for the data, `accelerate` under the hood to handle GPU stuff, and the `Trainer` API which packages all of this into a clean interface. You don't have to write a training loop from scratch (though you can, and it's instructive).

**The Colab gotchas:**

- *Sessions die.* Colab notebooks disconnect after a few hours of idle time or after 12-24 hours regardless. If you lose the runtime, the model in memory is gone. **Save checkpoints to Drive, not just to local Colab storage.** The local `/content/` directory evaporates with the session.
- *GPU assignment varies.* Don't write code that assumes a specific GPU. Use `torch.cuda.is_available()` and let the framework handle it.
- *Disk is small.* Colab gives you ~100GB of local disk that vanishes when the session ends. Drive is the persistence layer.
- *Don't leave it running overnight unnecessarily.* Colab Pro has compute units that deplete; idle GPU time costs you the same as working time.

A good pattern: one notebook for data prep, one for training, one for evaluation, one for inference. Keep them small and resumable. Each notebook should be able to start from "I just logged into Colab and have nothing in memory" — meaning it loads everything it needs from Drive or HF Hub.

## Stage 3: Evaluation

Still on Colab, ideally in a separate notebook from training so you don't accidentally re-train when you only want to evaluate. Load the saved checkpoint from Drive, run it against the test set you've been keeping in its envelope, and compute the metrics that matter. (For which metrics matter, see the evaluation document.)

**Save the evaluation results** — predictions, probabilities, confusion matrices — to Drive as well. You'll want them for the writeup, and you'll want to compare different runs.

## Stage 4: Model storage on HuggingFace Hub

Once you have a model you're happy with, push it to the HuggingFace Hub. This is free for public models, gives you versioning, makes the model loadable from anywhere with two lines of code, and gives your project a real URL you can put on your resume.

```python
model.push_to_hub("your-username/threepenny-classifier")
tokenizer.push_to_hub("your-username/threepenny-classifier")
```

You'll need a free HF account and an access token (set it in Colab as a secret via the key icon in the left sidebar). The model card — the README on the Hub page — is where you write a brief description of what the model is, what it was trained on, its limitations, and its metrics. Take this seriously: it's the public face of the project and the thing recruiters will actually click on. Include the dataset description, the metrics, the threshold you chose, a note about calibration, and an honest "limitations" section.

## Stage 5: Deployment on HuggingFace Spaces

Spaces is HuggingFace's free hosting for ML demos. The free tier is a CPU-only container with 16GB of RAM, which is more than enough to run a DistilBERT classifier at interactive speed (a few hundred milliseconds per inference, plenty fast for a web form).

You write a small Python script using Gradio (a UI library specifically designed for ML demos) that loads your model from the Hub and exposes a text input. Push that script to a Space, and you get a hosted URL like `huggingface.co/spaces/your-username/threepenny-detector`.

The Gradio script is tiny — twenty or thirty lines. Something like:

```python
import gradio as gr
from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="your-username/threepenny-classifier"
)

def classify(text):
    result = classifier(text)[0]
    return {result["label"]: result["score"]}

gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=20, label="Paste your piece here"),
    outputs=gr.Label(label="House style match"),
    title="Threepenny-ish?",
    description="A classifier for literary house aesthetics."
).launch()
```

Drop this in an `app.py` file at the root of your Space repo and it just works. The Space rebuilds automatically when you push.

## Project file layout

A clean layout makes the project easier to come back to in three months:

```
threepenny-classifier/
├── data/
│   ├── raw/
│   │   ├── threepenny/         # your scraped JSONs
│   │   └── negatives/          # other magazines
│   └── processed/
│       ├── train.parquet
│       ├── val.parquet
│       └── test.parquet
├── notebooks/
│   ├── 01_data_prep.ipynb
│   ├── 02_train.ipynb
│   ├── 03_evaluate.ipynb
│   └── 04_inference_demo.ipynb
├── models/
│   └── checkpoints/            # synced to Drive
├── space/
│   ├── app.py                  # Gradio app
│   └── requirements.txt
└── README.md
```

The Drive version mirrors this; you'll spend most of your time in `/content/drive/MyDrive/threepenny-classifier/`.

## Reproducibility

Three things to do that future-you will thank present-you for:

1. **Set random seeds.** `torch.manual_seed(42)`, `numpy.random.seed(42)`, `random.seed(42)`. Without these, you'll get slightly different results every run and won't know whether a change improved things or you got lucky.
2. **Pin library versions.** When you find a setup that works, `pip freeze > requirements.txt` and commit it. HF and PyTorch both release breaking changes occasionally.
3. **Log everything.** At minimum, write the hyperparameters and final metrics of each training run to a JSON file. If you want to go further, use Weights & Biases (free tier) or TensorBoard. For a project this size, a simple JSON log is fine and won't get in the way.

## The first-run checklist

Before your first training run:

- [ ] Drive mounted and project folder exists
- [ ] Train/val/test files saved to Drive
- [ ] HuggingFace account created, token saved as Colab secret
- [ ] GPU runtime selected (Runtime → Change runtime type → GPU)
- [ ] You can load the pretrained model in a notebook without errors
- [ ] You can run one training step without errors
- [ ] You have a plan for what to do when the Colab session dies

That last one matters more than it sounds. The standard answer is: every training script should save a checkpoint to Drive at the end of each epoch, and be able to resume from the latest checkpoint at startup. The `Trainer` API handles most of this for you if you set the right arguments.
