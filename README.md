# Preprocess Dataset for Lipreading

This repository contains preprocessing utilities for cleaning text labels in lipreading datasets, specifically designed for use with the MuAViC dataset in AV-HuBERT lipreading projects.

## Dataset Information

**MuAViC (Multilingual Audio-Visual Corpus)**
- **Paper**: [MuAViC: A Multilingual Audio-Visual Corpus for Robust Speech Recognition and Robust Speech-to-Text Translation](https://arxiv.org/abs/2303.00628)
- **GitHub**: https://github.com/facebookresearch/muavic
- **Description**: A multilingual audio-visual corpus for robust speech recognition and speech-to-text translation

## Purpose

This preprocessing pipeline removes punctuation from transcript labels to improve tokenization and model training for lipreading tasks. The cleaned labels are essential for:
- Training BPE (Byte-Pair Encoding) tokenizers
- Fine-tuning AV-HuBERT models
- Training LoRA adapters for lightweight model adaptation

## Files

- `preprocess_labels.py` - Main script for batch processing transcript files
- `text_utils.py` - Utility functions for inline text cleaning

## Usage

### Quick Demo

```bash
python preprocess_labels.py --demo
```

### Process Single File

```bash
python preprocess_labels.py --input train.de --output train.de.clean
```

### Process Entire Dataset

```bash
python preprocess_labels.py --dataset-path muavic_dataset --language de
```

This will process all splits (train, valid, test) and save cleaned files to `muavic_dataset/cleaned/`

### Custom Options

```bash
# Keep apostrophes in contractions (e.g., "don't" stays as "don't")
python preprocess_labels.py --dataset-path muavic_dataset --language de --keep-apostrophe

# Keep hyphens in compound words
python preprocess_labels.py --dataset-path muavic_dataset --language de --keep-hyphen

# Process specific splits only
python preprocess_labels.py --dataset-path muavic_dataset --language de --splits train valid
```

### Use in Python Code

```python
from text_utils import remove_punctuation, clean_transcript_batch

# Clean single text
text = "Hello, world!"
clean_text = remove_punctuation(text)  # Returns: "hello world"

# Clean multiple transcripts
transcripts = ["I don't know.", "Really?", "Yes!"]
clean_transcripts = clean_transcript_batch(transcripts)
# Returns: ["i dont know", "really", "yes"]
```

### Integration with Existing Dataset Code

You can integrate this into the existing dataset loader:

```python
from text_utils import remove_punctuation

# In your dataset class
def _load_data(self, manifest_path, transcript_path, max_frames):
    with open(transcript_path, 'r', encoding='utf-8') as f:
        # Clean transcripts on the fly
        transcripts = [remove_punctuation(line.strip()) for line in f.readlines()]
    # ... rest of the code
```

## Examples

### Before and After

| Original | Cleaned |
|----------|---------|
| `Hello, world!` | `hello world` |
| `I don't think so.` | `i dont think so` |
| `This is a test - right?` | `this is a test right` |
| `Wow! Amazing... isn't it?` | `wow amazing isnt it` |

## Project Context

This preprocessing is part of a Master's thesis project on lightweight adaptation of AV-HuBERT for lipreading:
- Uses visual-only data (no audio)
- Freezes pretrained AV-HuBERT weights
- Adds LoRA adapters for efficient fine-tuning
- Tests on multilingual MuAViC dataset

## Requirements

```
python >= 3.7
```

No external dependencies required for basic preprocessing. For the full project, see requirements in the main thesis repository.
