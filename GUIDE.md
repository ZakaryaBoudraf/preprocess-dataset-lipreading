# Text Preprocessing for Lipreading - Quick Reference

## Dataset Information

**Dataset:** MuAViC (Multilingual Audio-Visual Corpus)
- **Paper:** https://arxiv.org/abs/2303.00628
- **GitHub:** https://github.com/facebookresearch/muavic
- **Download:** Follow instructions at the GitHub repository above

The MuAViC dataset contains multilingual audio-visual data with synchronized transcripts. It includes:
- Multiple languages (Arabic, German, Greek, English, Spanish, French, Italian, Portuguese, Russian)
- Video recordings with speakers
- Transcribed text with punctuation
- Train/Valid/Test splits

## Files in This Repository

| File | Description |
|------|-------------|
| `preprocess_labels.py` | Main CLI tool for batch preprocessing |
| `text_utils.py` | Utility functions for inline use |
| `example_integration.py` | Shows how to integrate with dataset loaders |
| `test_preprocessing.py` | Comprehensive tests and demonstrations |
| `preprocess_muavic_for_thesis.py` | Ready-to-use script for thesis project |

## Quick Start

### 1. Test the preprocessing
```bash
python test_preprocessing.py
```

### 2. Preprocess your thesis dataset
Edit `preprocess_muavic_for_thesis.py` to set your dataset path:
```python
BASE_PATH = r'C:\Study\Thesis\muavic_dataset'  # Your actual path
```

Then run:
```bash
python preprocess_muavic_for_thesis.py
```

### 3. Use in your code
```python
from text_utils import remove_punctuation

# Clean a single text
clean_text = remove_punctuation("Hello, world!")

# Clean a batch
transcripts = ["I don't know.", "Really?", "Yes!"]
cleaned = [remove_punctuation(t) for t in transcripts]
```

## What Gets Removed

All standard punctuation is removed by default:
- Periods: . 
- Commas: ,
- Question marks: ?
- Exclamation marks: !
- Apostrophes: '
- Quotation marks: " "
- Hyphens: -
- Parentheses: ( )
- Brackets: [ ]
- Colons/Semicolons: : ;
- And more...

### Options
- `keep_apostrophe=True` - Keeps apostrophes (for "don't", "it's", etc.)
- `keep_hyphen=True` - Keeps hyphens (for "well-known", etc.)

## Integration with Thesis Project

Your current thesis project uses these files:
- `dataset_bpe_s2s.py` - Dataset loader
- `01_create_tokenizer_s2s.py` - Tokenizer creation
- `train_hierarchical_decoderlight.py` - Training script

### Recommended Workflow

1. **Preprocess transcripts:**
   ```bash
   python preprocess_muavic_for_thesis.py
   ```

2. **Update dataset paths** in your training scripts to use cleaned data:
   ```python
   transcript_path = 'muavic_dataset/de_cleaned/train.de'
   ```

3. **Train new tokenizer** on cleaned data (automatically done by the script above)

4. **Update model training** to use the new tokenizer:
   ```python
   VOCAB_DIR = 'vocabs_cleaned'
   tokenizer_path = f'{VOCAB_DIR}/spm_de_1000_clean.model'
   ```

## Why Remove Punctuation?

For lipreading/visual speech recognition:
1. **Punctuation is not visible** - You can't "see" punctuation marks on lips
2. **Tokenization efficiency** - BPE works better without punctuation noise
3. **Model focus** - Helps the model focus on actual speech content
4. **Performance** - Often improves WER (Word Error Rate)

## Troubleshooting

### File not found
- Check `BASE_PATH` in `preprocess_muavic_for_thesis.py`
- Ensure dataset structure matches expected format:
  ```
  muavic_dataset/
    de/
      train.de
      valid.de
      test.de
  ```

### Import errors
- Make sure `text_utils.py` is in the same directory
- Or install this as a package: `pip install -e .`

### Tokenizer training fails
- Install sentencepiece: `pip install sentencepiece`
- Check that cleaned training file exists and has content

## Example Output

**Before preprocessing:**
```
Das ist ein Test, oder?
Können Sie mir helfen, bitte!
Ich verstehe nicht...
```

**After preprocessing:**
```
das ist ein test oder
können sie mir helfen bitte
ich verstehe nicht
```

## Support

For issues specific to:
- **MuAViC dataset**: Check https://github.com/facebookresearch/muavic/issues
- **AV-HuBERT**: Check https://github.com/facebookresearch/av_hubert
- **This preprocessing**: Review the test files and examples

## License

This preprocessing code is provided as-is for research purposes.
