"""
Preprocess MuAViC Dataset for AV-HuBERT LoRA Adaptation Project

This script preprocesses the German (or other language) transcripts from the MuAViC
dataset by removing punctuation. The cleaned transcripts are then used for training
the BPE tokenizer and the LoRA-adapted AV-HuBERT model.

Usage:
    python preprocess_muavic_for_thesis.py

This will:
1. Clean the transcript files (train, valid, test)
2. Create a new tokenizer with cleaned data
3. Save cleaned files for use in training
"""

import os
import sys
from pathlib import Path
from text_utils import remove_punctuation
import sentencepiece as spm


# === CONFIGURATION (matches your thesis project) ===
LANG = 'de'
BASE_PATH = r'C:\Study\Thesis\muavic_dataset'  # Update this path to your dataset location
VOCAB_PATH = 'vocabs_cleaned'
VOCAB_SIZE = 1000
MODEL_PREFIX = f'spm_{LANG}_{VOCAB_SIZE}_clean'
SPLITS = ['train', 'valid', 'test']


def clean_transcript_file(input_path, output_path):
    """
    Clean a single transcript file by removing punctuation.
    
    Args:
        input_path: Path to original transcript file
        output_path: Path to save cleaned transcript file
    
    Returns:
        Number of lines processed
    """
    print(f"Processing: {input_path}")
    
    if not os.path.exists(input_path):
        print(f"  ⚠️  File not found: {input_path}")
        return 0
    
    with open(input_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Clean each line
    cleaned_lines = [remove_punctuation(line.strip()) for line in lines]
    
    # Save cleaned file
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        for line in cleaned_lines:
            f.write(line + '\n')
    
    print(f"  ✓ Saved: {output_path}")
    print(f"  ✓ Lines processed: {len(cleaned_lines)}")
    
    return len(cleaned_lines)


def preprocess_all_splits():
    """Preprocess all dataset splits (train, valid, test)."""
    print("\n" + "="*70)
    print("PREPROCESSING MUAVIC TRANSCRIPTS")
    print("="*70)
    print(f"Language: {LANG}")
    print(f"Dataset path: {BASE_PATH}")
    print(f"Splits: {', '.join(SPLITS)}")
    print()
    
    total_lines = 0
    processed_files = []
    
    for split in SPLITS:
        # Input file: e.g., muavic_dataset/de/train.de
        input_file = os.path.join(BASE_PATH, LANG, f'{split}.{LANG}')
        
        # Output file: e.g., muavic_dataset/de_cleaned/train.de
        output_dir = os.path.join(BASE_PATH, f'{LANG}_cleaned')
        output_file = os.path.join(output_dir, f'{split}.{LANG}')
        
        # Process the file
        num_lines = clean_transcript_file(input_file, output_file)
        total_lines += num_lines
        
        if num_lines > 0:
            processed_files.append((split, input_file, output_file, num_lines))
        
        print()
    
    return processed_files, total_lines


def train_tokenizer_on_cleaned_data(train_file_path):
    """
    Train a new BPE tokenizer on the cleaned training data.
    
    Args:
        train_file_path: Path to cleaned training transcript file
    """
    print("\n" + "="*70)
    print("TRAINING TOKENIZER ON CLEANED DATA")
    print("="*70)
    
    if not os.path.exists(train_file_path):
        print(f"❌ Training file not found: {train_file_path}")
        return False
    
    os.makedirs(VOCAB_PATH, exist_ok=True)
    
    # Prepare corpus
    full_corpus_path = os.path.join(VOCAB_PATH, f'corpus_{LANG}_clean.txt')
    
    print(f"Preparing corpus: {full_corpus_path}")
    with open(train_file_path, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f]
    
    with open(full_corpus_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    
    print(f"Corpus lines: {len(lines)}")
    
    # Train tokenizer
    cmd = (
        f"--input={full_corpus_path} "
        f"--model_prefix={os.path.join(VOCAB_PATH, MODEL_PREFIX)} "
        f"--vocab_size={VOCAB_SIZE} "
        f"--model_type=unigram "
        f"--character_coverage=1.0 "
        f"--pad_id=0 --bos_id=1 --eos_id=2 --unk_id=3 "
    )
    
    print(f"\nTraining tokenizer...")
    print(f"  Vocab size: {VOCAB_SIZE}")
    print(f"  Model type: unigram")
    
    spm.SentencePieceTrainer.Train(cmd)
    
    model_path = os.path.join(VOCAB_PATH, MODEL_PREFIX + '.model')
    print(f"\n✓ Tokenizer saved: {model_path}")
    
    # Test the tokenizer
    sp = spm.SentencePieceProcessor()
    sp.load(model_path)
    
    print(f"\nTokenizer info:")
    print(f"  Vocab size: {sp.get_piece_size()}")
    print(f"  PAD: {sp.id_to_piece(0)} (id=0)")
    print(f"  BOS: {sp.id_to_piece(1)} (id=1)")
    print(f"  EOS: {sp.id_to_piece(2)} (id=2)")
    print(f"  UNK: {sp.id_to_piece(3)} (id=3)")
    
    # Test encoding
    test_text = "das ist ein test"
    tokens = sp.encode_as_pieces(test_text)
    ids = sp.encode_as_ids(test_text)
    
    print(f"\nTest encoding:")
    print(f"  Text: '{test_text}'")
    print(f"  Tokens: {tokens}")
    print(f"  IDs: {ids}")
    
    return True


def generate_summary(processed_files):
    """Generate a summary of the preprocessing."""
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    print(f"\nProcessed files:")
    for split, input_file, output_file, num_lines in processed_files:
        print(f"\n  {split.upper()}:")
        print(f"    Input:  {input_file}")
        print(f"    Output: {output_file}")
        print(f"    Lines:  {num_lines}")
    
    total = sum(num_lines for _, _, _, num_lines in processed_files)
    print(f"\n  TOTAL LINES: {total}")
    
    print("\n" + "="*70)
    print("NEXT STEPS")
    print("="*70)
    print("\n1. Use cleaned transcripts in your dataset loader:")
    print(f"   transcript_path = '{os.path.join(BASE_PATH, f'{LANG}_cleaned', 'train.' + LANG)}'")
    
    print("\n2. Use the new tokenizer:")
    print(f"   tokenizer_path = '{os.path.join(VOCAB_PATH, MODEL_PREFIX)}.model'")
    
    print("\n3. Update your training script to use cleaned data:")
    print("   - Change BASE_PATH or add cleaned data paths")
    print("   - Update tokenizer path in model configuration")
    
    print("\n4. Retrain the model with cleaned labels")
    
    print("\n" + "="*70)


def main():
    """Main preprocessing pipeline."""
    print("\n")
    print("╔" + "═"*68 + "╗")
    print("║" + " "*8 + "MuAViC Dataset Preprocessing for AV-HuBERT LoRA" + " "*12 + "║")
    print("╚" + "═"*68 + "╝")
    
    # Step 1: Preprocess all transcript files
    processed_files, total_lines = preprocess_all_splits()
    
    if not processed_files:
        print("\n❌ No files were processed. Please check the BASE_PATH setting.")
        print(f"   Current BASE_PATH: {BASE_PATH}")
        print(f"   Expected files: {LANG}/train.{LANG}, {LANG}/valid.{LANG}, {LANG}/test.{LANG}")
        return
    
    # Step 2: Train tokenizer on cleaned data
    train_file = None
    for split, _, output_file, _ in processed_files:
        if split == 'train':
            train_file = output_file
            break
    
    if train_file:
        success = train_tokenizer_on_cleaned_data(train_file)
        if not success:
            print("\n⚠️  Tokenizer training failed or was skipped")
    else:
        print("\n⚠️  No training file found, skipping tokenizer training")
    
    # Step 3: Generate summary
    generate_summary(processed_files)


if __name__ == '__main__':
    # Check if base path exists
    if not os.path.exists(BASE_PATH):
        print(f"\n⚠️  WARNING: Dataset path does not exist: {BASE_PATH}")
        print("\nPlease update the BASE_PATH variable in this script to point to your MuAViC dataset.")
        print("\nExpected structure:")
        print(f"  {BASE_PATH}/")
        print(f"    {LANG}/")
        print(f"      train.{LANG}")
        print(f"      valid.{LANG}")
        print(f"      test.{LANG}")
        print(f"      video/")
        print(f"        train/")
        print(f"        valid/")
        print(f"        test/")
        
        response = input("\nDo you want to proceed anyway? (y/n): ")
        if response.lower() != 'y':
            print("Exiting...")
            sys.exit(0)
    
    main()
