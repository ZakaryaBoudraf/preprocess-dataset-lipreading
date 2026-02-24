"""
Label Preprocessing Script for Lip Reading Dataset
Removes punctuation from transcripts for MuAViC dataset

Dataset: MuAViC (Multilingual Audio-Visual Corpus)
Paper: https://arxiv.org/abs/2303.00628
GitHub: https://github.com/facebookresearch/muavic
"""

import os
import re
import string
import argparse
from pathlib import Path
from typing import List, Optional


class LabelPreprocessor:
    """Preprocessor for removing punctuation from text labels."""
    
    def __init__(self, 
                 keep_apostrophe: bool = False,
                 keep_hyphen: bool = False,
                 additional_chars: Optional[str] = None):
        """
        Initialize the preprocessor.
        
        Args:
            keep_apostrophe: If True, keeps apostrophes in contractions (e.g., "don't")
            keep_hyphen: If True, keeps hyphens in compound words
            additional_chars: Additional characters to remove beyond standard punctuation
        """
        self.punctuation = string.punctuation
        
        # Optionally keep certain characters
        if keep_apostrophe:
            self.punctuation = self.punctuation.replace("'", "")
        if keep_hyphen:
            self.punctuation = self.punctuation.replace("-", "")
            
        # Add additional characters if specified
        if additional_chars:
            self.punctuation += additional_chars
            
        # Create translation table for efficient removal
        self.translator = str.maketrans('', '', self.punctuation)
    
    def clean_text(self, text: str) -> str:
        """
        Remove punctuation and normalize text.
        
        Args:
            text: Input text string
            
        Returns:
            Cleaned text string
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove punctuation
        text = text.translate(self.translator)
        
        # Normalize whitespace (replace multiple spaces with single space)
        text = re.sub(r'\s+', ' ', text)
        
        # Strip leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def process_file(self, input_path: str, output_path: str) -> int:
        """
        Process a single transcript file.
        
        Args:
            input_path: Path to input transcript file
            output_path: Path to output cleaned transcript file
            
        Returns:
            Number of lines processed
        """
        with open(input_path, 'r', encoding='utf-8') as f_in:
            lines = f_in.readlines()
        
        cleaned_lines = [self.clean_text(line) for line in lines]
        
        with open(output_path, 'w', encoding='utf-8') as f_out:
            for line in cleaned_lines:
                f_out.write(line + '\n')
        
        return len(cleaned_lines)
    
    def process_dataset(self, 
                       base_path: str, 
                       language: str,
                       output_base_path: Optional[str] = None,
                       splits: List[str] = ['train', 'valid', 'test']) -> dict:
        """
        Process all transcript files for a given language in MuAViC dataset.
        
        Args:
            base_path: Base path to MuAViC dataset (e.g., 'muavic_dataset')
            language: Language code (e.g., 'de', 'en', 'fr')
            output_base_path: Base path for output files (if None, creates 'cleaned' folder)
            splits: List of dataset splits to process
            
        Returns:
            Dictionary with statistics about processed files
        """
        if output_base_path is None:
            output_base_path = os.path.join(base_path, 'cleaned')
        
        os.makedirs(output_base_path, exist_ok=True)
        
        stats = {}
        
        for split in splits:
            input_file = os.path.join(base_path, language, f'{split}.{language}')
            
            if not os.path.exists(input_file):
                print(f"Warning: {input_file} not found. Skipping...")
                continue
            
            # Create output filename
            output_file = os.path.join(output_base_path, f'{split}.{language}.clean')
            
            # Process the file
            num_lines = self.process_file(input_file, output_file)
            
            stats[split] = {
                'input_file': input_file,
                'output_file': output_file,
                'num_lines': num_lines
            }
            
            print(f"Processed {split}: {num_lines} lines")
            print(f"  Input:  {input_file}")
            print(f"  Output: {output_file}")
        
        return stats


def demonstrate_preprocessing(sample_texts: List[str]):
    """Demonstrate preprocessing on sample texts."""
    preprocessor = LabelPreprocessor()
    
    print("\n" + "="*60)
    print("PREPROCESSING DEMONSTRATION")
    print("="*60)
    
    for i, text in enumerate(sample_texts, 1):
        cleaned = preprocessor.clean_text(text)
        print(f"\n{i}. Original: {text}")
        print(f"   Cleaned:  {cleaned}")


def main():
    parser = argparse.ArgumentParser(
        description='Preprocess labels for lip reading by removing punctuation'
    )
    parser.add_argument(
        '--input',
        type=str,
        help='Path to input transcript file'
    )
    parser.add_argument(
        '--output',
        type=str,
        help='Path to output cleaned transcript file'
    )
    parser.add_argument(
        '--dataset-path',
        type=str,
        help='Base path to MuAViC dataset (for batch processing)'
    )
    parser.add_argument(
        '--language',
        type=str,
        default='de',
        help='Language code (default: de)'
    )
    parser.add_argument(
        '--splits',
        nargs='+',
        default=['train', 'valid', 'test'],
        help='Dataset splits to process (default: train valid test)'
    )
    parser.add_argument(
        '--keep-apostrophe',
        action='store_true',
        help='Keep apostrophes in contractions'
    )
    parser.add_argument(
        '--keep-hyphen',
        action='store_true',
        help='Keep hyphens in compound words'
    )
    parser.add_argument(
        '--demo',
        action='store_true',
        help='Run demonstration with sample texts'
    )
    
    args = parser.parse_args()
    
    # Run demonstration if requested
    if args.demo:
        sample_texts = [
            "Hello, world!",
            "I don't think so.",
            "This is a test - with punctuation?",
            "Wow! Amazing... right?",
            "Das ist ein Test, oder?",
        ]
        demonstrate_preprocessing(sample_texts)
        return
    
    # Initialize preprocessor
    preprocessor = LabelPreprocessor(
        keep_apostrophe=args.keep_apostrophe,
        keep_hyphen=args.keep_hyphen
    )
    
    # Process single file
    if args.input and args.output:
        print(f"Processing single file...")
        num_lines = preprocessor.process_file(args.input, args.output)
        print(f"✓ Processed {num_lines} lines")
        print(f"  Output saved to: {args.output}")
    
    # Process entire dataset
    elif args.dataset_path:
        print(f"Processing MuAViC dataset...")
        print(f"  Language: {args.language}")
        print(f"  Splits: {', '.join(args.splits)}")
        print()
        
        stats = preprocessor.process_dataset(
            base_path=args.dataset_path,
            language=args.language,
            splits=args.splits
        )
        
        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)
        total_lines = sum(s['num_lines'] for s in stats.values())
        print(f"Total lines processed: {total_lines}")
        print(f"Files created: {len(stats)}")
    
    else:
        parser.print_help()
        print("\n" + "="*60)
        print("QUICK START EXAMPLES:")
        print("="*60)
        print("\n1. Run demonstration:")
        print("   python preprocess_labels.py --demo")
        print("\n2. Process single file:")
        print("   python preprocess_labels.py --input train.de --output train.de.clean")
        print("\n3. Process entire dataset:")
        print("   python preprocess_labels.py --dataset-path muavic_dataset --language de")


if __name__ == '__main__':
    main()
