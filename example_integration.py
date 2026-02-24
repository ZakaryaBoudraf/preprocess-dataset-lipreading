"""
Example: How to integrate text preprocessing with the existing dataset code.
This shows how to modify the dataset loader to use cleaned labels.
"""

import os
import cv2
import torch
import sentencepiece as spm
import pandas as pd
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from torchvision import transforms

# Import the preprocessing utility
from text_utils import remove_punctuation


class LipReadingDatasetBPE_WithCleaning(Dataset):
    """
    Modified version of LipReadingDatasetBPE that automatically cleans transcripts
    by removing punctuation during data loading.
    """
    
    def __init__(self, manifest_path, transcript_path, tokenizer_path, base_path, 
                 lang, split, max_frames=400, clean_text=True):
        """
        Args:
            manifest_path: Path to manifest file
            transcript_path: Path to transcript file
            tokenizer_path: Path to BPE tokenizer model
            base_path: Base path to video files
            lang: Language code
            split: Dataset split (train/valid/test)
            max_frames: Maximum number of frames to load
            clean_text: Whether to remove punctuation from transcripts
        """
        self.base_path = base_path
        self.lang = lang
        self.split = split
        self.clean_text = clean_text

        # 1. Load BPE Tokenizer
        self.sp = spm.SentencePieceProcessor()
        if not self.sp.load(tokenizer_path):
            raise FileNotFoundError(f"Tokenizer not found at: {tokenizer_path}")

        print(f"[*] Tokenizer loaded. Vocab Size: {self.sp.get_piece_size()}")

        # 2. Load Data
        self.samples = self._load_data(manifest_path, transcript_path, max_frames)

        # 3. Video Transformations (Standard AV-HuBERT)
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.CenterCrop(88),
            transforms.Grayscale(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.421], std=[0.165])
        ])

    def _load_data(self, manifest_path, transcript_path, max_frames):
        """Load and preprocess data with optional text cleaning."""
        print("Loading manifest...")
        manifest_df = pd.read_csv(manifest_path, sep='\t', header=None, 
                                   names=['id', 'x', 'y', 'n_frames', 'z'])
        
        with open(transcript_path, 'r', encoding='utf-8') as f:
            transcripts_raw = [line.strip() for line in f.readlines()]
        
        # Clean transcripts if enabled
        if self.clean_text:
            print("Cleaning transcripts (removing punctuation)...")
            transcripts = [remove_punctuation(t) for t in transcripts_raw]
        else:
            transcripts = [t.lower() for t in transcripts_raw]

        samples = []
        for i, row in manifest_df.iterrows():
            if i >= len(transcripts):
                break
            if pd.isna(row['n_frames']) or row['n_frames'] > max_frames:
                continue

            video_id = row['id']
            if '/' not in video_id:
                continue

            try:
                folder, filename = video_id.split('/')
                path = os.path.join(self.base_path, self.lang, 'video', 
                                   self.split, folder, filename + '.mp4')
                samples.append({
                    "video_path": path, 
                    "transcript": transcripts[i],
                    "original": transcripts_raw[i]  # Keep original for reference
                })
            except:
                continue

        print(f"Valid samples loaded: {len(samples)}")
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Video
        frames = self._load_video(sample["video_path"])
        if frames is None:
            return None

        video_tensor = torch.stack([self.transform(f) for f in frames])

        # Text → BPE IDs
        token_ids = self.sp.encode_as_ids(sample["transcript"])
        full_tokens = [1] + token_ids + [2]  # Add BOS and EOS

        text_tensor = torch.LongTensor(full_tokens)

        return video_tensor, text_tensor

    def _load_video(self, path):
        """Load video frames from file."""
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return None

        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)

        cap.release()
        return frames if frames else None


def collate_fn_bpe(batch):
    """Collate function for batching."""
    batch = [item for item in batch if item is not None]
    if not batch:
        return None, None, None, None

    videos, texts = zip(*batch)

    # Padding Video
    video_lens = torch.LongTensor([v.size(0) for v in videos])
    padded_videos = pad_sequence(videos, batch_first=True, padding_value=0.0)
    padded_videos = padded_videos.permute(0, 2, 1, 3, 4)  # (B, C, T, H, W)

    # Padding Text
    text_lens = torch.LongTensor([t.size(0) for t in texts])
    padded_texts = pad_sequence(texts, batch_first=True, padding_value=0)

    return padded_videos, video_lens, padded_texts, text_lens


# Example usage
if __name__ == '__main__':
    # Configuration
    LANG = 'de'
    BASE_PATH = 'muavic_dataset'
    VOCAB_SIZE = 1000
    SPLIT = 'train'
    
    manifest_path = f'{BASE_PATH}/{LANG}/{SPLIT}.tsv'
    transcript_path = f'{BASE_PATH}/{LANG}/{SPLIT}.{LANG}'
    tokenizer_path = f'vocabs_s2s/spm_{LANG}_{VOCAB_SIZE}_s2s.model'
    
    # Create dataset WITH text cleaning (recommended)
    dataset = LipReadingDatasetBPE_WithCleaning(
        manifest_path=manifest_path,
        transcript_path=transcript_path,
        tokenizer_path=tokenizer_path,
        base_path=BASE_PATH,
        lang=LANG,
        split=SPLIT,
        clean_text=True  # Enable text cleaning
    )
    
    print(f"\nDataset created with {len(dataset)} samples")
    print("\nExample samples:")
    for i in range(min(3, len(dataset.samples))):
        print(f"\n{i+1}. Original: {dataset.samples[i]['original']}")
        print(f"   Cleaned:  {dataset.samples[i]['transcript']}")
