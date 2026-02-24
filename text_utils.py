"""
Simple utility functions for text preprocessing in lipreading projects.
Can be imported into other scripts for inline text cleaning.
"""

import re
import string


def remove_punctuation(text: str, keep_apostrophe: bool = False, keep_hyphen: bool = False) -> str:
    """
    Remove punctuation from text.
    
    Args:
        text: Input text string
        keep_apostrophe: If True, keeps apostrophes (useful for contractions)
        keep_hyphen: If True, keeps hyphens (useful for compound words)
    
    Returns:
        Cleaned text with punctuation removed
    
    Example:
        >>> remove_punctuation("Hello, world!")
        'hello world'
        >>> remove_punctuation("I don't know.", keep_apostrophe=True)
        "i don't know"
    """
    # Build punctuation set
    punct = string.punctuation
    if keep_apostrophe:
        punct = punct.replace("'", "")
    if keep_hyphen:
        punct = punct.replace("-", "")
    
    # Remove punctuation
    translator = str.maketrans('', '', punct)
    text = text.translate(translator)
    
    # Normalize spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text.lower()


def clean_transcript_batch(transcripts: list, **kwargs) -> list:
    """
    Clean a batch of transcripts.
    
    Args:
        transcripts: List of transcript strings
        **kwargs: Additional arguments passed to remove_punctuation
    
    Returns:
        List of cleaned transcripts
    
    Example:
        >>> transcripts = ["Hello!", "How are you?", "I'm fine."]
        >>> clean_transcript_batch(transcripts)
        ['hello', 'how are you', 'im fine']
    """
    return [remove_punctuation(t, **kwargs) for t in transcripts]


def preprocess_for_tokenizer(text: str, remove_punct: bool = True) -> str:
    """
    Preprocess text before tokenization.
    Performs lowercasing and optional punctuation removal.
    
    Args:
        text: Input text
        remove_punct: Whether to remove punctuation
    
    Returns:
        Preprocessed text ready for tokenizer
    """
    text = text.lower().strip()
    if remove_punct:
        text = remove_punctuation(text)
    return text
