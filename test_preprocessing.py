"""
Quick test script to demonstrate text preprocessing functionality.
Run this to see how punctuation removal works.
"""

from text_utils import remove_punctuation, clean_transcript_batch


def test_basic_punctuation_removal():
    """Test basic punctuation removal."""
    print("="*70)
    print("TEST 1: Basic Punctuation Removal")
    print("="*70)
    
    test_cases = [
        "Hello, world!",
        "How are you?",
        "I'm fine, thank you.",
        "This is a test... really!",
        "Wow! That's amazing.",
        "What's going on?!",
        "Let's go - now!",
        "It costs $10.50.",
        "Email: test@example.com",
    ]
    
    for text in test_cases:
        cleaned = remove_punctuation(text)
        print(f"Original: {text:40} → Cleaned: {cleaned}")


def test_german_examples():
    """Test with German text examples."""
    print("\n" + "="*70)
    print("TEST 2: German Language Examples")
    print("="*70)
    
    german_texts = [
        "Guten Tag!",
        "Wie geht es Ihnen?",
        "Das ist sehr gut.",
        "Können Sie mir helfen, bitte?",
        "Ich verstehe nicht...",
        "Wirklich? Das ist toll!",
    ]
    
    for text in german_texts:
        cleaned = remove_punctuation(text)
        print(f"Original: {text:40} → Cleaned: {cleaned}")


def test_keep_options():
    """Test keeping apostrophes and hyphens."""
    print("\n" + "="*70)
    print("TEST 3: Keep Apostrophes and Hyphens")
    print("="*70)
    
    text = "I don't think it's a well-known fact!"
    
    print(f"Original text: {text}\n")
    print(f"Default (remove all):        {remove_punctuation(text)}")
    print(f"Keep apostrophe:             {remove_punctuation(text, keep_apostrophe=True)}")
    print(f"Keep hyphen:                 {remove_punctuation(text, keep_hyphen=True)}")
    print(f"Keep both:                   {remove_punctuation(text, keep_apostrophe=True, keep_hyphen=True)}")


def test_batch_processing():
    """Test batch processing."""
    print("\n" + "="*70)
    print("TEST 4: Batch Processing")
    print("="*70)
    
    transcripts = [
        "The quick brown fox jumps over the lazy dog.",
        "Can you hear me?",
        "Yes, I can!",
        "That's wonderful.",
        "Let's continue with the test.",
    ]
    
    cleaned = clean_transcript_batch(transcripts)
    
    print("\nInput transcripts:")
    for i, t in enumerate(transcripts, 1):
        print(f"  {i}. {t}")
    
    print("\nCleaned transcripts:")
    for i, t in enumerate(cleaned, 1):
        print(f"  {i}. {t}")


def test_edge_cases():
    """Test edge cases."""
    print("\n" + "="*70)
    print("TEST 5: Edge Cases")
    print("="*70)
    
    edge_cases = [
        ("Empty string", ""),
        ("Only punctuation", "!@#$%^&*()"),
        ("Multiple spaces", "Hello     world"),
        ("Leading/trailing spaces", "  Hello world  "),
        ("Mixed case", "HeLLo WoRLd"),
        ("Only spaces", "     "),
        ("Already clean", "hello world"),
    ]
    
    for name, text in edge_cases:
        cleaned = remove_punctuation(text)
        print(f"{name:25} | '{text:20}' → '{cleaned}'")


def test_comparison():
    """Compare original vs cleaned for typical lipreading sentences."""
    print("\n" + "="*70)
    print("TEST 6: Typical Lipreading Sentences")
    print("="*70)
    
    sentences = [
        "Please speak clearly.",
        "I can't understand you.",
        "Could you repeat that?",
        "Yes, I agree with you.",
        "No, that's not correct.",
        "Where are you going?",
        "I'll be back soon.",
        "Have a nice day!",
    ]
    
    print(f"\n{'Original':<40} | {'Cleaned':<40}")
    print("-" * 70)
    
    for sent in sentences:
        cleaned = remove_punctuation(sent)
        print(f"{sent:<40} | {cleaned:<40}")


def main():
    """Run all tests."""
    print("\n")
    print("╔" + "═"*68 + "╗")
    print("║" + " "*12 + "TEXT PREPROCESSING DEMONSTRATION" + " "*23 + "║")
    print("╚" + "═"*68 + "╝")
    print()
    
    test_basic_punctuation_removal()
    test_german_examples()
    test_keep_options()
    test_batch_processing()
    test_edge_cases()
    test_comparison()
    
    print("\n" + "="*70)
    print("All tests completed!")
    print("="*70)
    print()


if __name__ == '__main__':
    main()
