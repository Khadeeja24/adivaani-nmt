"""
STEP 1: Explore the Dataset
Simple script to understand what we're working with
"""

# Change these paths to match your file locations
TRAIN_HI = "Data/train.hi"
TRAIN_MR = "Data/train.mr"
TEST_HI = "Data/test.hi"
TEST_MR = "Data/test.mr"

def explore_files(hi_file, mr_file, dataset_name="Train"):
    """Explore a pair of language files"""
    print(f"\n{'='*60}")
    print(f"EXPLORING {dataset_name} DATA")
    print(f"{'='*60}")
    
    # Read Hindi file
    with open(hi_file, 'r', encoding='utf-8') as f:
        hi_lines = f.readlines()
    
    # Read Marathi file
    with open(mr_file, 'r', encoding='utf-8') as f:
        mr_lines = f.readlines()
    
    # Count lines
    hi_count = len(hi_lines)
    mr_count = len(mr_lines)
    
    print(f"\n📊 COUNTS:")
    print(f"   Hindi sentences:    {hi_count:,}")
    print(f"   Marathi sentences:  {mr_count:,}")
    print(f"   Are they aligned?   {'✅ YES' if hi_count == mr_count else '❌ NO'}")
    
    # Show sample sentences
    print(f"\n📝 SAMPLE SENTENCES (first 5):")
    for i in range(min(5, hi_count)):
        hi_text = hi_lines[i].strip()
        mr_text = mr_lines[i].strip()
        
        print(f"\n   [{i+1}]")
        print(f"      Hindi:   {hi_text}")
        print(f"      Marathi: {mr_text}")
    
    # Show statistics
    print(f"\n📈 STATISTICS:")
    
    # Average length
    avg_hi_len = sum(len(line.strip().split()) for line in hi_lines) / hi_count
    avg_mr_len = sum(len(line.strip().split()) for line in mr_lines) / mr_count
    
    print(f"   Avg Hindi words per sentence:    {avg_hi_len:.1f}")
    print(f"   Avg Marathi words per sentence:  {avg_mr_len:.1f}")
    
    # Min/Max length
    hi_lengths = [len(line.strip().split()) for line in hi_lines]
    mr_lengths = [len(line.strip().split()) for line in mr_lines]
    
    print(f"   Hindi sentence length range:     {min(hi_lengths)} - {max(hi_lengths)} words")
    print(f"   Marathi sentence length range:   {min(mr_lengths)} - {max(mr_lengths)} words")


# Run exploration
if __name__ == "__main__":
    print("🚀 DATASET EXPLORATION SCRIPT")
    print("=" * 60)
    
    try:
        # Explore training data
        explore_files(TRAIN_HI, TRAIN_MR, "TRAINING")
        
        # Explore test data
        explore_files(TEST_HI, TEST_MR, "TEST")
        
        print("\n" + "="*60)
        print("✅ Exploration complete!")
        print("="*60)
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: File not found!")
        print(f"   {e}")
        print(f"\n📝 Make sure your data files are in Data/ folder:")
        print(f"   - Data/train.hi")
        print(f"   - Data/train.mr")
        print(f"   - Data/test.hi")
        print(f"   - Data/test.mr")