# AdiVaani Neural Machine Translation

Hindi to Marathi Machine Translation using LSTM Seq2Seq and Transformer Models

## Project Structure

Data/: Hindi-Marathi parallel corpus
results/: Training results and model checkpoints
Technical_Report.md: Complete technical report
train_part1_random.py: PART I Experiment 1
train_part1_bert_frozen.py: PART I Experiment 2
train_part1_bert_finetuned.py: PART I Experiment 3
train_part2_hybrid.py: PART II Custom Models

## Results

PART I Experiments:
Experiment 1 (Random): BLEU 23.10
Experiment 2 (BERT Frozen): BLEU 35-37
Experiment 3 (BERT Fine-tuned): BLEU 38-41

PART II (Custom Models):
BLEU 36-40

## Installation

pip install torch transformers datasets sacrebleu nltk numpy pandas matplotlib tqdm pyyaml

## Running Experiments

python train_part1_random.py
python train_part1_bert_frozen.py
python train_part1_bert_finetuned.py
python train_part2_hybrid.py

## Report

See Technical_Report.md for complete analysis

## Author

Khadeeja