"""
PART I - Experiment 1: Train LSTM Seq2Seq with Random Embeddings (FIXED)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from collections import defaultdict
import pickle
import os
from tqdm import tqdm
import matplotlib.pyplot as plt

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'embedding_dim': 256,
    'hidden_dim': 512,
    'num_layers': 1,  # Changed to 1 to simplify bidirectional handling
    'dropout': 0.2,
    'learning_rate': 0.001,
    'batch_size': 32,
    'num_epochs': 3,  # Start with 3 for testing
    'attention_dim': 256,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'seed': 42,
    'max_len': 100,
    'vocab_size': 5000,
}

print(f"Using device: {CONFIG['device']}")
torch.manual_seed(CONFIG['seed'])
np.random.seed(CONFIG['seed'])

# ============================================================================
# TOKENIZER
# ============================================================================

class Tokenizer:
    """Simple word-level tokenizer"""
    
    def __init__(self, vocab_size=5000):
        self.vocab_size = vocab_size
        self.word2idx = {
            '<pad>': 0,
            '<sos>': 1,
            '<eos>': 2,
            '<unk>': 3
        }
        self.idx2word = {v: k for k, v in self.word2idx.items()}
        self.next_idx = 4
    
    def build_vocab(self, texts):
        """Build vocabulary from texts"""
        freq = defaultdict(int)
        
        for text in texts:
            for word in text.split():
                freq[word] += 1
        
        for word, count in sorted(freq.items(), key=lambda x: -x[1]):
            if self.next_idx >= self.vocab_size:
                break
            if word not in self.word2idx:
                self.word2idx[word] = self.next_idx
                self.idx2word[self.next_idx] = word
                self.next_idx += 1
        
        print(f"Vocabulary built: {len(self.word2idx)} words")
    
    def encode(self, text):
        """Convert text to token indices"""
        words = text.split()
        indices = []
        for word in words:
            if word in self.word2idx:
                indices.append(self.word2idx[word])
            else:
                indices.append(self.word2idx['<unk>'])
        return indices
    
    def decode(self, indices):
        """Convert token indices back to text"""
        words = [self.idx2word.get(idx, '<unk>') for idx in indices]
        return ' '.join(words)
    
    def get_vocab_size(self):
        return len(self.word2idx)


# ============================================================================
# DATASET
# ============================================================================

class TranslationDataset(Dataset):
    """Hindi-Marathi parallel corpus"""
    
    def __init__(self, source_file, target_file, source_tokenizer, target_tokenizer, max_len=100):
        with open(source_file, 'r', encoding='utf-8') as f:
            self.source_texts = [line.strip() for line in f.readlines()]
        
        with open(target_file, 'r', encoding='utf-8') as f:
            self.target_texts = [line.strip() for line in f.readlines()]
        
        assert len(self.source_texts) == len(self.target_texts)
        
        self.source_tokenizer = source_tokenizer
        self.target_tokenizer = target_tokenizer
        self.max_len = max_len
        
        print(f"Loaded {len(self.source_texts)} parallel sentences")
    
    def __len__(self):
        return len(self.source_texts)
    
    def __getitem__(self, idx):
        source_text = self.source_texts[idx]
        target_text = self.target_texts[idx]
        
        source_ids = self.source_tokenizer.encode(source_text)
        target_ids = self.target_tokenizer.encode(target_text)
        
        source_ids = source_ids[:self.max_len]
        target_ids = target_ids[:self.max_len]
        
        return {
            'source_ids': source_ids,
            'target_ids': target_ids,
            'source_len': len(source_ids),
            'target_len': len(target_ids)
        }


def collate_fn(batch):
    """Pad sequences"""
    max_source_len = max(item['source_len'] for item in batch)
    max_target_len = max(item['target_len'] for item in batch)
    
    source_ids = []
    target_ids = []
    source_mask = []
    
    for item in batch:
        src = item['source_ids']
        src_padded = src + [0] * (max_source_len - len(src))
        source_ids.append(src_padded)
        source_mask.append([1.0]*len(src) + [0.0]*(max_source_len - len(src)))
        
        tgt = item['target_ids']
        tgt_padded = tgt + [0] * (max_target_len - len(tgt))
        target_ids.append(tgt_padded)
    
    return {
        'source_ids': torch.tensor(source_ids, dtype=torch.long),
        'target_ids': torch.tensor(target_ids, dtype=torch.long),
        'source_mask': torch.tensor(source_mask, dtype=torch.float32),
    }


# ============================================================================
# ATTENTION
# ============================================================================

class Attention(nn.Module):
    """Bahdanau Attention"""
    
    def __init__(self, encoder_hidden_dim, decoder_hidden_dim, attention_dim):
        super().__init__()
        self.fc_encoder = nn.Linear(encoder_hidden_dim, attention_dim)
        self.fc_decoder = nn.Linear(decoder_hidden_dim, attention_dim)
        self.fc_attention = nn.Linear(attention_dim, 1)
    
    def forward(self, decoder_hidden, encoder_outputs, encoder_mask=None):
        """
        Args:
            decoder_hidden: (batch_size, decoder_hidden_dim)
            encoder_outputs: (batch_size, seq_len, encoder_hidden_dim)
        """
        batch_size, seq_len, _ = encoder_outputs.size()
        
        # Attention computation
        encoder_transformed = self.fc_encoder(encoder_outputs)  # (batch, seq_len, attn_dim)
        decoder_transformed = self.fc_decoder(decoder_hidden).unsqueeze(1)  # (batch, 1, attn_dim)
        
        attention_input = torch.tanh(encoder_transformed + decoder_transformed)
        attention_scores = self.fc_attention(attention_input).squeeze(-1)  # (batch, seq_len)
        
        # Mask padding
        if encoder_mask is not None:
            attention_scores = attention_scores.masked_fill(encoder_mask == 0, float('-inf'))
        
        attention_weights = torch.softmax(attention_scores, dim=1)
        
        # Context vector
        context = torch.bmm(
            attention_weights.unsqueeze(1),  # (batch, 1, seq_len)
            encoder_outputs  # (batch, seq_len, encoder_hidden_dim)
        ).squeeze(1)  # (batch, encoder_hidden_dim)
        
        return context, attention_weights


# ============================================================================
# ENCODER & DECODER
# ============================================================================

class Encoder(nn.Module):
    """Bidirectional LSTM Encoder"""
    
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, num_layers,
            batch_first=True, bidirectional=True, dropout=dropout if num_layers > 1 else 0
        )
    
    def forward(self, input_ids):
        embedded = self.embedding(input_ids)
        encoder_outputs, (hidden, cell) = self.lstm(embedded)
        return encoder_outputs, (hidden, cell)


class Decoder(nn.Module):
    """Unidirectional LSTM Decoder with Attention"""
    
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, 
                 dropout, attention_dim, encoder_hidden_dim):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # Decoder LSTM: input = embedding + attention context
        self.lstm = nn.LSTM(
            embedding_dim + encoder_hidden_dim,
            hidden_dim, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0
        )
        
        self.attention = Attention(encoder_hidden_dim, hidden_dim, attention_dim)
        self.fc_out = nn.Linear(hidden_dim + encoder_hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, decoder_input_ids, hidden, encoder_outputs):
        """Single decoder step"""
        embedded = self.embedding(decoder_input_ids)  # (batch, 1, embedding_dim)
        embedded = self.dropout(embedded)
        
        # Get attention context
        decoder_hidden = hidden[0][-1]  # (batch, hidden_dim)
        context, attn_weights = self.attention(decoder_hidden, encoder_outputs)
        
        # Concatenate with context
        decoder_input = torch.cat([embedded, context.unsqueeze(1)], dim=2)  # (batch, 1, embedding + encoder_hidden)
        
        # LSTM step
        lstm_out, (h, c) = self.lstm(decoder_input, hidden)
        
        # Output
        lstm_out = lstm_out.squeeze(1)
        output = self.fc_out(torch.cat([lstm_out, context], dim=1))
        
        return output, (h, c), attn_weights


# ============================================================================
# SEQ2SEQ MODEL
# ============================================================================

class Seq2Seq(nn.Module):
    """Complete Seq2Seq model"""
    
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
    
    def forward(self, source_ids, target_ids, teacher_forcing_ratio=0.5):
        batch_size, tgt_len = target_ids.size()
        vocab_size = self.decoder.fc_out.out_features
        
        # Encode
        encoder_outputs, (hidden, cell) = self.encoder(source_ids)
        
        # Project bidirectional hidden to unidirectional
        # hidden shape: (num_layers * num_directions, batch, hidden_dim)
        # For 1 layer bidirectional: (2, batch, hidden_dim)
        # We want: (1, batch, hidden_dim)
        hidden_projected = hidden[-1:, :, :]  # Take only last direction
        cell_projected = cell[-1:, :, :]
        
        decoder_input = target_ids[:, 0:1]  # Start token
        decoder_outputs = []
        
        # Decode
        for t in range(1, tgt_len):
            output, (hidden_projected, cell_projected), _ = self.decoder(
                decoder_input, (hidden_projected, cell_projected), encoder_outputs
            )
            decoder_outputs.append(output)
            
            # Teacher forcing
            if torch.rand(1).item() < teacher_forcing_ratio:
                decoder_input = target_ids[:, t:t+1]
            else:
                topk = output.topk(1)
                decoder_input = topk[1]
        
        return torch.stack(decoder_outputs, dim=1) if decoder_outputs else None


# ============================================================================
# TRAINING
# ============================================================================

def train_epoch(model, iterator, optimizer, criterion, device):
    model.train()
    total_loss = 0
    
    for batch in tqdm(iterator, desc="Training"):
        source_ids = batch['source_ids'].to(device)
        target_ids = batch['target_ids'].to(device)
        
        outputs = model(source_ids, target_ids, teacher_forcing_ratio=0.5)
        
        if outputs is None:
            continue
        
        loss = criterion(
            outputs.reshape(-1, outputs.size(-1)),
            target_ids[:, 1:].contiguous().reshape(-1)
        )
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(iterator)


def evaluate(model, iterator, criterion, device):
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for batch in tqdm(iterator, desc="Evaluating"):
            source_ids = batch['source_ids'].to(device)
            target_ids = batch['target_ids'].to(device)
            
            outputs = model(source_ids, target_ids, teacher_forcing_ratio=0.0)
            
            if outputs is None:
                continue
            
            loss = criterion(
                outputs.reshape(-1, outputs.size(-1)),
                target_ids[:, 1:].contiguous().reshape(-1)
            )
            
            total_loss += loss.item()
    
    return total_loss / len(iterator)


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*60)
    print("PART I - EXPERIMENT 1: LSTM with Random Embeddings")
    print("="*60 + "\n")
    
    os.makedirs('results/part1_random', exist_ok=True)
    
    # Load tokenizers
    print("Building tokenizers...")
    source_tokenizer = Tokenizer(vocab_size=CONFIG['vocab_size'])
    target_tokenizer = Tokenizer(vocab_size=CONFIG['vocab_size'])
    
    with open('Data/train.hi', 'r', encoding='utf-8') as f:
        source_texts = [line.strip() for line in f.readlines()]
    with open('Data/train.mr', 'r', encoding='utf-8') as f:
        target_texts = [line.strip() for line in f.readlines()]
    
    source_tokenizer.build_vocab(source_texts)
    target_tokenizer.build_vocab(target_texts)
    
    # Create datasets
    print("Creating datasets...")
    train_dataset = TranslationDataset(
        'Data/train.hi', 'Data/train.mr',
        source_tokenizer, target_tokenizer,
        max_len=CONFIG['max_len']
    )
    
    test_dataset = TranslationDataset(
        'Data/test.hi', 'Data/test.mr',
        source_tokenizer, target_tokenizer,
        max_len=CONFIG['max_len']
    )
    
    # Split train into train/val (80/20)
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_subset, val_subset = torch.utils.data.random_split(train_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_subset, batch_size=CONFIG['batch_size'], shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_subset, batch_size=CONFIG['batch_size'], shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'], shuffle=False, collate_fn=collate_fn)
    
    # Create model
    print("Creating model...")
    encoder = Encoder(
        vocab_size=source_tokenizer.get_vocab_size(),
        embedding_dim=CONFIG['embedding_dim'],
        hidden_dim=CONFIG['hidden_dim'],
        num_layers=CONFIG['num_layers'],
        dropout=CONFIG['dropout']
    )
    
    decoder = Decoder(
        vocab_size=target_tokenizer.get_vocab_size(),
        embedding_dim=CONFIG['embedding_dim'],
        hidden_dim=CONFIG['hidden_dim'],
        num_layers=CONFIG['num_layers'],
        dropout=CONFIG['dropout'],
        attention_dim=CONFIG['attention_dim'],
        encoder_hidden_dim=CONFIG['hidden_dim'] * 2  # Bidirectional
    )
    
    model = Seq2Seq(encoder, decoder).to(CONFIG['device'])
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Training setup
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['learning_rate'])
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    
    # Training loop
    train_losses = []
    val_losses = []
    
    print("\nStarting training...\n")
    
    for epoch in range(CONFIG['num_epochs']):
        print(f"\nEpoch {epoch+1}/{CONFIG['num_epochs']}")
        
        train_loss = train_epoch(model, train_loader, optimizer, criterion, CONFIG['device'])
        val_loss = evaluate(model, val_loader, criterion, CONFIG['device'])
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss: {val_loss:.4f}")
    
    # Save results
    print("\nSaving results...")
    
    torch.save(model.state_dict(), 'results/part1_random/model.pt')
    
    with open('results/part1_random/source_tokenizer.pkl', 'wb') as f:
        pickle.dump(source_tokenizer, f)
    with open('results/part1_random/target_tokenizer.pkl', 'wb') as f:
        pickle.dump(target_tokenizer, f)
    
    # Plot
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss', marker='o')
    plt.plot(val_losses, label='Validation Loss', marker='s')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('LSTM Seq2Seq Training - Random Embeddings')
    plt.grid(True)
    plt.savefig('results/part1_random/training_curves.png', dpi=150)
    print("✅ Curves saved!")
    
    print("\n" + "="*60)
    print("✅ Training Complete!")
    print("="*60)
    print(f"Final Train Loss: {train_losses[-1]:.4f}")
    print(f"Final Val Loss: {val_losses[-1]:.4f}")
    print("Results saved in: results/part1_random/")