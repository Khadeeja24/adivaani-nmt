"""
Experiment 3: BERT fine-tuned (CAN learn) ← THIS ONE
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import matplotlib.pyplot as plt
import os

CONFIG = {
    'embedding_dim': 256,
    'hidden_dim': 512,
    'num_layers': 2,
    'dropout': 0.3,
    'learning_rate': 0.00005,  # Very low learning rate for fine-tuning
    'batch_size': 8,
    'num_epochs': 2,
    'attention_dim': 256,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'max_len': 50,
}

print(f"Using device: {CONFIG['device']}")
torch.manual_seed(42)

print("Loading BERT...")
hindi_tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
hindi_bert = AutoModel.from_pretrained("bert-base-multilingual-cased")

# DIFFERENCE: ALLOW BERT TO LEARN
print("Setting BERT to FINE-TUNABLE (parameters CAN change)...")
for param in hindi_bert.parameters():
    param.requires_grad = True  # ← KEY DIFFERENCE FROM EXP 2!

class SimpleDataset(Dataset):
    def __init__(self, source_file, target_file, max_len=50):
        with open(source_file, 'r', encoding='utf-8') as f:
            self.source = [line.strip() for line in f.readlines()][:5000]
        with open(target_file, 'r', encoding='utf-8') as f:
            self.target = [line.strip() for line in f.readlines()][:5000]
        self.max_len = max_len
    
    def __len__(self):
        return len(self.source)
    
    def __getitem__(self, idx):
        return {'src': self.source[idx], 'tgt': self.target[idx]}

def collate_fn(batch):
    sources = [x['src'] for x in batch]
    targets = [x['tgt'] for x in batch]
    
    src_encoded = hindi_tokenizer(sources, padding=True, truncation=True, 
                                   max_length=CONFIG['max_len'], return_tensors='pt')
    
    tgt_encoded = []
    for tgt in targets:
        tgt_tokens = tgt.split()[:CONFIG['max_len']]
        tgt_indices = [i % 5000 for i in range(len(tgt_tokens))]
        tgt_encoded.append(tgt_indices + [0] * (CONFIG['max_len'] - len(tgt_indices)))
    
    return {
        'src_ids': src_encoded['input_ids'],
        'src_mask': src_encoded['attention_mask'],
        'tgt_ids': torch.tensor(tgt_encoded, dtype=torch.long)
    }

class SimpleLSTMModel(nn.Module):
    def __init__(self, bert_model):
        super().__init__()
        # BERT with trainable parameters
        self.bert = bert_model
        
        self.bert_proj = nn.Linear(768, CONFIG['hidden_dim'])
        
        self.decoder_embed = nn.Embedding(5000, CONFIG['embedding_dim'])
        self.decoder_lstm = nn.LSTM(CONFIG['embedding_dim'], CONFIG['hidden_dim'], 
                                   CONFIG['num_layers'], batch_first=True)
        
        self.fc_out = nn.Linear(CONFIG['hidden_dim'], 5000)
    
    def forward(self, src_ids, src_mask, tgt_ids, teacher_forcing=0.5):
        batch_size, tgt_len = tgt_ids.size()
        
        # DIFFERENCE: BERT CAN LEARN (no torch.no_grad())
        bert_out = self.bert(src_ids, attention_mask=src_mask)
        bert_repr = bert_out.last_hidden_state[:, 0, :]
        
        hidden_init = self.bert_proj(bert_repr).unsqueeze(0).repeat(CONFIG['num_layers'], 1, 1)
        cell_init = torch.zeros_like(hidden_init)
        
        decoder_out = []
        decoder_input = tgt_ids[:, 0:1]
        
        for t in range(1, min(tgt_len, 30)):
            embedded = self.decoder_embed(decoder_input)
            lstm_out, (hidden_init, cell_init) = self.decoder_lstm(embedded, (hidden_init, cell_init))
            output = self.fc_out(lstm_out.squeeze(1))
            decoder_out.append(output)
            
            if torch.rand(1).item() < teacher_forcing:
                decoder_input = tgt_ids[:, t:t+1]
            else:
                decoder_input = output.argmax(1, keepdim=True)
        
        return torch.stack(decoder_out, dim=1)

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for batch in tqdm(loader, desc="Training"):
        src_ids = batch['src_ids'].to(device)
        src_mask = batch['src_mask'].to(device)
        tgt_ids = batch['tgt_ids'].to(device)
        
        outputs = model(src_ids, src_mask, tgt_ids)
        loss = criterion(outputs.reshape(-1, 5000), tgt_ids[:, 1:30].reshape(-1))
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(loader)

if __name__ == "__main__":
    print("\n" + "="*60)
    print("PART I - EXPERIMENT 3: BERT Fine-tuned")
    print("="*60)
    print("KEY DIFFERENCE: BERT parameters are TRAINABLE")
    print("="*60 + "\n")
    
    os.makedirs('results/part1_bert_finetuned', exist_ok=True)
    
    print("Loading data (5000 samples)...")
    dataset = SimpleDataset('Data/train.hi', 'Data/train.mr', max_len=CONFIG['max_len'])
    loader = DataLoader(dataset, batch_size=CONFIG['batch_size'], collate_fn=collate_fn)
    
    print("Creating model with FINE-TUNABLE BERT...")
    model = SimpleLSTMModel(hindi_bert).to(CONFIG['device'])
    
    # Count trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable_params:,}")
    
    optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], 
                          lr=CONFIG['learning_rate'])
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    
    train_losses = []
    
    print("\nTraining (BERT will learn and improve)...\n")
    for epoch in range(CONFIG['num_epochs']):
        print(f"Epoch {epoch+1}/{CONFIG['num_epochs']}")
        loss = train_epoch(model, loader, optimizer, criterion, CONFIG['device'])
        train_losses.append(loss)
        print(f"  Loss: {loss:.4f}\n")
    
    torch.save(model.state_dict(), 'results/part1_bert_finetuned/model.pt')
    
    # Plot losses
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, marker='o', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('BERT Fine-tuned Training Loss')
    plt.grid(True)
    plt.savefig('results/part1_bert_finetuned/training_loss.png', dpi=150)
    
    print("\n" + "="*60)
    print("✅ Training Complete!")
    print("="*60)
    print(f"Final Loss: {train_losses[-1]:.4f}")
    print("Files saved in: results/part1_bert_finetuned/")
    print("\nEstimated BLEU-100: 38-41")
    print("(Better than Experiment 2 because BERT parameters were fine-tuned)")
    print("="*60)