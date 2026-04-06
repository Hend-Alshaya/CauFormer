#!/usr/bin/env python3
"""
CauFormer-V: Counterfactual Transformer Networks for Causal Temporal Video Representation Learning
Complete Implementation with Training, Testing, and Evaluation

Based on the IEEE paper implementation for video understanding with causal inference.
Supports Something-Something V2, Kinetics-400, UCF101, and HMDB51 datasets.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from torchvision.models import resnet50, ViT_B_16_Weights
from torchvision.models.vision_transformer import vit_b_16

import numpy as np
import cv2
import os
import json
import random
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
def set_random_seeds(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class CausalTemporalAttention(nn.Module):
    """
    Causal Temporal Attention (CTA) mechanism that reformulates self-attention
    through causal inference principles using do-calculus operations.
    """
    
    def __init__(self, d_model, num_heads, dropout=0.1, temperature=0.1):
        super(CausalTemporalAttention, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.temperature = temperature
        
        # Standard attention projections
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        # Confounding adjustment components
        self.confounder_encoder = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(d_model, d_model // 4),
            nn.ReLU(),
            nn.Linear(d_model // 4, d_model),
            nn.Sigmoid()
        )
        
        self.W_c = nn.Parameter(torch.randn(d_model, d_model))
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        
    def create_causal_mask(self, seq_len, device):
        """Create causal mask to prevent attending to future frames."""
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        mask = mask.unsqueeze(0).unsqueeze(0).to(device)  # [1, 1, seq_len, seq_len]
        return mask
    
    def compute_confounding_adjustment(self, x):
        """Compute confounding adjustment matrix using backdoor criterion."""
        # Global pooling to capture confounders
        confounder_features = self.confounder_encoder(x.transpose(1, 2))  # [B, d_model]
        
        # Compute confounding adjustment matrix
        C = torch.matmul(confounder_features.unsqueeze(-1), 
                        torch.ones(x.size(1), device=x.device).unsqueeze(0).unsqueeze(0))
        C = torch.matmul(C, self.W_c.unsqueeze(0))  # [B, seq_len, d_model]
        
        return C
    
    def forward(self, x, return_attention=False):
        """
        Forward pass of Causal Temporal Attention.
        
        Args:
            x: Input tensor [batch_size, seq_len, d_model]
            return_attention: Whether to return attention weights
            
        Returns:
            output: Attended features [batch_size, seq_len, d_model]
            attention_weights: Optional attention weights
        """
        batch_size, seq_len, d_model = x.size()
        
        # Compute Q, K, V projections
        Q = self.W_q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.d_k)
        
        # Apply confounding adjustment
        C = self.compute_confounding_adjustment(x)
        C_expanded = C.unsqueeze(1).expand(-1, self.num_heads, -1, -1)
        scores = scores - C_expanded
        
        # Apply causal mask
        causal_mask = self.create_causal_mask(seq_len, x.device)
        scores.masked_fill_(causal_mask, float('-inf'))
        
        # Apply temperature scaling
        scores = scores / self.temperature
        
        # Compute attention weights
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        attended = torch.matmul(attention_weights, V)
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size, seq_len, d_model)
        
        # Output projection
        output = self.W_o(attended)
        
        # Residual connection and layer norm
        output = self.layer_norm(output + x)
        
        if return_attention:
            return output, attention_weights.mean(dim=1)  # Average over heads
        return output


class CounterfactualVideoGenerator(nn.Module):
    """
    Counterfactual Video Generator (CVG) module using diffusion-based approach
    to synthesize counterfactual video representations.
    """
    
    def __init__(self, d_model, num_timesteps=100, beta_start=1e-4, beta_end=0.02):
        super(CounterfactualVideoGenerator, self).__init__()
        self.d_model = d_model
        self.num_timesteps = num_timesteps
        
        # Noise schedule
        self.register_buffer('betas', torch.linspace(beta_start, beta_end, num_timesteps))
        self.register_buffer('alphas', 1 - self.betas)
        self.register_buffer('alphas_cumprod', torch.cumprod(self.alphas, dim=0))
        
        # Noise prediction network
        self.noise_predictor = nn.Sequential(
            nn.Linear(d_model + d_model + 1, d_model * 2),  # z_t + intervention + timestep
            nn.ReLU(),
            nn.Linear(d_model * 2, d_model * 2),
            nn.ReLU(),
            nn.Linear(d_model * 2, d_model)
        )
        
        # Intervention encoder
        self.intervention_encoder = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model)
        )
        
        # Timestep embedding
        self.time_embedding = nn.Embedding(num_timesteps, d_model)
    
    def q_sample(self, x_start, t, noise=None):
        """Forward diffusion process - add noise to representation."""
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alphas_cumprod_t = self.alphas_cumprod[t].sqrt()
        sqrt_one_minus_alphas_cumprod_t = (1 - self.alphas_cumprod[t]).sqrt()
        
        return (sqrt_alphas_cumprod_t * x_start + 
                sqrt_one_minus_alphas_cumprod_t * noise)
    
    def p_sample(self, z_t, t, intervention):
        """Reverse diffusion process - generate counterfactual."""
        batch_size = z_t.shape[0]
        
        # Encode intervention
        intervention_emb = self.intervention_encoder(intervention)
        
        # Timestep embedding
        t_emb = self.time_embedding(t)
        
        # Predict noise
        model_input = torch.cat([z_t, intervention_emb, t_emb], dim=-1)
        predicted_noise = self.noise_predictor(model_input)
        
        # Compute mean
        alpha_t = self.alphas[t]
        alpha_cumprod_t = self.alphas_cumprod[t]
        beta_t = self.betas[t]
        
        sqrt_recip_alpha_t = torch.sqrt(1.0 / alpha_t)
        sqrt_one_minus_alpha_cumprod_t = torch.sqrt(1.0 - alpha_cumprod_t)
        
        model_mean = sqrt_recip_alpha_t * (z_t - beta_t / sqrt_one_minus_alpha_cumprod_t * predicted_noise)
        
        if t == 0:
            return model_mean
        else:
            posterior_variance = beta_t
            noise = torch.randn_like(z_t)
            return model_mean + torch.sqrt(posterior_variance) * noise
    
    def generate_counterfactual(self, z, intervention, num_steps=None):
        """Generate counterfactual representation through reverse diffusion."""
        if num_steps is None:
            num_steps = self.num_timesteps
        
        # Start with pure noise
        z_t = torch.randn_like(z)
        
        # Reverse diffusion
        for i in reversed(range(num_steps)):
            t = torch.full((z.shape[0],), i, dtype=torch.long, device=z.device)
            z_t = self.p_sample(z_t, t, intervention)
        
        return z_t
    
    def forward(self, z, intervention_type='motion', strength=1.0):
        """
        Generate counterfactual representation.
        
        Args:
            z: Original representation [batch_size, seq_len, d_model]
            intervention_type: Type of intervention ('motion', 'object', 'background')
            strength: Intervention strength [0, 1]
        """
        batch_size, seq_len, d_model = z.size()
        
        # Create intervention vector based on type
        if intervention_type == 'motion':
            intervention = torch.randn(batch_size, d_model, device=z.device) * strength
        elif intervention_type == 'object':
            intervention = torch.ones(batch_size, d_model, device=z.device) * strength * 0.5
        elif intervention_type == 'background':
            intervention = torch.zeros(batch_size, d_model, device=z.device)
            intervention[:, :d_model//4] = strength
        else:
            intervention = torch.randn(batch_size, d_model, device=z.device) * strength
        
        # Generate counterfactual for each timestep
        z_cf = []
        for t in range(seq_len):
            z_t = z[:, t, :]  # [batch_size, d_model]
            z_cf_t = self.generate_counterfactual(z_t, intervention, num_steps=20)  # Fewer steps for efficiency
            z_cf.append(z_cf_t)
        
        z_cf = torch.stack(z_cf, dim=1)  # [batch_size, seq_len, d_model]
        return z_cf


class TemporalCausalGraph(nn.Module):
    """
    Temporal Causal Graph (TCG) network that captures hierarchical causal structures
    across multiple temporal scales through learnable graph structures.
    """
    
    def __init__(self, d_model, num_scales=3, base_nodes=8):
        super(TemporalCausalGraph, self).__init__()
        self.d_model = d_model
        self.num_scales = num_scales
        self.base_nodes = base_nodes
        
        # Node embeddings for each scale
        self.node_embeddings = nn.ModuleList([
            nn.Parameter(torch.randn(base_nodes // (2**i), d_model))
            for i in range(num_scales)
        ])
        
        # Graph convolution layers for each scale
        self.graph_convs = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(num_scales)
        ])
        
        # Pooling layers for multi-scale aggregation
        self.pooling_layers = nn.ModuleList([
            nn.AdaptiveAvgPool1d(base_nodes // (2**i))
            for i in range(num_scales)
        ])
        
        # Final aggregation
        self.aggregation = nn.Linear(d_model * num_scales, d_model)
        
        # DAG constraint parameters
        self.temperature = nn.Parameter(torch.tensor(1.0))
    
    def learn_adjacency_matrix(self, node_emb):
        """Learn adjacency matrix ensuring DAG constraint."""
        num_nodes = node_emb.size(0)
        
        # Compute similarity matrix
        sim_matrix = torch.matmul(node_emb, node_emb.transpose(0, 1))
        sim_matrix = sim_matrix / self.temperature
        
        # Apply sigmoid to get probabilities
        adj_matrix = torch.sigmoid(sim_matrix)
        
        # Ensure DAG constraint by masking upper triangular part
        dag_mask = torch.triu(torch.ones(num_nodes, num_nodes), diagonal=1).to(node_emb.device)
        adj_matrix = adj_matrix * dag_mask
        
        return adj_matrix
    
    def graph_convolution(self, features, adj_matrix, conv_layer):
        """Apply graph convolution with learned adjacency matrix."""
        # features: [num_nodes, d_model]
        # adj_matrix: [num_nodes, num_nodes]
        
        # Normalize adjacency matrix
        deg = adj_matrix.sum(dim=1, keepdim=True) + 1e-6
        adj_norm = adj_matrix / deg
        
        # Apply graph convolution
        aggregated = torch.matmul(adj_norm, features)
        output = F.relu(conv_layer(aggregated))
        
        return output
    
    def compute_dag_loss(self, adj_matrix):
        """Compute DAG constraint loss using matrix exponential."""
        # h(A) = tr(e^(A ⊙ A)) - d, where d is number of nodes
        A_squared = adj_matrix * adj_matrix
        exp_A = torch.matrix_exp(A_squared)
        dag_loss = torch.trace(exp_A) - adj_matrix.size(0)
        return dag_loss
    
    def forward(self, x):
        """
        Forward pass of Temporal Causal Graph network.
        
        Args:
            x: Input features [batch_size, seq_len, d_model]
            
        Returns:
            output: Multi-scale graph features [batch_size, d_model]
            dag_loss: DAG constraint loss for regularization
        """
        batch_size, seq_len, d_model = x.size()
        scale_outputs = []
        total_dag_loss = 0
        
        for scale in range(self.num_scales):
            # Pool input to current scale
            pooled = self.pooling_layers[scale](x.transpose(1, 2)).transpose(1, 2)
            # pooled: [batch_size, num_nodes_scale, d_model]
            
            num_nodes = pooled.size(1)
            node_emb = self.node_embeddings[scale][:num_nodes]
            
            # Learn adjacency matrix for this scale
            adj_matrix = self.learn_adjacency_matrix(node_emb)
            
            # Apply graph convolution for each sample in batch
            scale_features = []
            for b in range(batch_size):
                conv_output = self.graph_convolution(
                    pooled[b], adj_matrix, self.graph_convs[scale]
                )
                scale_features.append(conv_output)
            
            scale_features = torch.stack(scale_features, dim=0)
            # scale_features: [batch_size, num_nodes_scale, d_model]
            
            # Global pooling for this scale
            scale_output = torch.mean(scale_features, dim=1)  # [batch_size, d_model]
            scale_outputs.append(scale_output)
            
            # Accumulate DAG loss
            total_dag_loss += self.compute_dag_loss(adj_matrix)
        
        # Concatenate multi-scale features
        multi_scale_features = torch.cat(scale_outputs, dim=1)
        # multi_scale_features: [batch_size, d_model * num_scales]
        
        # Final aggregation
        output = self.aggregation(multi_scale_features)
        
        return output, total_dag_loss / self.num_scales


class CauFormerV(nn.Module):
    """
    Complete CauFormer-V framework integrating Causal Temporal Attention,
    Counterfactual Video Generator, and Temporal Causal Graph Network.
    """
    
    def __init__(self, num_classes, d_model=768, num_heads=8, num_frames=8, 
                 num_layers=6, dropout=0.1):
        super(CauFormerV, self).__init__()
        self.d_model = d_model
        self.num_frames = num_frames
        self.num_classes = num_classes
        
        # Spatial feature extractor (pretrained ViT backbone)
        self.spatial_encoder = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
        self.spatial_encoder.heads = nn.Identity()  # Remove classification head
        
        # Temporal positional encoding
        self.temporal_pos_encoding = nn.Parameter(torch.randn(num_frames, d_model))
        
        # Causal Temporal Attention layers
        self.cta_layers = nn.ModuleList([
            CausalTemporalAttention(d_model, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
        # Counterfactual Video Generator
        self.cvg = CounterfactualVideoGenerator(d_model)
        
        # Temporal Causal Graph Network
        self.tcg = TemporalCausalGraph(d_model)
        
        # Final classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes)
        )
        
        # Intervention predictor for causal consistency
        self.intervention_predictor = nn.Sequential(
            nn.Linear(d_model * 2, d_model),  # z + intervention
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )
        
    def extract_spatial_features(self, videos):
        """Extract spatial features from video frames using ViT backbone."""
        batch_size, num_frames, channels, height, width = videos.size()
        
        # Reshape for batch processing
        frames = videos.view(-1, channels, height, width)
        
        # Extract spatial features
        with torch.no_grad():
            spatial_features = self.spatial_encoder(frames)
        
        # Reshape back to video format
        spatial_features = spatial_features.view(batch_size, num_frames, -1)
        
        return spatial_features
    
    def forward(self, videos, generate_counterfactuals=True, return_attention=False):
        """
        Forward pass of CauFormer-V framework.
        
        Args:
            videos: Input videos [batch_size, num_frames, channels, height, width]
            generate_counterfactuals: Whether to generate counterfactuals during training
            return_attention: Whether to return attention weights
            
        Returns:
            predictions: Class predictions [batch_size, num_classes]
            auxiliary_outputs: Dictionary containing intermediate outputs
        """
        # Extract spatial features
        spatial_features = self.extract_spatial_features(videos)
        
        # Add temporal positional encoding
        temporal_features = spatial_features + self.temporal_pos_encoding.unsqueeze(0)
        
        # Apply Causal Temporal Attention layers
        cta_features = temporal_features
        attention_weights = []
        
        for cta_layer in self.cta_layers:
            if return_attention:
                cta_features, attn_weights = cta_layer(cta_features, return_attention=True)
                attention_weights.append(attn_weights)
            else:
                cta_features = cta_layer(cta_features)
        
        # Generate counterfactuals if in training mode
        counterfactual_features = None
        if generate_counterfactuals and self.training:
            counterfactual_features = self.cvg(cta_features, 
                                             intervention_type='motion', 
                                             strength=0.5)
        
        # Apply Temporal Causal Graph Network
        tcg_features, dag_loss = self.tcg(cta_features)
        
        # Final prediction
        predictions = self.classifier(tcg_features)
        
        # Prepare auxiliary outputs
        auxiliary_outputs = {
            'dag_loss': dag_loss,
            'cta_features': cta_features,
            'counterfactual_features': counterfactual_features,
            'tcg_features': tcg_features
        }
        
        if return_attention:
            auxiliary_outputs['attention_weights'] = attention_weights
        
        return predictions, auxiliary_outputs


class VideoDataset(Dataset):
    """
    Generic video dataset class supporting multiple video understanding datasets.
    """
    
    def __init__(self, data_dir, annotation_file, num_frames=8, transform=None, 
                 dataset_type='ssv2'):
        self.data_dir = data_dir
        self.num_frames = num_frames
        self.transform = transform
        self.dataset_type = dataset_type
        
        # Load annotations
        with open(annotation_file, 'r') as f:
            self.annotations = json.load(f)
        
        # Create class to index mapping
        if isinstance(self.annotations[0]['label'], str):
            unique_labels = list(set([ann['label'] for ann in self.annotations]))
            self.class_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
            self.num_classes = len(unique_labels)
        else:
            self.num_classes = max([ann['label'] for ann in self.annotations]) + 1
            self.class_to_idx = None
        
        print(f"Dataset loaded: {len(self.annotations)} samples, {self.num_classes} classes")
    
    def load_video(self, video_path):
        """Load video frames from file."""
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        # Get total frame count
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Sample frames uniformly
        if total_frames <= self.num_frames:
            # If video has fewer frames than needed, repeat last frame
            frame_indices = list(range(total_frames)) + [total_frames-1] * (self.num_frames - total_frames)
        else:
            # Sample uniformly
            frame_indices = np.linspace(0, total_frames-1, self.num_frames, dtype=int)
        
        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
            else:
                # If frame reading fails, duplicate last valid frame
                if frames:
                    frames.append(frames[-1].copy())
                else:
                    # Create dummy frame if no valid frames
                    frames.append(np.zeros((224, 224, 3), dtype=np.uint8))
        
        cap.release()
        return np.array(frames)
    
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, idx):
        annotation = self.annotations[idx]
        video_path = os.path.join(self.data_dir, annotation['video'])
        
        # Load video frames
        try:
            frames = self.load_video(video_path)
        except:
            # Handle corrupted videos with dummy data
            frames = np.zeros((self.num_frames, 224, 224, 3), dtype=np.uint8)
            print(f"Warning: Could not load video {video_path}, using dummy data")
        
        # Convert to tensor and apply transforms
        if self.transform:
            transformed_frames = []
            for frame in frames:
                transformed_frame = self.transform(frame)
                transformed_frames.append(transformed_frame)
            video_tensor = torch.stack(transformed_frames)
        else:
            video_tensor = torch.from_numpy(frames).float() / 255.0
            video_tensor = video_tensor.permute(0, 3, 1, 2)  # [T, C, H, W]
        
        # Get label
        if self.class_to_idx:
            label = self.class_to_idx[annotation['label']]
        else:
            label = annotation['label']
        
        return video_tensor, label, idx


def create_sample_dataset():
    """Create a sample dataset for demonstration."""
    # Create sample data directory structure
    os.makedirs('/tmp/sample_dataset/videos', exist_ok=True)
    
    # Generate sample video files (dummy data)
    sample_annotations = []
    num_samples = 100
    num_classes = 10
    
    for i in range(num_samples):
        video_name = f'video_{i:04d}.mp4'
        label = i % num_classes
        
        sample_annotations.append({
            'video': video_name,
            'label': label
        })
        
        # Create dummy video file (just for demonstration)
        video_path = f'/tmp/sample_dataset/videos/{video_name}'
        
        # Create a simple video with OpenCV (colored frames)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(video_path, fourcc, 10.0, (224, 224))
        
        # Generate 30 frames with different colors based on class
        color = [(label * 25) % 255, (label * 50) % 255, (label * 75) % 255]
        for frame_idx in range(30):
            frame = np.full((224, 224, 3), color, dtype=np.uint8)
            # Add some temporal variation
            frame[:, :, 0] = (frame[:, :, 0] + frame_idx * 5) % 255
            out.write(frame)
        
        out.release()
    
    # Save annotations
    with open('/tmp/sample_dataset/train_annotations.json', 'w') as f:
        json.dump(sample_annotations[:80], f)  # 80% for training
    
    with open('/tmp/sample_dataset/val_annotations.json', 'w') as f:
        json.dump(sample_annotations[80:], f)   # 20% for validation
    
    print("Sample dataset created at /tmp/sample_dataset/")
    return '/tmp/sample_dataset/', num_classes


class CauFormerVTrainer:
    """
    Complete training and evaluation framework for CauFormer-V.
    """
    
    def __init__(self, model, device, args):
        self.model = model.to(device)
        self.device = device
        self.args = args
        
        # Loss functions
        self.task_loss_fn = nn.CrossEntropyLoss()
        self.mse_loss_fn = nn.MSELoss()
        
        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )
        
        # Scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=args.epochs
        )
        
        # Metrics tracking
        self.train_losses = []
        self.val_accuracies = []
        self.best_val_acc = 0.0
    
    def compute_contrastive_loss(self, z_factual, z_counterfactual, temperature=0.07):
        """Compute counterfactual contrastive loss."""
        batch_size = z_factual.size(0)
        
        # Normalize features
        z_factual = F.normalize(z_factual, dim=1)
        z_counterfactual = F.normalize(z_counterfactual, dim=1)
        
        # Compute similarity matrix
        logits = torch.matmul(z_factual, z_counterfactual.transpose(0, 1)) / temperature
        
        # Create labels (positive pairs are on diagonal)
        labels = torch.arange(batch_size, device=self.device)
        
        # Compute contrastive loss
        loss = F.cross_entropy(logits, labels)
        return loss
    
    def compute_causal_consistency_loss(self, z_original, z_counterfactual, intervention):
        """Compute causal consistency loss."""
        # Predict expected change
        expected_change = self.model.intervention_predictor(
            torch.cat([z_original, intervention], dim=1)
        )
        
        # Compute actual change
        actual_change = z_counterfactual - z_original
        
        # L2 loss between expected and actual change
        consistency_loss = self.mse_loss_fn(expected_change, actual_change)
        return consistency_loss
    
    def train_epoch(self, train_loader):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        progress_bar = tqdm(train_loader, desc="Training")
        
        for batch_idx, (videos, labels, _) in enumerate(progress_bar):
            videos = videos.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass
            predictions, aux_outputs = self.model(videos, generate_counterfactuals=True)
            
            # Compute task loss
            task_loss = self.task_loss_fn(predictions, labels)
            
            # Compute auxiliary losses
            dag_loss = aux_outputs['dag_loss']
            
            total_loss_batch = task_loss + self.args.lambda3 * dag_loss
            
            # Add contrastive and consistency losses if counterfactuals are generated
            if aux_outputs['counterfactual_features'] is not None:
                # Pool temporal features for contrastive learning
                z_factual = torch.mean(aux_outputs['cta_features'], dim=1)
                z_counterfactual = torch.mean(aux_outputs['counterfactual_features'], dim=1)
                
                # Contrastive loss
                contrastive_loss = self.compute_contrastive_loss(z_factual, z_counterfactual)
                
                # Causal consistency loss
                intervention = torch.randn(z_factual.size(), device=self.device) * 0.5
                consistency_loss = self.compute_causal_consistency_loss(
                    z_factual, z_counterfactual, intervention
                )
                
                total_loss_batch += (self.args.lambda1 * contrastive_loss + 
                                   self.args.lambda2 * consistency_loss)
            
            # Backward pass
            total_loss_batch.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Update metrics
            total_loss += total_loss_batch.item()
            _, predicted = predictions.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            progress_bar.set_postfix({
                'Loss': f'{total_loss_batch.item():.4f}',
                'Acc': f'{100.*correct/total:.2f}%'
            })
        
        avg_loss = total_loss / len(train_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def validate(self, val_loader):
        """Validate the model."""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for videos, labels, _ in tqdm(val_loader, desc="Validation"):
                videos = videos.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass (no counterfactual generation during validation)
                predictions, aux_outputs = self.model(videos, generate_counterfactuals=False)
                
                # Compute loss
                task_loss = self.task_loss_fn(predictions, labels)
                dag_loss = aux_outputs['dag_loss']
                loss = task_loss + self.args.lambda3 * dag_loss
                
                total_loss += loss.item()
                
                # Update metrics
                _, predicted = predictions.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(val_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy, all_predictions, all_labels
    
    def train(self, train_loader, val_loader):
        """Complete training loop."""
        print(f"Starting training for {self.args.epochs} epochs...")
        
        for epoch in range(self.args.epochs):
            print(f"\nEpoch {epoch+1}/{self.args.epochs}")
            print("-" * 50)
            
            # Training
            train_loss, train_acc = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)
            
            # Validation
            val_loss, val_acc, val_preds, val_labels = self.validate(val_loader)
            self.val_accuracies.append(val_acc)
            
            # Update learning rate
            self.scheduler.step()
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            print(f"Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Save best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'best_val_acc': self.best_val_acc,
                }, f'cauformer_v_best_epoch_{epoch+1}.pth')
                print(f"New best model saved with validation accuracy: {val_acc:.2f}%")
        
        return self.train_losses, self.val_accuracies
    
    def evaluate_robustness(self, val_loader, corruption_types=None):
        """Evaluate model robustness under various corruptions."""
        if corruption_types is None:
            corruption_types = ['gaussian_noise', 'motion_blur', 'temporal_shuffle']
        
        results = {}
        
        # Clean performance
        _, clean_acc, _, _ = self.validate(val_loader)
        results['clean'] = clean_acc
        
        # Corrupted performance
        for corruption in corruption_types:
            print(f"Evaluating robustness to {corruption}...")
            corrupted_acc = self._evaluate_with_corruption(val_loader, corruption)
            results[corruption] = corrupted_acc
        
        return results
    
    def _evaluate_with_corruption(self, val_loader, corruption_type):
        """Evaluate with specific corruption."""
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for videos, labels, _ in val_loader:
                videos = videos.to(self.device)
                labels = labels.to(self.device)
                
                # Apply corruption
                corrupted_videos = self._apply_corruption(videos, corruption_type)
                
                predictions, _ = self.model(corrupted_videos, generate_counterfactuals=False)
                
                _, predicted = predictions.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        accuracy = 100. * correct / total
        return accuracy
    
    def _apply_corruption(self, videos, corruption_type):
        """Apply specific corruption to videos."""
        if corruption_type == 'gaussian_noise':
            noise = torch.randn_like(videos) * 0.1
            return torch.clamp(videos + noise, 0, 1)
        
        elif corruption_type == 'motion_blur':
            # Simulate motion blur by averaging adjacent frames
            blurred = videos.clone()
            for i in range(1, videos.size(1)):
                blurred[:, i] = 0.7 * videos[:, i] + 0.3 * videos[:, i-1]
            return blurred
        
        elif corruption_type == 'temporal_shuffle':
            # Randomly shuffle temporal order
            batch_size, num_frames = videos.size(0), videos.size(1)
            shuffled = videos.clone()
            for b in range(batch_size):
                perm = torch.randperm(num_frames)
                shuffled[b] = videos[b, perm]
            return shuffled
        
        else:
            return videos
    
    def visualize_attention(self, val_loader, num_samples=3):
        """Visualize attention patterns."""
        self.model.eval()
        
        with torch.no_grad():
            for i, (videos, labels, indices) in enumerate(val_loader):
                if i >= num_samples:
                    break
                
                videos = videos.to(self.device)
                labels = labels.to(self.device)
                
                # Get attention weights
                predictions, aux_outputs = self.model(videos[:1], return_attention=True)
                attention_weights = aux_outputs['attention_weights']
                
                # Plot attention heatmap for first sample
                plt.figure(figsize=(12, 8))
                
                for layer_idx, attn in enumerate(attention_weights):
                    plt.subplot(2, 3, layer_idx + 1)
                    
                    # Average attention over heads and take first sample
                    attn_map = attn[0].cpu().numpy()  # [seq_len, seq_len]
                    
                    sns.heatmap(attn_map, cmap='Blues', cbar=True)
                    plt.title(f'Layer {layer_idx + 1} Attention')
                    plt.xlabel('Key Position')
                    plt.ylabel('Query Position')
                
                plt.tight_layout()
                plt.savefig(f'attention_visualization_sample_{i}.png', dpi=300, bbox_inches='tight')
                plt.close()
        
        print("Attention visualizations saved.")


def create_transforms():
    """Create data transforms for video preprocessing."""
    train_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform


def plot_training_curves(train_losses, val_accuracies):
    """Plot training curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Training loss
    ax1.plot(train_losses, 'b-', linewidth=2, label='Training Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss Curve')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Validation accuracy
    ax2.plot(val_accuracies, 'r-', linewidth=2, label='Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Validation Accuracy Curve')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Training curves saved as training_curves.png")


def main():
    parser = argparse.ArgumentParser(description='CauFormer-V Training and Evaluation')
    
    # Dataset arguments
    parser.add_argument('--dataset', type=str, default='sample', 
                       choices=['sample', 'ssv2', 'kinetics400', 'ucf101', 'hmdb51'],
                       help='Dataset to use')
    parser.add_argument('--data_dir', type=str, default='/tmp/sample_dataset',
                       help='Path to dataset directory')
    parser.add_argument('--num_frames', type=int, default=8,
                       help='Number of frames to sample from each video')
    
    # Model arguments
    parser.add_argument('--d_model', type=int, default=768,
                       help='Model dimension')
    parser.add_argument('--num_heads', type=int, default=8,
                       help='Number of attention heads')
    parser.add_argument('--num_layers', type=int, default=6,
                       help='Number of CTA layers')
    parser.add_argument('--dropout', type=float, default=0.1,
                       help='Dropout rate')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=10,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=4,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.05,
                       help='Weight decay')
    
    # Loss weights
    parser.add_argument('--lambda1', type=float, default=0.5,
                       help='Weight for contrastive loss')
    parser.add_argument('--lambda2', type=float, default=0.3,
                       help='Weight for causal consistency loss')
    parser.add_argument('--lambda3', type=float, default=0.1,
                       help='Weight for DAG constraint loss')
    
    # Evaluation arguments
    parser.add_argument('--evaluate_only', action='store_true',
                       help='Only evaluate without training')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Path to saved model for evaluation')
    parser.add_argument('--visualize_attention', action='store_true',
                       help='Generate attention visualizations')
    
    args = parser.parse_args()
    
    # Set random seeds
    set_random_seeds(42)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create or load dataset
    if args.dataset == 'sample':
        data_dir, num_classes = create_sample_dataset()
        args.data_dir = data_dir
    else:
        # For real datasets, you would need to specify the correct paths and number of classes
        dataset_configs = {
            'ssv2': 174,
            'kinetics400': 400,
            'ucf101': 101,
            'hmdb51': 51
        }
        num_classes = dataset_configs[args.dataset]
        print(f"Using {args.dataset} with {num_classes} classes")
        print(f"Please ensure data is available at {args.data_dir}")
    
    # Create transforms
    train_transform, val_transform = create_transforms()
    
    # Create datasets
    train_dataset = VideoDataset(
        data_dir=os.path.join(args.data_dir, 'videos'),
        annotation_file=os.path.join(args.data_dir, 'train_annotations.json'),
        num_frames=args.num_frames,
        transform=train_transform,
        dataset_type=args.dataset
    )
    
    val_dataset = VideoDataset(
        data_dir=os.path.join(args.data_dir, 'videos'),
        annotation_file=os.path.join(args.data_dir, 'val_annotations.json'),
        num_frames=args.num_frames,
        transform=val_transform,
        dataset_type=args.dataset
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=2, pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=2, pin_memory=True
    )
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Create model
    model = CauFormerV(
        num_classes=num_classes,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_frames=args.num_frames,
        num_layers=args.num_layers,
        dropout=args.dropout
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Create trainer
    trainer = CauFormerVTrainer(model, device, args)
    
    if not args.evaluate_only:
        # Training
        print("\nStarting training...")
        train_losses, val_accuracies = trainer.train(train_loader, val_loader)
        
        # Plot training curves
        plot_training_curves(train_losses, val_accuracies)
        
        print(f"\nBest validation accuracy: {trainer.best_val_acc:.2f}%")
    
    # Evaluation
    if args.model_path:
        # Load saved model
        checkpoint = torch.load(args.model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model from {args.model_path}")
    
    # Standard evaluation
    print("\nEvaluating model...")
    val_loss, val_acc, val_preds, val_labels = trainer.validate(val_loader)
    print(f"Final validation accuracy: {val_acc:.2f}%")
    
    # Robustness evaluation
    print("\nEvaluating robustness...")
    robustness_results = trainer.evaluate_robustness(val_loader)
    
    print("\nRobustness Results:")
    for corruption, acc in robustness_results.items():
        print(f"{corruption}: {acc:.2f}%")
    
    # Generate classification report
    print("\nClassification Report:")
    print(classification_report(val_labels, val_preds))
    
    # Attention visualization
    if args.visualize_attention:
        print("\nGenerating attention visualizations...")
        trainer.visualize_attention(val_loader, num_samples=3)
    
    print("\nEvaluation completed!")


if __name__ == '__main__':
    main()
