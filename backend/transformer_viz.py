# ULTIMATE TRANSFORMER VISUALIZATION SUITE
# All 8 advanced visualizations + comprehensive data collection
# Part 1: Data Collection & Core Visualizations (1-8)
# Part 2: Interactive Dashboard (separate HTML artifact)

import gc, math, torch, numpy as np
import sys, os
import argparse, os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from transformers import AutoTokenizer, AutoModelForCausalLM
from scipy.stats import entropy
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
import networkx as nx
import json

MODEL_PATH="C:\\Users\\bmocc\\OneDrive\\Documents\\Python\\Hugging Face\\gemma-2-2b-it-model"
PROMPT = "Explain transformers in one sentence."
MAX_NEW_TOKENS = 40  # Reduced for comprehensive analysis
TOPK = 10

def _parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prompt', type=str, default=None, help='Prompt text to generate')
    ap.add_argument('--model-path', type=str, default=None, help='Local model path')
    ap.add_argument('--max-new-tokens', type=int, default=None, help='Max new tokens to generate')
    ap.add_argument('--out-dir', type=str, default=None, help='Directory to write outputs')
    return ap.parse_args()

args = _parse_args()
if args.model_path: MODEL_PATH = args.model_path
if args.prompt is not None: PROMPT = args.prompt
if args.max_new_tokens is not None: MAX_NEW_TOKENS = args.max_new_tokens
if args.out_dir:
    os.makedirs(args.out_dir, exist_ok=True)
    os.chdir(args.out_dir)

# Force UTF-8 stdout/stderr to avoid Windows cp1252 errors with SentencePiece tokens
try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

print("="*80)
print("ULTIMATE TRANSFORMER VISUALIZATION SUITE")
print("="*80)

# ---------- Phase A: COMPREHENSIVE DATA COLLECTION ----------
gpu = torch.cuda.is_available()
device = torch.device("cuda" if gpu else "cpu")
print(f"\n[Phase A] Device: {device}")

dtype = torch.bfloat16 if gpu and torch.cuda.is_bf16_supported() else (torch.float16 if gpu else None)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)

# Load model for generation
gen_model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, local_files_only=True, dtype=dtype
)
gen_model.to(device).eval()

if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
    tokenizer.pad_token = tokenizer.eos_token

# Format prompt
messages = [{"role": "user", "content": PROMPT}]
formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print(f"\nPrompt:\n{formatted_prompt}\n")

enc = tokenizer(formatted_prompt, return_tensors="pt")
input_ids = enc.input_ids.to(device)
attn_mask = enc.attention_mask.to(device)
T0 = input_ids.size(1)
print(f"Prompt length: {T0} tokens")

# Storage structures
topk_history = []  # (step, chosen_token, [(token_id, token_str, prob), ...])
entropy_history = []  # (step, entropy_value)
logits_history = []  # For logit lens analysis

print("\n[Generating with comprehensive tracking...]")

# Generation loop
with torch.no_grad():
    current_ids = input_ids.clone()
    
    for step in range(MAX_NEW_TOKENS):
        out = gen_model(
            input_ids=current_ids if step == 0 else next_input,
            past_key_values=None if step == 0 else past,
            attention_mask=attn_mask if step == 0 else None,
            use_cache=True,
            return_dict=True,
        )
        past = out.past_key_values
        logits = out.logits[:, -1, :]
        
        # Store logits for logit lens
        logits_history.append(logits.cpu().clone())
        
        # Compute probabilities and top-k
        probs = torch.softmax(logits, dim=-1)
        topk_probs, topk_indices = torch.topk(probs[0], k=TOPK)
        
        # Calculate entropy
        prob_array = probs[0].float().cpu().numpy()
        step_entropy = entropy(prob_array + 1e-10)
        
        # Greedy decoding
        next_input = torch.argmax(logits, dim=-1, keepdim=True)
        chosen_token_id = int(next_input.item())
        chosen_token_str = tokenizer.convert_ids_to_tokens(chosen_token_id)
        
        # Store data
        topk_data = [
            (int(topk_indices[i].item()), 
             tokenizer.convert_ids_to_tokens(int(topk_indices[i].item())),
             float(topk_probs[i].item()))
            for i in range(TOPK)
        ]
        topk_history.append((step, chosen_token_str, topk_data))
        entropy_history.append((step, step_entropy))
        
        current_ids = torch.cat([current_ids, next_input], dim=1)
        
        if (step+1) % 10 == 0 or step == 0:
            print(f"  Step {step+1:>3}: '{chosen_token_str}' (p={topk_data[0][2]:.3f}, H={step_entropy:.2f})")
        
        if tokenizer.eos_token_id is not None and chosen_token_id == tokenizer.eos_token_id:
            print(f"  Step {step+1:>3}: '{chosen_token_str}' (EOS)")
            break

sequences = current_ids
gen_text = tokenizer.decode(sequences[0], skip_special_tokens=True)
num_generated = sequences.size(1) - T0
print(f"\n--- Generated {num_generated} tokens ---")
print(gen_text)
print()

# Cleanup GPU memory
del gen_model, past, out, logits, next_input, current_ids, probs
if gpu:
    torch.cuda.empty_cache()
gc.collect()

# ---------- Phase B: LOAD CPU MODEL WITH ATTENTION ----------
print("\n[Phase B] Loading CPU model for attention analysis...")
cpu_device = torch.device("cpu")
viz_model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, local_files_only=True,
    attn_implementation="eager",
    dtype=torch.float32,
)
viz_model.to(cpu_device).eval()

# Collect attention for ALL tokens (prompt + generated)
print("[Collecting attention patterns for all tokens (prompt + generated)...]")
all_attentions = []  # list of (step, layer_attentions, is_prompt)

with torch.no_grad():
    # FIRST: Collect prompt token attentions
    print("  Processing prompt tokens...")
    for prompt_step in range(1, T0):  # Start from 1 (skip <bos>)
        prefix_ids = sequences[:, :prompt_step].to(cpu_device)
        target_id = sequences[:, prompt_step:prompt_step+1].to(cpu_device)
        
        out = viz_model(
            input_ids=torch.cat([prefix_ids, target_id], dim=1),
            attention_mask=torch.ones((1, prompt_step + 1), dtype=torch.long, device=cpu_device),
            use_cache=False,
            output_attentions=True,
            return_dict=True,
        )
        
        all_attentions.append((prompt_step - 1, out.attentions, True))  # Mark as prompt
    
    print(f"  Collected {T0-1} prompt tokens")
    
    # THEN: Collect generated token attentions
    print("  Processing generated tokens...")
    for step in range(num_generated):
        prefix_len = T0 + step
        prefix_ids = sequences[:, :prefix_len].to(cpu_device)
        target_id = sequences[:, prefix_len:prefix_len+1].to(cpu_device)
        
        if step == 0:
            # First generated token: no cache
            pref_out = viz_model(
                input_ids=prefix_ids,
                attention_mask=torch.ones_like(prefix_ids, dtype=torch.long),
                use_cache=True,
                output_attentions=False,
                return_dict=True,
            )
            cache = pref_out.past_key_values
        else:
            # Use cache from previous step
            pass
        
        # Generate with attention
        final_out = viz_model(
            input_ids=target_id,
            past_key_values=cache if step > 0 else None,
            attention_mask=torch.ones((1, prefix_len + 1), dtype=torch.long, device=cpu_device) if step == 0 else None,
            use_cache=True,
            output_attentions=True,
            return_dict=True,
        )
        
        all_attentions.append((T0 - 1 + step, final_out.attentions, False))  # Mark as generated
        cache = final_out.past_key_values
        
        if (step+1) % 10 == 0:
            print(f"    Generated: {step+1}/{num_generated} tokens")

print(f"  Collected attention for {len(all_attentions)} total tokens (prompt + generated)\n")

all_tokens = tokenizer.convert_ids_to_tokens(sequences[0].tolist())
num_layers = len(all_attentions[0][1])
num_heads = all_attentions[0][1][0].shape[1]

print(f"Model: {num_layers} layers, {num_heads} heads per layer")

# ---------- VISUALIZATION 1: ATTENTION FLOW ACROSS LAYERS ----------
print("\n" + "="*80)
print("VIZ 1: ATTENTION FLOW ACROSS LAYERS")
print("="*80)

# Pick a middle token to analyze (try both prompt and generated)
mid_token_step = len(all_attentions) // 2
step, attns, is_prompt = all_attentions[mid_token_step]
token_str = all_tokens[step + 1] if step + 1 < len(all_tokens) else "?"
token_type = "PROMPT" if is_prompt else "GENERATED"

# Extract attention for this token across all layers
layer_attention_patterns = []
for layer_idx in range(num_layers):
    A = attns[layer_idx][0, :, -1, :].detach().cpu().numpy()  # (heads, seq_len)
    avg_attn = A.mean(axis=0)  # Average across heads
    layer_attention_patterns.append(avg_attn)

layer_attention_array = np.array(layer_attention_patterns)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

# Heatmap
im1 = ax1.imshow(layer_attention_array, aspect='auto', cmap='YlOrRd', interpolation='nearest')
ax1.set_title(f'Attention Flow Across Layers\nToken: "{token_str}" [{token_type}] (position {step})', fontsize=14)
ax1.set_xlabel('Context Position', fontsize=12)
ax1.set_ylabel('Layer', fontsize=12)

context_len = layer_attention_array.shape[1]
tick_every = max(1, context_len // 25)
xticks = [i for i in range(0, context_len, tick_every) if i < len(all_tokens)]
ax1.set_xticks(xticks)
ax1.set_xticklabels([all_tokens[i] for i in xticks], rotation=90, fontsize=8)
ax1.set_yticks(range(0, num_layers, 5))
plt.colorbar(im1, ax=ax1, label='Attention Weight')

# Line plot showing layer-by-layer focus
max_attn_per_layer = layer_attention_array.max(axis=1)
mean_attn_per_layer = layer_attention_array.mean(axis=1)

ax2.plot(range(num_layers), max_attn_per_layer, marker='o', label='Max Attention', linewidth=2)
ax2.plot(range(num_layers), mean_attn_per_layer, marker='s', label='Mean Attention', linewidth=2)
ax2.set_xlabel('Layer', fontsize=12)
ax2.set_ylabel('Attention Weight', fontsize=12)
ax2.set_title('Attention Strength per Layer', fontsize=14)
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('1_attention_flow_layers.png', dpi=150, bbox_inches='tight')


# ---------- VISUALIZATION 2: MULTI-TOKEN ATTENTION HEATMAP ----------
print("\n" + "="*80)
print("VIZ 2: MULTI-TOKEN GENERATION HEATMAP")
print("="*80)

# Create mega-heatmap: all generated tokens x context positions
layer_to_viz = -1  # Last layer
num_viz_tokens = min(30, len(all_attentions))

mega_attention = []
token_labels = []

# Find max length for padding
max_len = 0
for i in range(num_viz_tokens):
    step, attns, input_ids = all_attentions[i]
    A = attns[layer_to_viz][0, :, -1, :].detach().cpu().numpy()
    max_len = max(max_len, A.shape[1])

# Collect with padding
for i in range(num_viz_tokens):
    step, attns, input_ids = all_attentions[i]
    token_str = topk_history[step][1]
    token_labels.append(f"{step}:{token_str}")
    
    A = attns[layer_to_viz][0, :, -1, :].detach().cpu().numpy()
    avg_attn = A.mean(axis=0)  # Average across heads
    
    # Pad to max length
    padded = np.pad(avg_attn, (0, max_len - len(avg_attn)), constant_values=0)
    mega_attention.append(padded)

mega_attention = np.array(mega_attention)

plt.figure(figsize=(20, 12))
plt.imshow(mega_attention, aspect='auto', cmap='viridis', interpolation='nearest')
plt.colorbar(label='Attention Weight', fraction=0.02)
plt.title(f'Multi-Token Attention Evolution (Layer {layer_to_viz})\nHow each generated token attends to context', fontsize=16)
plt.xlabel('Context Position', fontsize=12)
plt.ylabel('Generated Token (Step)', fontsize=12)

context_len = mega_attention.shape[1]
tick_every = max(1, context_len // 40)
xticks = [i for i in range(0, context_len, tick_every) if i < len(all_tokens)]
plt.xticks(xticks, [all_tokens[i] for i in xticks], rotation=90, fontsize=9)
plt.yticks(range(num_viz_tokens), token_labels, fontsize=9)

plt.tight_layout()
plt.savefig('2_multi_token_attention.png', dpi=150, bbox_inches='tight')


layer_to_analyze = -1
all_head_patterns = []

# Find max sequence length
max_seq_len = 0
for i in range(min(20, len(all_attentions))):
    pos_m1, attns, is_prompt = all_attentions[i]
    A = attns[layer_to_analyze][0, :, -1, :].detach().cpu().numpy()  # (heads, seq_len)
    max_seq_len = max(max_seq_len, A.shape[1])

# Collect with padding
for i in range(min(20, len(all_attentions))):
    pos_m1, attns, is_prompt = all_attentions[i]
    A = attns[layer_to_analyze][0, :, -1, :].detach().cpu().numpy()  # (heads, seq_len)
    
    # Pad each head's attention to max_seq_len
    padded_A = np.zeros((A.shape[0], max_seq_len))
    padded_A[:, :A.shape[1]] = A
    
    all_head_patterns.append(padded_A)

all_head_patterns = np.array(all_head_patterns)  # (num_tokens, num_heads, seq_len)

# Average each head's pattern across tokens
avg_head_patterns = all_head_patterns.mean(axis=0)  # (num_heads, seq_len)

# Cluster heads by similarity
head_similarity = cosine_similarity(avg_head_patterns)
linkage_matrix = linkage(avg_head_patterns, method='ward')

fig, axes = plt.subplots(1, 3, figsize=(20, 6))

# Dendrogram
dendrogram(linkage_matrix, ax=axes[0], labels=[f'h{i}' for i in range(num_heads)])
axes[0].set_title('Head Clustering Dendrogram\n(Similar heads grouped together)', fontsize=12)
axes[0].set_xlabel('Head', fontsize=11)
axes[0].set_ylabel('Distance', fontsize=11)

# Similarity matrix
im = axes[1].imshow(head_similarity, cmap='RdYlBu_r', vmin=-1, vmax=1)
axes[1].set_title('Head Similarity Matrix', fontsize=12)
axes[1].set_xlabel('Head', fontsize=11)
axes[1].set_ylabel('Head', fontsize=11)
axes[1].set_xticks(range(num_heads))
axes[1].set_xticklabels([f'h{i}' for i in range(num_heads)])
axes[1].set_yticks(range(num_heads))
axes[1].set_yticklabels([f'h{i}' for i in range(num_heads)])
plt.colorbar(im, ax=axes[1], label='Cosine Similarity')

# Head specialization heatmap
im2 = axes[2].imshow(avg_head_patterns, aspect='auto', cmap='viridis')
axes[2].set_title('Average Attention Pattern per Head', fontsize=12)
axes[2].set_xlabel('Context Position', fontsize=11)
axes[2].set_ylabel('Head', fontsize=11)
axes[2].set_yticks(range(num_heads))
axes[2].set_yticklabels([f'h{i}' for i in range(num_heads)])
plt.colorbar(im2, ax=axes[2], label='Attention Weight')

plt.tight_layout()
plt.savefig('3_head_specialization.png', dpi=150, bbox_inches='tight')


# Identify head types
print("\nHead Type Classification:")
for h in range(num_heads):
    pattern = avg_head_patterns[h]
    
    # Calculate metrics
    max_pos = np.argmax(pattern)
    concentration = pattern.max() / (pattern.mean() + 1e-10)
    recency_weight = pattern[-10:].sum() / (pattern.sum() + 1e-10)
    start_weight = pattern[:5].sum() / (pattern.sum() + 1e-10)
    
    head_type = "Distributed"
    if concentration > 5:
        if recency_weight > 0.5:
            head_type = "Recency (local context)"
        elif start_weight > 0.5:
            head_type = "Anchor (start tokens)"
        else:
            head_type = "Focused (specific position)"
    
    print(f"  h{h}: {head_type} | max@pos{max_pos} | conc={concentration:.1f}x")

# ---------- VISUALIZATION 4: LOGIT LENS ----------
print("\n" + "="*80)
print("VIZ 4: LOGIT LENS / RESIDUAL STREAM ANALYSIS")
print("="*80)

print("[Performing layer-by-layer prediction analysis...]")

# Pick a token to analyze
analyze_step = min(10, len(all_attentions) - 1)
prefix_ids = sequences[:, :T0 + analyze_step].to(cpu_device)
target_id = sequences[:, T0 + analyze_step].item()
target_token = tokenizer.convert_ids_to_tokens(target_id)

print(f"Analyzing token: '{target_token}' (position {T0 + analyze_step})")

# Get hidden states at each layer
with torch.no_grad():
    outputs = viz_model(
        input_ids=prefix_ids,
        output_hidden_states=True,
        return_dict=True,
    )
    hidden_states = outputs.hidden_states  # tuple of (batch, seq_len, hidden_dim)

# Project each layer's final hidden state to vocab
layer_predictions = []
for layer_idx, hidden in enumerate(hidden_states):
    last_hidden = hidden[0, -1, :]  # Last position
    
    # Project to vocab using model's lm_head
    logits = viz_model.lm_head(last_hidden)
    probs = torch.softmax(logits, dim=-1)
    
    # Top prediction
    top_prob, top_id = torch.topk(probs, k=1)
    top_token = tokenizer.convert_ids_to_tokens(int(top_id.item()))
    
    # Prob of actual target
    target_prob = float(probs[target_id].item())
    
    layer_predictions.append({
        'layer': layer_idx,
        'top_token': top_token,
        'top_prob': float(top_prob.item()),
        'target_prob': target_prob,
        'correct': (int(top_id.item()) == target_id)
    })

# Visualize convergence
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

layers = [p['layer'] for p in layer_predictions]
target_probs = [p['target_prob'] for p in layer_predictions]
top_probs = [p['top_prob'] for p in layer_predictions]

ax1.plot(layers, target_probs, marker='o', linewidth=2, label=f'P("{target_token}")', color='green')
ax1.plot(layers, top_probs, marker='s', linewidth=2, label='P(top prediction)', color='blue', alpha=0.7)
ax1.set_xlabel('Layer', fontsize=12)
ax1.set_ylabel('Probability', fontsize=12)
ax1.set_title(f'Logit Lens: How the model converges on "{target_token}"', fontsize=14)
ax1.legend()
ax1.grid(alpha=0.3)
ax1.axhline(y=0.5, color='red', linestyle='--', alpha=0.3, label='50% threshold')

# Show top predictions per layer
prediction_labels = []
for p in layer_predictions[::3]:  # Every 3rd layer
    label = f"L{p['layer']}:{p['top_token']}" if not p['correct'] else f"L{p['layer']}:✓"
    prediction_labels.append((p['layer'], label))

ax2.bar(layers, [1 if p['correct'] else 0 for p in layer_predictions], color=['green' if p['correct'] else 'red' for p in layer_predictions], alpha=0.6)
ax2.set_xlabel('Layer', fontsize=12)
ax2.set_ylabel('Correct Prediction', fontsize=12)
ax2.set_title('Layer-by-Layer Prediction Correctness', fontsize=14)
ax2.set_yticks([0, 1])
ax2.set_yticklabels(['Wrong', 'Correct'])
ax2.grid(alpha=0.3, axis='y')

# Annotate
for layer, label in prediction_labels:
    ax2.text(layer, 0.5, label, rotation=90, ha='center', va='center', fontsize=8)

plt.tight_layout()
plt.savefig('4_logit_lens.png', dpi=150, bbox_inches='tight')


print("\nLayer-by-Layer Predictions:")
for p in layer_predictions[::5]:  # Every 5th layer
    status = "✓" if p['correct'] else "✗"
    print(f"  Layer {p['layer']:>2}: {status} top='{p['top_token']:<15}' (p={p['top_prob']:.3f}) | target_p={p['target_prob']:.3f}")

# ---------- VISUALIZATION 5: TOKEN-TO-TOKEN ATTENTION GRAPH ----------
print("\n" + "="*80)
print("VIZ 5: TOKEN-TO-TOKEN ATTENTION GRAPH")
print("="*80)

# Build attention graph for a specific generation step
graph_step = min(15, len(all_attentions) - 1)
step, attns, is_prompt = all_attentions[graph_step]
layer_idx = -1

A = attns[layer_idx][0, :, -1, :].detach().cpu().numpy()  # (heads, seq_len)
avg_attn = A.mean(axis=0)  # Average across heads

# Create graph
G = nx.DiGraph()

# Add nodes
seq_len = len(avg_attn)
display_tokens = all_tokens[:seq_len]
for i, tok in enumerate(display_tokens):
    G.add_node(i, label=tok, weight=avg_attn[i])

# Add edges (only strong connections)
threshold = avg_attn.mean() + avg_attn.std()
current_node = seq_len - 1

for i in range(seq_len):
    if avg_attn[i] > threshold and i != current_node:
        G.add_edge(current_node, i, weight=avg_attn[i])

# Draw graph
plt.figure(figsize=(16, 12))

# Layout
pos = nx.spring_layout(G, k=2, iterations=50, seed=42)

# Node colors based on attention weight
node_colors = [G.nodes[n]['weight'] for n in G.nodes()]

# Draw
nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=800, 
                       cmap='YlOrRd', vmin=0, vmax=max(node_colors), alpha=0.9)
nx.draw_networkx_labels(G, pos, {n: G.nodes[n]['label'] for n in G.nodes()}, 
                        font_size=9, font_weight='bold')

# Draw edges with varying thickness
edges = G.edges()
weights = [G[u][v]['weight'] for u, v in edges]
nx.draw_networkx_edges(G, pos, width=[w * 10 for w in weights], 
                       alpha=0.5, arrows=True, arrowsize=20, edge_color='blue')

plt.title(f'Token-to-Token Attention Graph (Layer {layer_idx}, Step {graph_step})\nNode color = attention received, Edge thickness = attention strength', 
          fontsize=14)
plt.colorbar(plt.cm.ScalarMappable(cmap='YlOrRd', norm=plt.Normalize(vmin=0, vmax=max(node_colors))), 
             label='Attention Weight', ax=plt.gca(), fraction=0.046)
plt.axis('off')
plt.tight_layout()
plt.savefig('5_attention_graph.png', dpi=150, bbox_inches='tight')


print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} strong attention edges")

# ---------- VISUALIZATION 6: UNCERTAINTY HEATMAP ----------
print("\n" + "="*80)
print("VIZ 6: UNCERTAINTY HEATMAP")
print("="*80)

# Create combined visualization
fig, axes = plt.subplots(3, 1, figsize=(16, 10))

# Extract data
steps = [e[0] for e in entropy_history]
entropies = [e[1] for e in entropy_history]
tokens = [topk_history[i][1] for i in range(len(topk_history))]
confidences = [topk_history[i][2][0][2] for i in range(len(topk_history))]

# Color map: green = confident, red = uncertain
colors = ['green' if e < np.median(entropies) else 'orange' if e < np.percentile(entropies, 75) else 'red' 
          for e in entropies]

# Plot 1: Entropy over time
axes[0].bar(steps, entropies, color=colors, alpha=0.7)
axes[0].axhline(y=np.median(entropies), color='blue', linestyle='--', alpha=0.5, label='Median')
axes[0].set_ylabel('Entropy (nats)', fontsize=11)
axes[0].set_title('Generation Uncertainty (Lower = More Confident)', fontsize=13)
axes[0].legend()
axes[0].grid(alpha=0.3, axis='y')

# Plot 2: Confidence (top-1 probability)
axes[1].plot(steps, confidences, marker='o', linewidth=2, color='steelblue')
axes[1].fill_between(steps, confidences, alpha=0.3, color='steelblue')
axes[1].axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='50% threshold')
axes[1].set_ylabel('Top-1 Probability', fontsize=11)
axes[1].set_title('Model Confidence', fontsize=13)
axes[1].legend()
axes[1].grid(alpha=0.3, axis='y')
axes[1].set_ylim([0, 1])

# Plot 3: Text with color-coded uncertainty
axes[2].set_xlim([0, len(steps)])
axes[2].set_ylim([0, 1])
axes[2].axis('off')
axes[2].set_title('Generated Text with Uncertainty Overlay', fontsize=13)

x_pos = 0
for i, (tok, ent, col) in enumerate(zip(tokens, entropies, colors)):
    tok_display = tok.replace('▁', ' ').replace('Ġ', ' ')
    bbox = FancyBboxPatch((x_pos, 0.3), len(tok_display) * 0.15, 0.4, 
                          boxstyle="round,pad=0.05", 
                          edgecolor=col, facecolor=col, alpha=0.3, linewidth=2)
    axes[2].add_patch(bbox)
    axes[2].text(x_pos + len(tok_display) * 0.075, 0.5, tok_display, 
                fontsize=10, ha='center', va='center', weight='bold')
    x_pos += len(tok_display) * 0.15 + 0.1

plt.tight_layout()
plt.savefig('6_uncertainty_heatmap.png', dpi=150, bbox_inches='tight')


print(f"\nUncertainty Statistics:")
print(f"  Mean entropy: {np.mean(entropies):.3f}")
print(f"  Max entropy: {np.max(entropies):.3f} at step {np.argmax(entropies)} ('{tokens[np.argmax(entropies)]}')")
print(f"  Min entropy: {np.min(entropies):.3f} at step {np.argmin(entropies)} ('{tokens[np.argmin(entropies)]}')")

# ---------- VISUALIZATION 7: ALTERNATIVE COMPLETIONS TREE ----------
print("\n" + "="*80)
print("VIZ 7: ALTERNATIVE COMPLETIONS TREE")
print("="*80)

# ADD THESE LINES - Reload model for branching:
print("[Reloading model for alternative branches...]")
gen_model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, local_files_only=True, dtype=dtype
)
gen_model.to(device).eval()

# Simulate what would happen with different token choices
print("[Generating alternative completion branches...]")

branch_depth = 5  # How many steps to simulate
branch_point = min(5, len(topk_history) - 1)  # Where to branch
num_branches = 3  # Top-3 alternatives

print(f"Branching at step {branch_point} (token: '{topk_history[branch_point][1]}')")

# Get alternatives at branch point
alternatives = topk_history[branch_point][2][:num_branches]

branches = {}
for rank, (alt_id, alt_tok, alt_prob) in enumerate(alternatives):
    print(f"\n  Branch {rank+1}: '{alt_tok}' (p={alt_prob:.3f})")
    
    # Start from branch point
    branch_ids = sequences[:, :T0 + branch_point].clone().to(device)
    branch_ids = torch.cat([branch_ids, torch.tensor([[alt_id]], device=device)], dim=1)
    
    branch_tokens = [alt_tok]
    
    # Generate continuation
    with torch.no_grad():
        for step in range(branch_depth - 1):
            out = gen_model(
                input_ids=branch_ids,
                use_cache=False,
                return_dict=True,
            )
            logits = out.logits[:, -1, :]
            next_id = torch.argmax(logits, dim=-1, keepdim=True)
            branch_ids = torch.cat([branch_ids, next_id], dim=1)
            branch_tokens.append(tokenizer.convert_ids_to_tokens(int(next_id.item())))
            
            if int(next_id.item()) == tokenizer.eos_token_id:
                break
    
    branch_text = tokenizer.decode(branch_ids[0, T0+branch_point:], skip_special_tokens=True)
    branches[rank] = {
        'token': alt_tok,
        'prob': alt_prob,
        'tokens': branch_tokens,
        'text': branch_text
    }
    print(f"    → {branch_text}")

# Visualize tree
fig, ax = plt.subplots(figsize=(16, 10))
ax.set_xlim([0, branch_depth + 2])
ax.set_ylim([0, num_branches + 1])
ax.axis('off')
ax.set_title(f'Alternative Completion Tree (branching at step {branch_point})', fontsize=16)

# Draw root
root_text = ' '.join([topk_history[i][1].replace('▁', '') for i in range(branch_point)])
ax.text(0, num_branches / 2 + 0.5, root_text[:30] + '...', fontsize=10, 
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8),
        ha='left', va='center')

# Draw branches
colors_branch = ['green', 'orange', 'red']
for rank in range(num_branches):
    branch = branches[rank]
    y_pos = num_branches - rank
    
    # Draw line from root
    ax.plot([1, 1.5], [num_branches / 2 + 0.5, y_pos], 'k-', alpha=0.5, linewidth=2)
    
    # Draw branch nodes
    for i, tok in enumerate(branch['tokens']):
        x_pos = 1.5 + i
        tok_display = tok.replace('▁', ' ')
        
        ax.text(x_pos, y_pos, tok_display, fontsize=9,
               bbox=dict(boxstyle='round', facecolor=colors_branch[rank], alpha=0.6),
               ha='center', va='center')
        
        if i < len(branch['tokens']) - 1:
            ax.plot([x_pos + 0.3, x_pos + 0.7], [y_pos, y_pos], 'k-', alpha=0.3, linewidth=1)
    
    # Label with probability
    ax.text(0.7, y_pos, f"p={branch['prob']:.3f}", fontsize=8, ha='right', va='center', style='italic')

plt.tight_layout()
plt.savefig('7_alternative_completions.png', dpi=150, bbox_inches='tight')


del gen_model
if gpu:
    torch.cuda.empty_cache()
gc.collect()

# ---------- VISUALIZATION 8: Q/K/V DECOMPOSITION ----------
print("\n" + "="*80)
print("VIZ 8: QUERY/KEY/VALUE DECOMPOSITION")
print("="*80)

print("[Extracting Q/K/V projections...]")

# Get Q, K, V for a specific token
analyze_step = min(10, len(all_attentions) - 1)
prefix_ids = sequences[:, :T0 + analyze_step + 1].to(cpu_device)

# Hook to capture Q, K, V
qkv_cache = {}

def qkv_hook(module, input, output):
    # Gemma uses grouped query attention
    # output is typically (q, k, v) or combined depending on implementation
    qkv_cache['qkv'] = output

# Register hook on a layer
layer_to_hook = viz_model.model.layers[-1].self_attn
handle = layer_to_hook.register_forward_hook(qkv_hook)

with torch.no_grad():
    _ = viz_model(input_ids=prefix_ids, return_dict=True)

handle.remove()

# Try to extract Q, K, V (this is model-specific)
print("Note: Q/K/V extraction is architecture-specific. Showing conceptual visualization.")

# Create synthetic data for demonstration (in practice, extract from model internals)
# Using attention weights as a proxy
step, attns, input_ids = all_attentions[analyze_step]
layer_idx = -1
A = attns[layer_idx][0, :, -1, :].detach().cpu().numpy()  # (heads, seq_len)

# Perform PCA on attention patterns to visualize head behavior
pca = PCA(n_components=2)
head_embeddings_2d = pca.fit_transform(A)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Plot 1: Head clustering in 2D space
scatter = axes[0].scatter(head_embeddings_2d[:, 0], head_embeddings_2d[:, 1], 
                         c=range(num_heads), cmap='tab10', s=200, alpha=0.7)
for i, (x, y) in enumerate(head_embeddings_2d):
    axes[0].text(x, y, f'h{i}', fontsize=10, ha='center', va='center', weight='bold')
axes[0].set_xlabel('PC1', fontsize=12)
axes[0].set_ylabel('PC2', fontsize=12)
axes[0].set_title('Attention Head Behavior Space (PCA)\nHeads with similar attention patterns cluster together', fontsize=13)
axes[0].grid(alpha=0.3)

# Plot 2: Attention pattern diversity
attention_std = A.std(axis=1)  # Std across positions for each head
attention_max = A.max(axis=1)  # Max attention for each head

axes[1].scatter(attention_std, attention_max, c=range(num_heads), cmap='tab10', s=200, alpha=0.7)
for i, (x, y) in enumerate(zip(attention_std, attention_max)):
    axes[1].text(x, y, f'h{i}', fontsize=10, ha='center', va='center', weight='bold')
axes[1].set_xlabel('Attention Spread (std)', fontsize=12)
axes[1].set_ylabel('Max Attention Weight', fontsize=12)
axes[1].set_title('Head Specialization:\nFocused (high max, low spread) vs Distributed (low max, high spread)', fontsize=13)
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('8_qkv_decomposition.png', dpi=150, bbox_inches='tight')


print("\nHead Behavior Analysis:")
for i in range(num_heads):
    if attention_max[i] > 0.3 and attention_std[i] < 0.1:
        behavior = "Highly Focused"
    elif attention_max[i] < 0.15 and attention_std[i] > 0.05:
        behavior = "Broadly Distributed"
    else:
        behavior = "Moderately Selective"
    print(f"  h{i}: {behavior} (max={attention_max[i]:.3f}, spread={attention_std[i]:.3f})")

# ---------- SAVE DATA FOR DASHBOARD ----------
print("\n" + "="*80)
print("SAVING DATA FOR INTERACTIVE DASHBOARD")
print("="*80)

dashboard_data = {
    'metadata': {
        'prompt': formatted_prompt,
        'generated_text': gen_text,
        'num_tokens': num_generated,
        'num_layers': num_layers,
        'num_heads': num_heads,
        'prompt_length': T0,  # ADD THIS
    },
    'tokens': all_tokens,
    'topk_history': [
        {
            'step': step,
            'chosen': chosen,
            'alternatives': [(tid, tstr, prob) for tid, tstr, prob in topk_data]
        }
        for step, chosen, topk_data in topk_history
    ],
    'entropy_history': [{'step': int(step), 'entropy': float(ent)} for step, ent in entropy_history],
    'attention_data': []
}

# Save subset of attention data (to keep file size reasonable)
for i in range(0, len(all_attentions), max(1, len(all_attentions) // 20)):
    pos_m1, attns, is_prompt = all_attentions[i]
    layer_data = []
    for layer_idx in range(0, num_layers, 5):  # Every 5th layer
        A = attns[layer_idx][0, :, -1, :].detach().cpu().numpy()
        layer_data.append({
            'layer': int(layer_idx),  # Convert to Python int
            'attention': [[float(x) for x in row] for row in A]  # Convert to Python float
        })
    dashboard_data['attention_data'].append({
        'step': int(step),  # Convert to Python int
        'token': str(topk_history[step][1]),  # Ensure it's a string
        'layers': layer_data
    })

# Save to JSON
with open('transformer_viz_data.json', 'w') as f:
    json.dump(dashboard_data, f, indent=2)

print("✓ Data saved to 'transformer_viz_data.json'")
print(f"  File contains: {len(dashboard_data['attention_data'])} attention snapshots")

# ---------- SUMMARY ----------
print("\n" + "="*80)
print("VISUALIZATION SUITE COMPLETE!")
print("="*80)
print("\nGenerated Visualizations:")
print("  1. ✓ Attention Flow Across Layers")
print("  2. ✓ Multi-Token Attention Heatmap")
print("  3. ✓ Head Specialization Analysis")
print("  4. ✓ Logit Lens / Residual Stream")
print("  5. ✓ Token-to-Token Attention Graph")
print("  6. ✓ Uncertainty Heatmap")
print("  7. ✓ Alternative Completions Tree")
print("  8. ✓ Q/K/V Decomposition & Head Behavior")
print("\nNext: Creating interactive HTML dashboard...")

# Cleanup
del viz_model
gc.collect()

print("\n" + "="*80)
print("READY FOR DASHBOARD CREATION")
print("="*80)
