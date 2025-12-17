import torch

# just a simple feed forward neural network
class Expert(torch.nn.Module):
    def __init__(self, embed_dim, dropout=0.1):
        super().__init__()
        self.ffn = torch.nn.Sequential(
            torch.nn.Linear(embed_dim, embed_dim*4),
            torch.nn.ReLU(),
            torch.nn.Linear(embed_dim*4, embed_dim),
            torch.nn.Dropout(dropout)
        )

    def forward(self,x):
        return self.ffn(x)

class SparseMixtureOfExperts(torch.nn.Module):
    def __init__(self, embed_dim, total_experts= 32, top_k = 7, inference = False, dropout = 0.1):
        super().__init__()
        num_special_experts = total_experts - 1
        assert top_k <= num_special_experts, "top_k must be <= number of special experts"
        # always one shared expert
        self.top_k = top_k
        self.shared_expert = Expert(embed_dim, dropout)
        # will output the logits that will be softmaxed for getting the expert selector probablities
        self.router = torch.nn.Linear(embed_dim, num_special_experts)
        # initializing all the fine grained experts
        self.experts = torch.nn.ModuleList([Expert(embed_dim, dropout) for _ in range(num_special_experts)])

    def forward(self, x):
        final_output = self.shared_expert(x)

        #  routing tokens to experts using selector matrix
        selector = self.router(x)
        noise = torch.randn_like(selector, requires_grad=False)
        # adding some noise for better exploration
        selector += noise*selector

        # selection the top_k and getting their probablities and indices
        top_k_values, top_k_indices = selector.topk(k=self.top_k ,dim = -1)
        zeros = torch.full_like(selector, -torch.inf)
        # 
        sparse_selector = zeros.scatter(-1, top_k_indices, top_k_values) 
        selector_probs = torch.softmax(sparse_selector, dim=-1)


        for i, expert in enumerate(self.experts):
            expert_probs = selector_probs[:, :, i]
            mask = expert_probs > 0  # [B, T] bool
            if not mask.any():
                continue  # no tokens for this expert
            # Gather only the tokens routed to this expert: shape [M, D]
            expert_input = x[mask]
            expert_output = expert(expert_input)   # [M, D]

            # Corresponding probs for those tokens: [M, 1]
            probs = expert_probs[mask].unsqueeze(-1)
            weighted_output = probs * expert_output  # [M, D]

            final_output[mask] = final_output[mask] + weighted_output
        
        return final_output

class RotaryPositionalEncoding(torch.nn.Module):
    def __init__(self, d_head, max_seq_len = 32):
        super().__init__()

        theta = 1 / ( 10000**(torch.arange(0,d_head, 2) / d_head) )
        theta = theta.unsqueeze(0)
        self.register_buffer("theta", theta)

        positions = torch.arange(max_seq_len).unsqueeze(1)
        freqs = positions * theta # max_seq_len x d_head//2

        rotation_matrices = torch.polar( torch.ones_like(freqs), freqs) # e**iθ = cosθ + isinθ
        self.register_buffer("rotation_matrices", rotation_matrices)

    def forward(self, x):
        batch_size, n_heads, seq_len, d_head = x.size()

        x_complex = x.reshape(batch_size, n_heads, seq_len, -1, 2) # batch_size, seq_len, n_heads,d_head//2, 2 
        # now the emebeddings are paired up so we can represent them as vectors and apply the rotation
        x_complex = torch.view_as_complex(x_complex) # batch_size,n_heads, seq_len, d_head//2 (complex)
        freqs_cis = self.rotation_matrices[:seq_len, :].unsqueeze(0).unsqueeze(0)

        # x_rot​=x_complex​⋅e**iθ
        x_rotated = x_complex * freqs_cis
        x_rotated = torch.view_as_real(x_rotated)
        x_rotated = x_rotated.flatten(-2)
        return x_rotated.type_as(x)
        
class DeepSeekAttention(torch.nn.Module):
    def __init__(self, num_heads, d_latent, d_head, dropout=0.1, max_seq_len=32):
        super().__init__()
        self.d_head = d_head
        self.num_heads = num_heads
        d_embed = d_head * num_heads
        self.d_embed = d_head * num_heads
        self.d_latent = d_embed
        self.max_seq_len = max_seq_len

        # --- Content Path (Pure MLA) ---
        self.W_q_content = torch.nn.Linear(d_embed, d_embed)
        self.W_dkv_content = torch.nn.Linear(d_embed, d_latent)
        self.W_uk_content = torch.nn.Linear(d_latent, d_embed)
        self.W_uv_content = torch.nn.Linear(d_latent, d_embed)

        # --- Position Path (RoPE Applied) ---
        self.W_k_pos = torch.nn.Linear(d_embed, d_embed)
        self.W_q_pos = torch.nn.Linear(d_embed, d_embed)
        self.rope = RotaryPositionalEncoding(d_head, max_seq_len=max_seq_len)

        # --- Final Output Projection ---
        self.W_o = torch.nn.Linear(d_embed, d_embed)
        # ... (dropout and mask) ...
        self.dropout = torch.nn.Dropout(dropout)
        causal_mask = torch.triu(
            torch.ones(1, 1, max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1
        )
        self.register_buffer("mask", causal_mask)

        self.kv_cache = None

    def forward(self, x , kv_cache = False):
        batch_size, seq_len, embed_dim = x.shape

        c_kv = self.W_dkv_content(x)

        if kv_cache:
            if self.kv_cache is not None:
                c_kv = torch.concat([self.kv_cache, c_kv], dim = -1)
            
            self.kv_cache = c_kv
    
        # --- Content Path Calculation ---
        q_c = self.W_q_content(x).view(batch_size, seq_len, self.num_heads, self.d_head).transpose(1, 2)
        k_c = self.W_uk_content(c_kv).view(batch_size, seq_len, self.num_heads, self.d_head).transpose(1, 2)
        v_c = self.W_uv_content(c_kv).view(batch_size, seq_len, self.num_heads, self.d_head).transpose(1, 2)

        # --- Position Path Calculation ---
        q_r_unrotated = self.W_q_pos(x).view(batch_size, seq_len, self.num_heads, self.d_head).transpose(1, 2)
        k_r_unrotated = self.W_k_pos(x).view(batch_size, seq_len, self.num_heads, self.d_head).transpose(1, 2)
        q_r = self.rope(q_r_unrotated)
        k_r = self.rope(k_r_unrotated)

        # --- Combining Paths for Final Attention Score ---
        content_scores = (q_c @ k_c.transpose(-2, -1)) / (self.d_head ** 0.5)
        position_scores = (q_r @ k_r.transpose(-2, -1)) / (self.d_head ** 0.5)
        attn_scores = content_scores + position_scores

        # --- Final Steps (Masking, Softmax, Output) ---
        attn_scores = attn_scores.masked_fill(self.mask[:, :, :seq_len, :seq_len], -torch.inf)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vector = (attn_weights @ v_c).transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_embed)

        output = self.W_o(context_vector)

        return output

class DeepSeekBlock(torch.nn.Module):
    def __init__(self, num_heads, d_latent, d_head, total_experts= 32, top_k = 7, kv_cache = False, inference = False, dropout = 0, max_seq_len = 32):
        super().__init__()
        d_embed = num_heads * d_head
        self.attention = DeepSeekAttention(num_heads, d_latent, d_head, dropout, max_seq_len)
        self.moe = SparseMixtureOfExperts(d_embed, total_experts, top_k, inference, dropout)
        self.ln1 = torch.nn.LayerNorm(d_embed)
        self.ln2 = torch.nn.LayerNorm(d_embed)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.moe(self.ln2(x))

        return x

        
if __name__ == "__main__":
    embed_dim = 128
    n_heads = 16
    d_head = embed_dim//n_heads


    x = torch.randn(2, 32, n_heads * d_head)

    dsa = DeepSeekBlock(n_heads, d_head, d_head)
    out = dsa(x)
    
    print(x.shape, out.shape)
