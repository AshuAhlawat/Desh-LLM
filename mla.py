import math
import torch

class MultiLatentAttention(torch.nn.Module):
    def __init__(self, kv_latent_dim, n_heads, d_head):
        super().__init__()
        d_model = n_heads * d_head
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.kv_latent_dim = kv_latent_dim

        self.W_q = torch.nn.Linear(d_model, d_model, bias=False)
        self.W_dkv = torch.nn.Linear(d_model, kv_latent_dim, bias=False) # downward projection of embeddings
        self.W_uk = torch.nn.Linear(kv_latent_dim, d_model, bias=False) # upward projection of keys
        self.W_uv = torch.nn.Linear(kv_latent_dim, d_model, bias=False) # upward projection of values
        self.W_o = torch.nn.Linear(d_model, d_model, bias=False)

        self.ln = torch.nn.LayerNorm(kv_latent_dim)
        self.absorbed_k = None

    
    def forward(self, x, kv_cache=None, past_length=0):
        batch_size, seq_len, embed_dim = x.size()

        if self.absorbed_k is None:
            with torch.no_grad():
                absorbed = torch.matmul(self.W_q.weight, self.W_uk.weight.T)  # (d_model, kv_latent_dim)
                self.absorbed_k = absorbed

        if self.kv_latent_dim != self.d_model:
            raise ValueError(f"kv_latent_dim ({self.kv_latent_dim}) must equal d_model ({self.d_model}) for absorbed keys.")

        latent_vector = self.ln(self.W_dkv(x))

        if kv_cache is not None:
            C_kv = torch.cat([kv_cache, latent_vector], dim=1)
        else:
            C_kv = latent_vector

        # Queries use absorbed projection (W_q @ W_uk^T) into latent space.
        queries = torch.matmul(x, self.absorbed_k).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(-2, -1)

        # Keys come directly from cached latent without W_uk.
        keys = C_kv.view(batch_size, -1, self.n_heads, self.d_head).transpose(1, 2)
        values = self.W_uv(C_kv).view(batch_size, -1, self.n_heads, self.d_head).transpose(1, 2)

        total_seq_len = C_kv.size(1)
        attention_scores = queries @ keys.transpose(-2, -1)
        attention_scores = attention_scores / math.sqrt(self.d_head)

        past_tokens = total_seq_len - seq_len
        causal_mask = torch.triu(
            torch.ones(seq_len, total_seq_len, device=x.device, dtype=torch.bool),
            diagonal=1 + past_tokens
        )
        attention_scores = attention_scores.masked_fill(causal_mask, -torch.inf)
        attention_weights = torch.softmax(attention_scores, dim=-1)

        context_vector = attention_weights @ values
        context_vector = context_vector.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        return self.W_o(context_vector), C_kv
    

if __name__ == "__main__":
    atn = MultiLatentAttention(5, 3, 4)

    x = torch.arange(1*10*12).reshape(1,10,12).type(torch.float32)
    
    out, kv_cache = atn(x)
    print(out, kv_cache)
