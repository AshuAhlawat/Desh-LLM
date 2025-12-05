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

    
    def forward(self, x, kv_cache=False, past_length=0):
        batch_size, seq_len, embed_dim = x.size()

        latent_vector = self.ln(self.W_dkv(x))

        if kv_cache:
            C_kv = torch.cat([kv_cache, latent_vector], dim=-1)
        else:
            C_kv = latent_vector

        queries = self.W_q(x).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        keys    = self.W_uk(C_kv).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        values  = self.W_uv(C_kv).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        attention_scores = queries @ keys.transpose(-2,-1)
        attention_scores = attention_scores / (embed_dim ** 2)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len), 
            diagonal=1
        ).bool()
        attention_weights = attention_scores.masked_fill(causal_mask, -torch.inf)
        attention_weights = torch.softmax(attention_weights, dim=-1)

        context_vector = attention_weights @ values

        print(context_vector.shape)
        context_vector = context_vector.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        return self.W_o(context_vector), C_kv
    

if __name__ == "__main__":
    atn = MultiLatentAttention(5, 3, 4)

    x = torch.arange(1*10*12).reshape(1,10,12).type(torch.float32)
    
    out, kv_cache = atn(x)
    print(out, kv_cache)

