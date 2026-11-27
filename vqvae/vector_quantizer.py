import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN_VectorQuantizer(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, commitment_cost, decay =0.99, epsilon=1e-5):
        super().__init__()
        self._embedding_dim = embedding_dim
        self._num_embeddings = num_embeddings

        self._embedding = nn.Embedding(self._num_embeddings, self._embedding_dim)
        nn.init.kaiming_uniform_(self._embedding.weight)
        #self._embedding.weight.data.uniform_(-1/num_embeddings, 1/num_embeddings)
        self._commitment_cost = commitment_cost

        self.register_buffer('_ema_cluster_size', torch.zeros(num_embeddings ))
        self.register_buffer('_ema_w', torch.zeros(num_embeddings , embedding_dim))
        self._ema_w.data.uniform_(-1/num_embeddings, 1/num_embeddings)

        self._decay = decay
        self._epsilon = epsilon

    def forward(self, x):
        x = x.permute(0, 2, 3, 1).contiguous()  # (B, H, W, C)
        flat_input = x.view(-1, self._embedding_dim)  # (B*H*W, C)
        input_shape = x.shape  # (B, H, W, C)
        encoding_indices = self.get_code_indices(flat_input)  # (B*H*W)

        encodings = torch.zeros(encoding_indices.shape[0], self._num_embeddings, device=x.device)
        encodings.scatter_(1, encoding_indices.view(-1, 1), 1)
        quantized = torch.matmul(encodings, self._embedding.weight).view(input_shape)  # (B, H, W, C)
        encoding_indices = encoding_indices.view(input_shape[0], input_shape[1], input_shape[2])  # (B, H, W)
        if not self.training:
            quantized = quantized.permute(0, 3, 1, 2).contiguous()  # (B, C, H, W)
            return quantized, encoding_indices

        if self.training:
            with torch.no_grad():
                self._ema_cluster_size.mul_(self._decay).add_((1 - self._decay) * encodings.sum(0))
                n = self._ema_cluster_size.sum()
                self._ema_cluster_size.data = (
                        (self._ema_cluster_size + self._epsilon) /
                        (n + self._num_embeddings * self._epsilon) * n
                )
                self._ema_cluster_size.data = torch.clamp(self._ema_cluster_size, min=1e-8)  # Clamp the minimum to 1e-8
                dw = torch.matmul(encodings.t(), flat_input)
                self._ema_w.mul_(self._decay).add_((1 - self._decay) * dw)
                self._embedding.weight.data.copy_(self._ema_w / (self._ema_cluster_size.unsqueeze(1) + 1e-8))  # Add 1e-8 to avoid division by zero
                del dw, encodings  # Release temporary tensors

        e_latent_loss = F.mse_loss(quantized.detach(), x)
        loss = self._commitment_cost * e_latent_loss

        quantized = x + (quantized - x).detach()
        quantized = quantized.permute(0, 3, 1, 2).contiguous()
        return quantized, loss

    def get_code_indices(self, flat_x):
        distances = (
                torch.sum(flat_x ** 2, dim=1, keepdim=True) +
                torch.sum(self._embedding.weight ** 2, dim=1) -
                2. * torch.matmul(flat_x, self._embedding.weight.t())
        )
        encoding_indices = torch.argmin(distances, dim=1)
        return encoding_indices

    def quantize(self, encoding_indices):
        return self._embedding(encoding_indices)