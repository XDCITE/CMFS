from .encoder import CNN_Encoder
from .decoder import CNN_Decoder
from .vector_quantizer import CNN_VectorQuantizer
import torch
import torch.nn.functional as F
import torch.nn as nn


class VQVAE(nn.Module):
    def __init__(self, num_hiddens, num_residual_layers, num_residual_hiddens,
                 num_embeddings, embedding_dim, data_variance, commitment_cost=0.5):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.data_variance = data_variance

        self.encoder = CNN_Encoder(3, num_hiddens,
                                num_residual_layers,
                                num_residual_hiddens)
        self._pre_vq_conv = nn.Conv2d(in_channels=num_hiddens,
                                      out_channels=embedding_dim,
                                      kernel_size=1,
                                      stride=1)
        self.vq_layer = CNN_VectorQuantizer(embedding_dim, num_embeddings + 1, commitment_cost,decay =0.9, epsilon=1e-5)
        self.decoder = CNN_Decoder(embedding_dim,
                                num_hiddens,
                                num_residual_layers,
                                num_residual_hiddens)

    def forward(self, x):
        z = self.encoder(x)
        #print(f"Encoder output: {z.isnan().any()}")  # Check the encoder output
        z = self._pre_vq_conv(z)
        #print(f"Pre VQ Conv output: {z.isnan().any()}")  # Check the pre-quantization convolution output
        if not self.training:
            e, enco = self.vq_layer(z)
            x_recon = self.decoder(e)
            x_recon = torch.tanh(x_recon)
            #x_recon = x_recon * 0.5
            #print(f"encoding_indices shape: {enco.shape}")  # Debug the shape
            return e, x_recon, enco

        e, e_q_loss = self.vq_layer(z)
        x_recon = self.decoder(e)

        if x_recon.shape != x.shape:
            x_recon = F.interpolate(x_recon, size=x.shape[2:], mode='bilinear', align_corners=False)


        recon_loss = F.l1_loss(x_recon, x) / self.data_variance
        total_loss = e_q_loss + recon_loss

        # Return the total loss and reconstructed image for visualization
        return total_loss, x_recon


    @classmethod
    def load_trained_vqvae(cls, model_path):
        # Initialize the model
        vqvae_model = VQVAE(num_hiddens=128, num_residual_layers=6, num_residual_hiddens=128,
                        num_embeddings=512, embedding_dim=128, data_variance=1.0).cuda()  # Use the same parameters as training

        # Load the weights and remove the prefix
        state_dict = torch.load(model_path)
        new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        vqvae_model.load_state_dict(new_state_dict)

        vqvae_model.eval()
        return vqvae_model