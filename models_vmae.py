import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from timm.models.vision_transformer import PatchEmbed, Block
from util.pos_embed import get_2d_sincos_pos_embed
from scipy.ndimage import label
import numpy as np

def gabor_filter_pytorch_static(gray, sigmas=[1.5, 3.0], num_orientations=8):
    B, C, H, W = gray.shape
    device = gray.device
    vesselness = torch.zeros((B, 1, H, W), dtype=gray.dtype, device=device)
    thetas = torch.linspace(0, math.pi, num_orientations + 1, device=device)[:-1]
    
    if C == 3:
        gray_single = 0.299 * gray[:, 0:1, :, :] + 0.587 * gray[:, 1:2, :, :] + 0.114 * gray[:, 2:3, :, :]
    else:
        gray_single = gray
    
    for sigma in sigmas:
        radius = int(math.ceil(3 * sigma))
        x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
        y = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
        y_grid, x_grid = torch.meshgrid(y, x, indexing='ij')
        
        for theta in thetas:
            cos_t = torch.cos(theta)
            sin_t = torch.sin(theta)
            x_prime = x_grid * cos_t + y_grid * sin_t
            y_prime = -x_grid * sin_t + y_grid * cos_t
            
            lambd = 3.5 * sigma
            gamma = 0.5
            psi = 0.0
            
            gb = torch.exp(-(x_prime**2 + (gamma**2) * (y_prime**2)) / (2 * sigma**2)) * torch.cos(2 * math.pi * x_prime / lambd + psi)
            gb = gb - gb.mean()
            
            pad = radius
            response = -F.conv2d(gray_single, gb.unsqueeze(0).unsqueeze(0), padding=pad)
            response = torch.clamp(response, min=0.0)
            vesselness = torch.max(vesselness, response)
            
    min_v = vesselness.view(B, -1).min(dim=-1)[0].view(B, 1, 1, 1)
    max_v = vesselness.view(B, -1).max(dim=-1)[0].view(B, 1, 1, 1)
    vesselness = (vesselness - min_v) / (max_v - min_v + 1e-8)
    return vesselness

def scipy_batch_region_grow_online(vessel_map, border=20, q=92.0):
    B, C, H, W = vessel_map.shape
    device = vessel_map.device
    
    vessel_np = vessel_map.clone().cpu().numpy()
    
    if border > 0:
        vessel_np[:, :, :border, :] = 0.0
        vessel_np[:, :, -border:, :] = 0.0
        vessel_np[:, :, :, :border] = 0.0
        vessel_np[:, :, :, -border:] = 0.0
        
    output_masks = []
    for i in range(B):
        img_single = vessel_np[i, 0]
        thresh_val = np.percentile(img_single, q)
        binary_img = (img_single >= thresh_val).astype(np.uint8)
        
        labeled_array, num_features = label(binary_img)
        if num_features == 0:
            output_masks.append(np.zeros_like(img_single))
            continue
            
        idx = np.unravel_index(np.argmax(img_single), img_single.shape)
        seed_label = labeled_array[idx[0], idx[1]]
        
        if seed_label > 0:
            mask = (labeled_array == seed_label).astype(np.float32)
        else:
            mask = np.zeros_like(img_single)
        output_masks.append(mask)
        
    output_tensor = torch.from_numpy(np.array(output_masks)).unsqueeze(1).to(device)
    return output_tensor

class SingleScaleGaborNet(nn.Module):
    def __init__(self, sigma=1.5, num_orientations=8):
        super().__init__()
        self.sigma_init = sigma
        self.num_orientations = num_orientations
        
        radius = int(math.ceil(3 * sigma))
        self.kernel_size = 2 * radius + 1
        self.pad = radius
        
        thetas_init = torch.linspace(0, math.pi, num_orientations + 1)[:-1]
        self.theta = nn.Parameter(thetas_init.view(-1, 1, 1, 1))
        self.sigma = nn.Parameter(torch.ones(num_orientations).view(-1, 1, 1, 1) * sigma)
        self.lambd = nn.Parameter(torch.ones(num_orientations).view(-1, 1, 1, 1) * (3.5 * sigma))
        self.gamma = nn.Parameter(torch.ones(num_orientations).view(-1, 1, 1, 1) * 0.5)
        self.psi = nn.Parameter(torch.zeros(num_orientations).view(-1, 1, 1, 1))

    def forward(self, x):
        B, C, H, W = x.shape
        device = x.device
        
        if C == 3:
            gray = 0.299 * x[:, 0:1, :, :] + 0.587 * x[:, 1:2, :, :] + 0.114 * x[:, 2:3, :, :]
        else:
            gray = x

        radius = self.pad
        coord_range = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
        y_grid, x_grid = torch.meshgrid(coord_range, coord_range, indexing='ij')
        x_grid = x_grid.view(1, 1, self.kernel_size, self.kernel_size)
        y_grid = y_grid.view(1, 1, self.kernel_size, self.kernel_size)
        
        sigmas = torch.clamp(self.sigma, min=0.5)
        lambdas = torch.clamp(self.lambd, min=1.0)
        gammas = torch.clamp(self.gamma, min=0.1)
        
        cos_t = torch.cos(self.theta)
        sin_t = torch.sin(self.theta)
        
        x_prime = x_grid * cos_t + y_grid * sin_t
        y_prime = -x_grid * sin_t + y_grid * cos_t
        
        kernels = torch.exp(-(x_prime**2 + (gammas**2) * (y_prime**2)) / (2 * sigmas**2)) * \
                  torch.cos(2 * math.pi * x_prime / lambdas + self.psi)
                  
        mean_vals = kernels.mean(dim=(2, 3), keepdim=True)
        kernels = kernels - mean_vals
        l2_norms = torch.norm(kernels, p=2, dim=(2, 3), keepdim=True)
        kernels = kernels / (l2_norms + 1e-8)
        
        responses = F.conv2d(gray, kernels, padding=self.pad)
        
        responses = -responses
        responses = torch.clamp(responses, min=0.0)
        
        vesselness, _ = torch.max(responses, dim=1, keepdim=True)
        return vesselness

class GaborNet(nn.Module):
    def __init__(self, sigmas=[1.5, 3.0], num_orientations=8, border=20):
        super().__init__()
        self.sigmas = sigmas
        self.num_orientations = num_orientations
        self.border = border
        
        self.scale_nets = nn.ModuleList([
            SingleScaleGaborNet(sigma=s, num_orientations=num_orientations)
            for s in sigmas
        ])

    def forward(self, x):
        vesselness = torch.zeros_like(x[:, 0:1, :, :])
        for net in self.scale_nets:
            vesselness = torch.max(vesselness, net(x))
            
        if self.border > 0:
            vesselness[:, :, :self.border, :] = 0.0
            vesselness[:, :, -self.border:, :] = 0.0
            vesselness[:, :, :, :self.border] = 0.0
            vesselness[:, :, :, -self.border:] = 0.0
            
        B, C, H, W = vesselness.shape
        min_v = vesselness.view(B, -1).min(dim=-1)[0].view(B, 1, 1, 1)
        max_v = vesselness.view(B, -1).max(dim=-1)[0].view(B, 1, 1, 1)
        vesselness = (vesselness - min_v) / (max_v + min_v + 1e-8)
        return vesselness

class MaskedAutoencoderViT(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3,
                 embed_dim=1024, depth=24, num_heads=16,
                 decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
                 mlp_ratio=4., norm_layer=nn.LayerNorm, norm_pix_loss=False,
                 num_classes=1):
        super().__init__()

        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim), requires_grad=False)

        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for _ in range(depth)
        ])
        self.norm = norm_layer(embed_dim)

        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_embed_dim), requires_grad=False)

        self.decoder_blocks = nn.ModuleList([
            Block(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for _ in range(decoder_depth)
        ])
        self.decoder_norm = norm_layer(decoder_embed_dim)
        
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size ** 2 * in_chans, bias=True)
        self.decoder_pred_vessel = nn.Linear(decoder_embed_dim, patch_size ** 2 * 1, bias=True)

        self.norm_pix_loss = norm_pix_loss
        self.initialize_weights()

    def train(self, mode=True):
        return super().train(mode)

    def initialize_weights(self):
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.patch_embed.num_patches ** 0.5), cls_token=True)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        decoder_pos_embed = get_2d_sincos_pos_embed(self.decoder_pos_embed.shape[-1], int(self.patch_embed.num_patches ** 0.5), cls_token=True)
        self.decoder_pos_embed.data.copy_(torch.from_numpy(decoder_pos_embed).float().unsqueeze(0))

        w = self.patch_embed.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

        torch.nn.init.normal_(self.cls_token, std=.02)
        torch.nn.init.normal_(self.mask_token, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def patchify_imgs(self, imgs):
        p = self.patch_embed.patch_size[0]
        h = w = imgs.shape[2] // p
        x = imgs.reshape(shape=(imgs.shape[0], 3, h, p, w, p))
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p * p * 3))
        return x

    def patchify_filter(self, filters):
        p = self.patch_embed.patch_size[0]
        h = w = filters.shape[2] // p
        x = filters.reshape(shape=(filters.shape[0], 1, h, p, w, p))
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(shape=(filters.shape[0], h * w, p * p * 1))
        return x

    def guided_masking(self, x, guidance_map, mask_ratio, epoch_ratio, alpha_0, alpha_T):
        N, L, D = x.shape
        len_keep = int(L * (1 - mask_ratio))
        num_mask = L - len_keep

        alpha_t = alpha_0 + epoch_ratio * (alpha_T - alpha_0)
        target_guided_num = int(num_mask * alpha_t)

        pf = self.patchify_filter(guidance_map)  # (N, L, p^2)
        patch_vessel_pixels = torch.sum(pf, dim=2)  # (N, L)
        vessel_sum = patch_vessel_pixels.sum(dim=1)  # (N,)

        eps = 1e-6
        denom = vessel_sum.unsqueeze(-1) + eps  # (N, 1)
        patch_probs = patch_vessel_pixels / denom  # (N, L)

        ids_shuffle = torch.zeros((N, L), dtype=torch.long, device=x.device)
        zero_mask = (vessel_sum == 0)
        nonzero_mask = ~zero_mask
        all_idx = torch.arange(L, device=x.device).unsqueeze(0).repeat(N, 1)

        if nonzero_mask.any():
            rows_nz = nonzero_mask.nonzero(as_tuple=True)[0]
            for i in rows_nz:
                valid_candidates = (patch_probs[i] > 0).sum().item()
                actual_guided_num = min(target_guided_num, valid_candidates)

                if actual_guided_num > 0:
                    guided_idx_i = torch.multinomial(patch_probs[i], num_samples=actual_guided_num, replacement=False)
                else:
                    guided_idx_i = torch.zeros(0, dtype=torch.long, device=x.device)

                mask_guided_bool_i = torch.zeros(L, dtype=torch.bool, device=x.device)
                if guided_idx_i.numel() > 0:
                    mask_guided_bool_i[guided_idx_i] = True
                
                rem_idx_all_i = all_idx[i][~mask_guided_bool_i]
                num_rand_i = num_mask - guided_idx_i.numel()
                
                if num_rand_i > 0:
                    rand_weight = torch.rand(rem_idx_all_i.shape[0], device=x.device)
                    perm = rem_idx_all_i[torch.argsort(rand_weight)]
                    random_idx_i = perm[:num_rand_i]
                else:
                    random_idx_i = torch.zeros(0, dtype=torch.long, device=x.device)

                mask_idx_i = torch.cat([guided_idx_i, random_idx_i], dim=0)
                keep_bool_i = torch.ones(L, dtype=torch.bool, device=x.device)
                keep_bool_i[mask_idx_i] = False
                keep_idx_i = all_idx[i][keep_bool_i]

                ids_shuffle[i, :] = torch.cat([keep_idx_i, mask_idx_i], dim=0)

        if zero_mask.any():
            rows_z = zero_mask.nonzero(as_tuple=True)[0]
            for j in rows_z:
                perm = torch.randperm(L, device=x.device)
                ids_shuffle[j, :] = perm

        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep].unsqueeze(-1).repeat(1, 1, D)
        x_masked = torch.gather(x, dim=1, index=ids_keep)

        mask = torch.ones((N, L), device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore

    def forward_encoder(self, x, guidance_map, mask_ratio, epoch_ratio, alpha_0, alpha_T):
        x = self.patch_embed(x)
        x = x + self.pos_embed[:, 1:, :]
        x, mask, ids_restore = self.guided_masking(x, guidance_map, mask_ratio, epoch_ratio, alpha_0, alpha_T)

        cls_token = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x, mask, ids_restore

    def forward_decoder(self, x, ids_restore):
        x = self.decoder_embed(x)

        B, N_tokens, D_dec = x.shape
        x_tokens = x[:, 1:, :]
        N_orig = ids_restore.shape[1]
        num_mask_tokens = N_orig + 1 - N_tokens
        mask_tokens = self.mask_token.repeat(B, num_mask_tokens, 1)
        x_ = torch.cat([x_tokens, mask_tokens], dim=1)
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, D_dec))
        x = torch.cat([x[:, :1, :], x_], dim=1)

        x = x + self.decoder_pos_embed

        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)

        pred_img = self.decoder_pred(x)
        pred_img = pred_img[:, 1:, :]

        pred_vessel = self.decoder_pred_vessel(x)
        pred_vessel = pred_vessel[:, 1:, :]

        return pred_img, pred_vessel

    def forward_loss_rec(self, imgs, pred, mask):
        target = self.patchify_imgs(imgs)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1.e-6) ** 0.5
        
        loss = F.smooth_l1_loss(pred, target, beta=1.0, reduction='none')
        loss = loss.mean(dim=-1)
        loss = (loss * mask).sum() / mask.sum()
        return loss

    def forward_loss_vessel(self, vessel_map, pred_vessel, mask):
        target = self.patchify_filter(vessel_map)
        
        loss = F.binary_cross_entropy_with_logits(pred_vessel, target, reduction='none')
        loss = loss.mean(dim=-1)
        loss = (loss * mask).sum() / mask.sum()
        return loss

    def forward(self, imgs, filters=None, mask_ratio=0.75, epoch_ratio=0, alpha_0=0, alpha_T=0.5):
        with torch.no_grad():
            vessel_map_raw = gabor_filter_pytorch_static(imgs, sigmas=[1.5, 3.0], num_orientations=8)
            vessel_map = scipy_batch_region_grow_online(vessel_map_raw, border=20, q=92.0)

        latent, mask, ids_restore = self.forward_encoder(
            imgs, vessel_map, mask_ratio, epoch_ratio, alpha_0, alpha_T
        )

        pred_img, pred_vessel = self.forward_decoder(latent, ids_restore)

        loss_rec = self.forward_loss_rec(imgs, pred_img, mask)

        loss_vessel = self.forward_loss_vessel(vessel_map, pred_vessel, mask)

        loss = loss_rec + 0.5 * loss_vessel
        return loss, loss_rec, loss_vessel, pred_img, mask


def mae_vit_base_patch16_dec512d8b(**kwargs):
    model = MaskedAutoencoderViT(
        patch_size=16, embed_dim=768, depth=12, num_heads=12,
        decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


def mae_vit_large_patch16_dec512d8b(**kwargs):
    model = MaskedAutoencoderViT(
        patch_size=16, embed_dim=1024, depth=24, num_heads=16,
        decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


def mae_vit_huge_patch14_dec512d8b(**kwargs):
    model = MaskedAutoencoderViT(
        patch_size=14, embed_dim=1280, depth=32, num_heads=16,
        decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


mae_vit_base_patch16 = mae_vit_base_patch16_dec512d8b
mae_vit_large_patch16 = mae_vit_large_patch16_dec512d8b
mae_vit_huge_patch14 = mae_vit_huge_patch14_dec512d8b