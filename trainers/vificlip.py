import os
import os.path as osp
from collections import OrderedDict
import math

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast

from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from trainers import motion_flow

_tokenizer = _Tokenizer()


def load_clip_to_cpu(cfg):
    backbone_name = cfg.MODEL.ARCH
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    design_details = {"trainer": 'ViFi_CLIP',
                      "vision_depth": cfg.TRAINER.ViFi_CLIP.PROMPT_DEPTH_VISION,
                      "language_depth": cfg.TRAINER.ViFi_CLIP.PROMPT_DEPTH_TEXT,
                      "vision_ctx": cfg.TRAINER.ViFi_CLIP.N_CTX_VISION,
                      "language_ctx": cfg.TRAINER.ViFi_CLIP.N_CTX_TEXT}
    model = clip.build_model(state_dict or model.state_dict(), design_details)

    return model


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection

        return x


class VLPromptLearner(nn.Module):
    def __init__(self, cfg, classnames, clip_model, logger):
        super().__init__()
        dtype = clip_model.dtype
        self.use_prompt_stage = cfg.TRAINER.ViFi_CLIP.PROMPT_MODEL
        ctx_init = cfg.TRAINER.ViFi_CLIP.CTX_INIT
        ZS_evaluation = cfg.TRAINER.ViFi_CLIP.ZS_EVAL
        if ZS_evaluation:
            text_aug = f"{{}}"
            tokenized_prompts = torch.cat([clip.tokenize(text_aug.format(c), context_length=77) for c in classnames])
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype).cuda()
            self.register_buffer("complete_text_embeddings", embedding)
            self.tokenized_prompts = tokenized_prompts  # torch.Tensor
        elif self.use_prompt_stage:
            n_cls = len(classnames)
            # Make sure Language depth >= 1
            assert cfg.TRAINER.ViFi_CLIP.PROMPT_DEPTH_TEXT >= 1, "In VL prompting, Language prompt depth should be >=1" \
                                                        "\nPlease use VPT trainer if you want to learn only vision " \
                                                        "branch  "
            n_ctx = cfg.TRAINER.ViFi_CLIP.N_CTX_TEXT
            ctx_dim = clip_model.ln_final.weight.shape[0]

            if ctx_init and (n_ctx) <= 4:
                # use given words to initialize context vectors
                ctx_init = ctx_init.replace("_", " ")
                n_ctx = n_ctx
                prompt = clip.tokenize(ctx_init)
                with torch.no_grad():
                    embedding = clip_model.token_embedding(prompt).type(dtype)
                ctx_vectors = embedding[0, 1: 1 + n_ctx, :]
                prompt_prefix = ctx_init
            else:
                # random initialization
                ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
                nn.init.normal_(ctx_vectors, std=0.02)
                prompt_prefix = " ".join(["X"] * n_ctx)
            logger.info(f"V-L design")
            logger.info(f'Initial text context: "{prompt_prefix}"')
            logger.info(f"Number of context words (tokens) for Language prompting: {n_ctx}")
            logger.info(f"Number of context words (tokens) for Vision prompting: {cfg.TRAINER.ViFi_CLIP.N_CTX_VISION}")
            self.ctx = nn.Parameter(ctx_vectors)

            classnames = [name.replace("_", " ") for name in classnames]
            prompts = [prompt_prefix + " " + name + "." for name in classnames]

            tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])  # (n_cls, n_tkn)
            with torch.no_grad():
                embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

            # These token vectors will be saved when in save_model(),
            # but they should be ignored in load_model() as we want to use
            # those computed using the current class names
            self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
            self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])  # CLS, EOS
            self.n_cls = n_cls
            self.tokenized_prompts = tokenized_prompts  # torch.Tensor
        else:
            # No prompting
            ctx_init = ctx_init.replace("_", " ")
            prompt_prefix = ctx_init
            prompts = [prompt_prefix + " " + name + "." for name in classnames]
            tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])  # (n_cls, n_tkn)
            with torch.no_grad():
                embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)
            self.register_buffer("complete_text_embeddings", embedding)
            self.tokenized_prompts = tokenized_prompts  # torch.Tensor

    def construct_prompts(self, ctx, prefix, suffix, label=None):
        # dim0 is either batch_size (during training) or n_cls (during testing)
        # ctx: context tokens, with shape of (dim0, n_ctx, ctx_dim)
        # prefix: the sos token, with shape of (n_cls, 1, ctx_dim)
        # suffix: remaining tokens, with shape of (n_cls, *, ctx_dim)

        if label is not None:
            prefix = prefix[label]
            suffix = suffix[label]

        prompts = torch.cat(
            [
                prefix,  # (dim0, 1, dim)
                ctx,  # (dim0, n_ctx, dim)
                suffix,  # (dim0, *, dim)
            ],
            dim=1,
        )

        return prompts

    def forward(self):
        if self.use_prompt_stage:
            ctx = self.ctx
            if ctx.dim() == 2:
                ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

            prefix = self.token_prefix
            suffix = self.token_suffix
            prompts = self.construct_prompts(ctx, prefix, suffix)
        else:
            prompts = self.complete_text_embeddings

        return prompts


class ViFiCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model, logger):
        super().__init__()
        self.prompt_learner = VLPromptLearner(cfg, classnames, clip_model, logger)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype
        # MOTION_HEAD=1: zero-initialised motion branch added to the ViFi-CLIP logits.
        #   MOTION_SEGS=S : split the T frames into S segments and use the S-1 differences
        #                   between neighbouring segment means (S=2: late half - early half).
        #   MOTION_TEXT=1 : build each class's motion vector from its text embedding through a
        #                   shared zero-initialised matrix W (one per difference) instead of
        #                   learning a free vector per class.
        # Starts exactly as ViFi-CLIP and only adds what the order-sensitive feature can explain.
        self.use_motion = os.environ.get('MOTION_HEAD', '0') == '1'
        if self.use_motion:
            dim = clip_model.visual.output_dim
            self.motion_segs = int(os.environ.get('MOTION_SEGS', '2'))
            self.motion_text = os.environ.get('MOTION_TEXT', '0') == '1'
            # MOTION_POOL=arp: one order feature with weights rising linearly from -1 (first frame)
            #                  to +1 (last frame), i.e. approximate rank pooling (Bilen et al.).
            self.motion_pool = os.environ.get('MOTION_POOL', 'seg')
            n_diff = 1 if self.motion_pool == 'arp' else self.motion_segs - 1
            # MOTION_DIR=0: drop the order (direction) score, e.g. to use MOTION_SPEED on its own
            self.motion_dir = os.environ.get('MOTION_DIR', '1') != '0'
            if not self.motion_dir:
                pass
            elif self.motion_text:
                self.motion_proto_W = nn.Parameter(torch.zeros(n_diff, dim, dim))
            else:
                self.motion_proto = nn.Parameter(torch.zeros(n_diff, len(classnames), dim))
            # MOTION_SPEED=1: the order feature above is L2-normalised, so it keeps only the
            # direction of change and drops how much the frames change. This adds that amount back
            # as one scalar per video (mean distance between neighbouring normalised frame
            # embeddings) with one zero-initialised weight per class.
            self.motion_speed = os.environ.get('MOTION_SPEED', '0') == '1'
            if self.motion_speed:
                self.motion_proto_speed = nn.Parameter(torch.zeros(len(classnames)))
        # ORDER_TOKEN=1: order token inside the image encoder (clip/model.py, attention_with_order_token)
        #   in blocks ORDER_TOKEN_LAYERS (default 8,9,10,11), one learnable gate per block.
        self.use_order_token = os.environ.get('ORDER_TOKEN', '0') == '1'
        if self.use_order_token:
            blocks = clip_model.visual.transformer.resblocks
            self.ot_blocks = [int(i) for i in os.environ.get('ORDER_TOKEN_LAYERS', '8,9,10,11').split(',')]
            init = float(os.environ.get('OT_INIT', '-6'))
            for i in self.ot_blocks:
                blocks[i].order_gate = nn.Parameter(torch.tensor(init))
        # MOTION_FLOW=1: sliced motion transport on patch tokens (trainers/motion_flow.py).
        #   logit_c += logit_scale * rho * <feats / scale, W_c>, feats = (up, down, side, out, in),
        #   W zero-initialised, rho = share of motion that survives the fixed filters.
        #   Only W is learned; the measurement sends no gradient into the encoder.
        self.use_flow = os.environ.get('MOTION_FLOW', '0') == '1'
        if self.use_flow:
            vis = clip_model.visual
            vis.keep_tokens = True
            n_blocks = len(vis.transformer.resblocks)
            self.mf_token_layer = int(os.environ.get('MF_TOKEN_LAYER', '8')) % n_blocks
            vis.transformer.keep_layers = [self.mf_token_layer]
            self.mf_attn_layer = int(os.environ.get('MF_ATTN_LAYER', '-1'))
            vis.transformer.resblocks[self.mf_attn_layer].keep_attn = True
            self.mf_idx = motion_flow.axis_index()
            self.motion_flow_W = nn.Parameter(torch.zeros(len(classnames), len(self.mf_idx)))
            # running scale of each feature (like BatchNorm without centring), saved with the model
            self.register_buffer('mf_scale', torch.ones(len(self.mf_idx)))
            self.register_buffer('mf_ready', torch.zeros(()))

    def flow_inputs(self, b, t, layer=None):
        """Patch tokens [B,T,N,D] and CLS->patch attention [B,T,N] kept by the last image-encoder call."""
        vis = self.image_encoder
        tok = vis.layer_tokens[self.mf_token_layer if layer is None else layer]
        n = tok.shape[1]
        tok = tok.view(b, t, n, -1)
        att = vis.transformer.resblocks[self.mf_attn_layer].last_attn
        att = att[:, 1:1 + n].reshape(b, t, n) if att is not None else None
        return tok, att

    def forward(self, image):
        tokenized_prompts = self.tokenized_prompts
        logit_scale = self.logit_scale.exp()
        prompts = self.prompt_learner()

        # b = image.shape[0]
        # Lets encode the video into required format
        b, t, c, h, w = image.size()
        # Remove the batch dimensions
        image = image.reshape(-1, c, h, w)
        if self.use_order_token:
            for i in self.ot_blocks:
                self.image_encoder.transformer.resblocks[i].n_frames = t
        # Now pass the image into CLIP visual encoder
        image_features = self.image_encoder(image.type(self.dtype))
        # Now again attach the batch dimensions
        image_features = image_features.view(b, t, -1)  # [B, T, 512]
        frames_f = image_features
        # Now take the mean along the temporal direction
        # TDIFF_ALPHA>0: add an order-sensitive term (late-half mean - early-half mean), no new parameters
        alpha = float(os.environ.get('TDIFF_ALPHA', '0'))
        if alpha > 0:
            half = t // 2
            mean_f = image_features.mean(dim=1)
            diff_f = image_features[:, half:].mean(dim=1) - image_features[:, :half].mean(dim=1)
            image_features = mean_f / mean_f.norm(dim=-1, keepdim=True) \
                + alpha * diff_f / (diff_f.norm(dim=-1, keepdim=True) + 1e-6)
        else:
            image_features = image_features.mean(dim=1, keepdim=False)  # image features are now ready

        # Finally, make the text features
        text_features = self.text_encoder(prompts, tokenized_prompts)

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        logits = logit_scale * image_features @ text_features.t()

        if self.use_motion:
            # order-sensitive features: differences between neighbouring segment means
            # (sign flips when the video is reversed)
            frames = frames_f.float()
            if self.motion_pool == 'arp':
                w = torch.linspace(-1.0, 1.0, t, device=frames.device)                              # [T]
                diff_f = (frames * w[None, :, None]).mean(dim=1, keepdim=True)                      # [B,1,D]
            else:
                segs = torch.stack([c.mean(dim=1) for c in frames.chunk(self.motion_segs, dim=1)], dim=1)  # [B,S,D]
                diff_f = segs[:, 1:] - segs[:, :-1]                                                 # [B,S-1,D]
            diff_f = diff_f / (diff_f.norm(dim=-1, keepdim=True) + 1e-6)
            if self.motion_dir:
                if self.motion_text:
                    # class motion vectors from text: P[s, c] = W[s] @ text[c]
                    protos = torch.einsum('cd,sed->sce', text_features.float(), self.motion_proto_W.float())
                else:
                    protos = self.motion_proto.float()                                              # [S-1,C,D]
                logits = logits + logit_scale * torch.einsum('bsd,scd->bc', diff_f, protos)
            if self.motion_speed:
                fn = frames / (frames.norm(dim=-1, keepdim=True) + 1e-6)                            # [B,T,D]
                speed = (fn[:, 1:] - fn[:, :-1]).norm(dim=-1).mean(dim=1)                           # [B]
                logits = logits + logit_scale * speed[:, None] * self.motion_proto_speed.float()[None, :]

        if self.use_flow:
            with torch.no_grad():
                tok, att = self.flow_inputs(b, t)
                feats, rho = motion_flow.features(tok, att)                                         # [B,5], [B]
                feats = feats[:, self.mf_idx]
                if self.training:
                    cur = feats.abs().mean(0).clamp(min=1e-6)
                    if self.mf_ready.item() == 0:
                        self.mf_scale.copy_(cur)
                        self.mf_ready.fill_(1)
                    else:
                        self.mf_scale.mul_(0.99).add_(0.01 * cur)
                f = feats / self.mf_scale
            logits = logits + logit_scale * rho[:, None] * (f @ self.motion_flow_W.float().t())

        return logits


def returnCLIP(config, logger=None,
               class_names=None):
    logger.info(f"Loading CLIP (backbone: {config.MODEL.ARCH})")
    clip_model = load_clip_to_cpu(config)

    logger.info("Building ViFi-CLIP CLIP")
    model = ViFiCLIP(config, class_names, clip_model, logger)

    if config.TRAINER.ViFi_CLIP.PROMPT_MODEL:
        logger.info("Turning off gradients in both the image and the text encoder")
        name_to_update = "prompt_learner"
        for name, param in model.named_parameters():
            if name_to_update not in name:
                # Make sure that VPT prompts are updated
                if "VPT" in name:
                    param.requires_grad_(True)
                else:
                    param.requires_grad_(False)
    else:
        # Now need to control freezing of CLIP for fine-tuning
        train_complete_clip = config.TRAINER.ViFi_CLIP.USE
        if train_complete_clip == "both":
            logger.info("Turning on gradients for COMPLETE ViFi-CLIP model")
            for name, param in model.named_parameters():
                param.requires_grad_(True)
        else:
            if train_complete_clip == "image":
                logger.info("Turning on gradients for image side the ViFi-CLIP model")
                for name, param in model.named_parameters():
                    if "image_encoder" in name:  # replace by "text_encoder" incase you want to freeze text
                        param.requires_grad_(True)
                    else:
                        param.requires_grad_(False)
            else:
                logger.info("Turning on gradients for TEXT side the ViFi-CLIP model")
                for name, param in model.named_parameters():
                    if "text_encoder" in name:  # replace by "text_encoder" incase you want to freeze text
                        param.requires_grad_(True)
                    else:
                        param.requires_grad_(False)
    # Double check
    enabled = set()
    for name, param in model.named_parameters():
        if param.requires_grad:
            enabled.add(name)
    logger.info(f"Parameters to be updated: {enabled}")
    logger.info(f"Total learnable items: {len(enabled)}")
    model.float()
    return model
