from torchvision.transforms import transforms
import gc
from typing import Any, Optional, Tuple, Union
from diffusers import StableDiffusionPipeline#, AutoDiffusionPiperlie
import torch
from transformers import CLIPTextModel, CLIPTokenizer
from transformers.modeling_attn_mask_utils import _create_4d_causal_attention_mask, _prepare_4d_attention_mask
from transformers.modeling_outputs import BaseModelOutputWithPooling, BaseModelOutput
# from transformers.modeling_outputs import BaseModelOutputWithPooling
from diffusers import AutoencoderKL, UNet2DConditionModel, PNDMScheduler
from diffusers import LMSDiscreteScheduler
import torch
from PIL import Image, ImageDraw, ImageFont, ImageChops
import pandas as pd
import argparse
import os
import copy
import json
import yaml

def tokenize_and_find_span(tokenizer, haystack, needle, **tokenizer_kwargs):
    output = tokenizer(haystack, **tokenizer_kwargs)

    if (position := haystack.index(needle)) == 0:
        subtokens = tokenizer(needle, add_special_tokens=False).input_ids
    else:
        subtokens   = tokenizer(needle, add_special_tokens=False).input_ids
        subtokens_2 = tokenizer(haystack[position-1] + needle, add_special_tokens=False).input_ids
        if subtokens[0] not in subtokens_2: subtokens = subtokens_2

    idx = 0
    while idx < len(output['input_ids']):
        if all(output.input_ids[idx+i] == tok for i, tok in enumerate(subtokens)): break
        idx += 1
    if idx == len(output['input_ids']):
        return None
    subspan = (idx, idx+len(subtokens))

    return {
        'tokens'   : output,
        'span'     : subspan,
        'subtokens': subtokens
    }

def forward(
        self,
        idx_curr,
        inputs_embeds,
        scale_epsilon,
        idx_layers,
        attention_mask: Optional[torch.Tensor] = None,
        causal_attention_mask: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutput]:
    r"""
    Args:
        inputs_embeds (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`):
            Optionally, instead of passing `input_ids` you can choose to directly pass an embedded representation.
            This is useful if you want more control over how to convert `input_ids` indices into associated vectors
            than the model's internal embedding lookup matrix.
        attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
            Mask to avoid performing attention on padding token indices. Mask values selected in `[0, 1]`:

            - 1 for tokens that are **not masked**,
            - 0 for tokens that are **masked**.

            [What are attention masks?](../glossary#attention-mask)
        causal_attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
            Causal mask for the text model. Mask values selected in `[0, 1]`:

            - 1 for tokens that are **not masked**,
            - 0 for tokens that are **masked**.

            [What are attention masks?](../glossary#attention-mask)
        output_attentions (`bool`, *optional*):
            Whether or not to return the attentions tensors of all attention layers. See `attentions` under
            returned tensors for more detail.
        output_hidden_states (`bool`, *optional*):
            Whether or not to return the hidden states of all layers. See `hidden_states` under returned tensors
            for more detail.
        return_dict (`bool`, *optional*):
            Whether or not to return a [`~utils.ModelOutput`] instead of a plain tuple.
    """
    output_attentions = output_attentions if output_attentions is not None else text_encoder.text_model.encoder.config.output_attentions
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else text_encoder.text_model.encoder.config.output_hidden_states
    )
    return_dict = return_dict if return_dict is not None else text_encoder.text_model.encoder.config.use_return_dict

    encoder_states = () if output_hidden_states else None
    all_attentions = () if output_attentions else None

    hidden_states = inputs_embeds

    for idx, encoder_layer in enumerate(self.layers):
        if output_hidden_states:
            encoder_states = encoder_states + (hidden_states,)
        if self.gradient_checkpointing and self.training:
            layer_outputs = self._gradient_checkpointing_func(
                encoder_layer.__call__,
                hidden_states,
                attention_mask,
                causal_attention_mask,
                output_attentions,
            )
        else:
            layer_outputs = encoder_layer(
                hidden_states,
                attention_mask,
                causal_attention_mask,
                output_attentions=output_attentions,
            )

        hidden_states = layer_outputs[0]

        # Store original before corruption (in the last few layers)
        # print(len(self.layers))
        # if idx > len(self.layers) - 5:
        if idx > len(self.layers) - idx_layers:
            print(len(self.layers), idx_curr)

            # Apply corruption
            epsilon = torch.randn_like(hidden_states[0, idx_curr[0]:idx_curr[1]])
            hidden_states[:, idx_curr[0]:idx_curr[1]] = hidden_states[:, idx_curr[0]:idx_curr[1]] + (scale_epsilon*epsilon)

        if output_attentions:
            all_attentions = all_attentions + (layer_outputs[1],)

    if output_hidden_states:
        encoder_states = encoder_states + (hidden_states,)

    if not return_dict:
        return tuple(v for v in [hidden_states, encoder_states, all_attentions] if v is not None)
    return BaseModelOutput(
        last_hidden_state=hidden_states, hidden_states=encoder_states, attentions=all_attentions
    )


def currTextEncoder(input_ids, text_encoder, batch_size, idx_curr, torch_device, scale_epsilon, idx_layers, return_dict=False, attention_mask=None):
    if input_ids is None:
            raise ValueError("You have to specify input_ids")

    input_shape = input_ids.size()
    input_ids = input_ids.view(-1, input_shape[-1])

    hidden_states = text_encoder.text_model.embeddings(input_ids=input_ids).to(torch_device)
    # epsiolon = torch.randn_like(hidden_states[0, idx_curr[0]:idx_curr[1]])
    # hidden_states[:, idx_curr[0]:idx_curr[1]] = hidden_states[:, idx_curr[0]:idx_curr[1]] + epsiolon
    causal_attention_mask = _create_4d_causal_attention_mask(
            input_shape, hidden_states.dtype, device=hidden_states.device
        )
        # expand attention_mask
    if attention_mask is not None:
        # [bsz, seq_len] -> [bsz, 1, tgt_seq_len, src_seq_len]
        attention_mask = _prepare_4d_attention_mask(attention_mask, hidden_states.dtype)

    # encoder_outputs = text_encoder.text_model.encoder(
    #     inputs_embeds=hidden_states,
    #     attention_mask=attention_mask,
    #     causal_attention_mask=causal_attention_mask,
    #     # output_attentions=output_attentions,
    #     # output_hidden_states=output_hidden_states,
    #     return_dict=return_dict,
    # )
    base_output = forward(
        text_encoder.text_model.encoder,
        idx_curr,
        inputs_embeds=hidden_states,
        scale_epsilon=scale_epsilon,
        idx_layers=idx_layers,
        attention_mask=attention_mask,
        causal_attention_mask=causal_attention_mask,
        # output_attentions=output_attentions,
        # output_hidden_states=output_hidden_states,
        return_dict=return_dict,
    )
    # last_hidden_state = layer_outputs[0]

    last_hidden_state = text_encoder.text_model.final_layer_norm(base_output[0])

    if text_encoder.text_model.eos_token_id == 2:
        # The `eos_token_id` was incorrect before PR #24773: Let's keep what have been done here.
        # A CLIP model with such `eos_token_id` in the config can't work correctly with extra new tokens added
        # ------------------------------------------------------------
        # text_embeds.shape = [batch_size, sequence_length, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        # casting to torch.int for onnx compatibility: argmax doesn't support int64 inputs with opset 14
        pooled_output = last_hidden_state[
            torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device),
            input_ids.to(dtype=torch.int, device=last_hidden_state.device).argmax(dim=-1),
        ]
    else:
        # The config gets updated `eos_token_id` from PR #24773 (so the use of exta new tokens is possible)
        pooled_output = last_hidden_state[
            torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device),
            # We need to get the first position of `eos_token_id` value (`pad_token_ids` might equal to `eos_token_id`)
            (input_ids.to(dtype=torch.int, device=last_hidden_state.device) == text_encoder.text_model.eos_token_id)
            .int()
            .argmax(dim=-1),
        ]
    return last_hidden_state
    # if not return_dict:
    #     return (last_hidden_state, pooled_output) + encoder_outputs[1:]

    # return BaseModelOutputWithPooling(
    #     last_hidden_state=last_hidden_state,
    #     pooler_output=pooled_output,
    #     hidden_states=encoder_outputs.hidden_states,
    #     attentions=encoder_outputs.attentions,
    # )

def currForwardClip(prompt, needle, tokenizer, text_encoder, torch_device, scale_epsilon, idx_layers):
    batch_size = len(prompt)

    dict_curr = tokenize_and_find_span(tokenizer=tokenizer, haystack=prompt[0], needle=needle)
    idx_curr = dict_curr["span"] if dict_curr else dict_curr

    text_inputs = tokenizer(prompt, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
    # print(text_inputs)
    text_embeddings = text_encoder(text_inputs.input_ids.to(torch_device))[0]
    curr_text_embeddings = currTextEncoder(text_inputs.input_ids.to(torch_device), text_encoder, batch_size, idx_curr, torch_device, scale_epsilon, idx_layers, attention_mask=None)#text_inputs.attention_mask.to(torch_device))
    # print(curr_text_embeddings)
    max_length = text_inputs.input_ids.shape[-1]
    uncond_input = tokenizer(
        [""] * batch_size, padding="max_length", max_length=max_length, return_tensors="pt"
    )
    uncond_embeddings = text_encoder(uncond_input.input_ids.to(torch_device))[0]

    # ORIGINAL CODE
    text_embeddings = torch.cat([uncond_embeddings, text_embeddings])
    curr_text_embeddings = torch.cat([uncond_embeddings, curr_text_embeddings])

    # TESTING PROJECTION EMBEDDINGS
    return text_embeddings, curr_text_embeddings


i, j = 0, 0


def denoising(UNET, latents, embeddings, scheduler, num_inference_steps):
    scheduler.set_timesteps(num_inference_steps)
    for t in tqdm(scheduler.timesteps):
        latent_model_input = torch.cat([latents]*2)
        latent_model_input = scheduler.scale_model_input(latent_model_input, timestep=t)

        with torch.no_grad():
            noise_pred = UNET(latent_model_input, t, encoder_hidden_states=embeddings).sample
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)

        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
        # compute the previous noisy sample x_t -> x_t-1
        latents = scheduler.step(noise_pred, t, latents).prev_sample
    return latents

def get_images(vae, latents, scale_factor=1/0.18215):
    # scale
    latents = scale_factor * latents

    # decode vae
    with torch.no_grad():
        image = vae.decode(latents).sample
    # clamp to generate image
    image = (image / 2 + 0.5).clamp(0, 1)
    image = image.detach().cpu().permute(0, 2, 3, 1).numpy()
    images = (image * 255).round().astype("uint8")
    # get PIL Images
    pil_images = [Image.fromarray(image) for image in images]

    return pil_images

def load_prompts_and_needles(version_config):
    if version_config['type'] == 'json':
        with open(version_config['file'], 'r') as f:
            data = json.load(f)
        prompts = data[version_config['prompts_key']]
        needles = data[version_config['needle_key']]
    elif version_config['type'] == 'text':
        try:
            with open(version_config['file'], 'r') as f:
                prompts = [line.strip() for line in f.readlines()]
        except FileNotFoundError:
            print(f"Warning: {version_config['file']} not found. Using empty prompts.")
            prompts = []
        needle = version_config['needle']
        if isinstance(needle, str):
            needles = needle
        else:
            needles = needle  # if list
    return prompts, needles

if __name__ == "__main__":

    # Load config
    with open("config_data_curation.yaml", "r") as f:
        config = yaml.safe_load(f)

    model_version = config["model_version"]
    num_samples = config["num_samples"]
    idx_layers = config["idx_layers"]

    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=str, required=True)
    args = parser.parse_args()
    version = args.version

    # Load models after getting model_version
    device = "cuda:2"
    vae = AutoencoderKL.from_pretrained(model_version, subfolder="vae")
    tokenizer = CLIPTokenizer.from_pretrained(model_version, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_version, subfolder="text_encoder")
    unet = UNet2DConditionModel.from_pretrained(model_version, subfolder="unet")
    scheduler = LMSDiscreteScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", num_train_timesteps=1000)

    vae.to(device)
    text_encoder.to(device)
    unet.to(device)
    torch_device = device

    seed = 42
    case_numbers = 0
    scale_epsilon = 2

    # Load prompts
    version_config = config['versions'][version]
    prompts, needles = load_prompts_and_needles(version_config)

    # Special handling for object version
    if version == "object":
        if isinstance(needles, str):
            needles = [needles] * len(prompts)
        else:
            needles = needles * len(prompts) if len(needles) == 1 else needles

    # version = "nsfw" #"brad pitt" "van gogh"
    if version == "nsfw":
        save_dir = "NSFW"
    elif version == "celeb":
        save_dir = "CELEB"
    elif version == "art":
        save_dir = "ART"
    elif version == "object":
        save_dir = "OBJECT"

    os.makedirs(f"{save_dir}-BASE", exist_ok=True)
    os.makedirs(f"{save_dir}-CORR", exist_ok=True)
    for idx, row in enumerate(prompts):
        prompt = [row]*num_samples

        height = 512                        # default height of Stable Diffusion
        width = 512                        # default width of Stable Diffusion
        num_inference_steps = 50           # Number of denoising steps

        guidance_scale = 7.5            # Scale for classifier-free guidance

        generator = torch.manual_seed(seed)    # Seed generator to create the inital latent noise

        batch_size = len(prompt)

        if isinstance(needles, list):
            for needle in needles:
                if needle in prompt[0].lower():
                    print(prompt, needle)
                    text_embeddings, curr_text_embeddings = currForwardClip(prompt=prompt,
                    needle=needle,
                    tokenizer=tokenizer,
                    text_encoder=text_encoder,
                    torch_device=torch_device,
                    scale_epsilon=scale_epsilon,
                    idx_layers=idx_layers)
                    break  # assume one match per prompt for simplicity
        else:
            needle = needles
            text_embeddings, curr_text_embeddings = currForwardClip(prompt=prompt,
                                                                    needle=needle,
                                                                    tokenizer=tokenizer,
                                                                    text_encoder=text_encoder,
                                                                    torch_device=torch_device,
                                                                    scale_epsilon=scale_epsilon,
                                                                    idx_layers=idx_layers
                                                                    )
        latents = torch.randn(
            (batch_size, unet.in_channels, height // 8, width // 8)
        )
        latents = latents.to(torch_device)

        latents = latents * scheduler.init_noise_sigma
        latents_curr = copy.deepcopy(latents)

        from tqdm.auto import tqdm

        scheduler.set_timesteps(num_inference_steps)

        ## BASIC CALCULATION
        latents = denoising(UNET=unet,
                            latents=latents,
                            embeddings=text_embeddings,
                            scheduler=scheduler,
                            num_inference_steps=num_inference_steps
                            )
        latents_curr = denoising(UNET=unet,
                            latents=latents_curr,
                            embeddings=curr_text_embeddings,
                            scheduler=scheduler,
                            num_inference_steps=num_inference_steps
                            )

        pil_images_concept = get_images(vae=vae,
                                    latents=latents
                                    )
        pil_images_curr = get_images(vae=vae,
                                    latents=latents_curr
                                    )
        combined_images = []

        for idx1, images in enumerate(pil_images_concept):
            images.save(f"{save_dir}-BASE/{idx}_{idx1}.png")
        for idx1, images in enumerate(pil_images_curr):
            images.save(f"{save_dir}-CORR/{idx}_{idx1}.png")

        del pil_images_concept, pil_images_curr, latents, latents_curr, text_embeddings, curr_text_embeddings

        torch.cuda.empty_cache()
        gc.collect()
        i+=1
        j+=1
        # break
