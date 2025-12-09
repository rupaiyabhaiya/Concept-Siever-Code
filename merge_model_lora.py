"""
This script shows a naive way, may be not so elegant, to load Lora (safetensors) weights in to diffusers model

For the mechanism of Lora, please refer to https://github.com/cloneofsimo/lora

Copyright 2023: Haofan Wang, Qixun Wang
"""

import torch
from safetensors.torch import load_file
from diffusers import StableDiffusionPipeline
from diffusers import DPMSolverMultistepScheduler, EulerDiscreteScheduler
from diffusers import UNet2DConditionModel
from diffusers import DDIMScheduler
import gc
from accelerate import Accelerator
import torch.nn.functional as F
from math import sqrt
import argparse
import pandas as pd
import re
import os
from tqdm import tqdm as tqdm
from PIL import Image
from einops import rearrange
import copy
import yaml

def merge_models(pipeline, state_dict, state_dict2, dorat, q, alpha, scale):
    print("Scale:", scale)
    visited = []
    count = 0
    for key in state_dict:
        k = key.split(".")
        # print(key)
        # continue
        if "lora_" in key:
            lookup = ".".join(k[1:-2]) + ".weight"
        else:
            lookup = ".".join(k[1:-3]) + ".weight"

        if key in visited or "magnitude" in key:
            continue
        if "lora_" in key:
            if "lora_B" in key:
                magnitude_key = key.replace("lora_B.weight", "lora_magnitude_vector")
            else:
                magnitude_key = key.replace("lora_A.weight", "lora_magnitude_vector")
        else:
            if "lora.down" in key:
                magnitude_key = key.replace("lora.down.weight", "lora_magnitude_vector")
            else:
                magnitude_key = key.replace("lora.up.weight", "lora_magnitude_vector") 

        curr_layer = pipeline.unet.state_dict()[lookup]
        if len(curr_layer.shape) == 2:
            d = state_dict[magnitude_key].shape[0]
        else:
            d = state_dict[magnitude_key].shape[1]
        layer_score = torch.norm(state_dict[magnitude_key] - state_dict2[magnitude_key])/sqrt(d)
        if layer_score < dorat: 
            continue

        useful_key = magnitude_key.replace(r".lora_magnitude_vector", "").replace(r"unet.", "")
        # print(f"\"{useful_key}\",")#
        count+=1

        pair_keys = []
        if "lora_" in key:
            if 'lora_B' in key:
                pair_keys.append(key.replace('lora_B', 'lora_A'))
                pair_keys.append(key)
            else:
                pair_keys.append(key)
                pair_keys.append(key.replace('lora_A', 'lora_B'))
        else:
            if 'lora.down' in key:
                pair_keys.append(key)
                pair_keys.append(key.replace('lora.down', 'lora.up'))
            else:
                pair_keys.append(key.replace('lora.up', 'lora.down'))
                pair_keys.append(key)

        if True:
            weight_up = state_dict[pair_keys[0]].to(torch.float32)
            weight_down = state_dict[pair_keys[1]].to(torch.float32)
            magnitude = state_dict[magnitude_key].to(torch.float32)
            weight_up2 = state_dict2[pair_keys[0]].to(torch.float32)
            weight_down2 = state_dict2[pair_keys[1]].to(torch.float32)
            magnitude2 = state_dict2[magnitude_key].to(torch.float32)
            del_w, del_w2 = None, None
            if len(curr_layer.shape) == 2:
                del_w  = torch.mm(weight_down, weight_up)
                del_w2 = torch.mm(weight_down2, weight_up2)
            else:#elif "conv" in key:
                if curr_layer.size()[2:4] == (1, 1):
                    # conv2d 1x1
                    del_w = (weight_down.squeeze(3).squeeze(2) @ weight_up.squeeze(3).squeeze(2)).unsqueeze(2).unsqueeze(3)
                    del_w2 = (weight_down2.squeeze(3).squeeze(2) @ weight_up2.squeeze(3).squeeze(2)).unsqueeze(2).unsqueeze(3)
                else:
                    del_w = F.conv2d(
                            weight_up.permute(1, 0, 2, 3),
                            weight_down,
                        ).permute(1, 0, 2, 3)
                    del_w2 = F.conv2d(
                            weight_up2.permute(1, 0, 2, 3),
                            weight_down2,
                        ).permute(1, 0, 2, 3)
            if len(curr_layer.shape) == 2:
                dir_sim = torch.cosine_similarity(del_w.reshape(del_w.shape[0], -1), del_w2.reshape(del_w2.shape[0], -1), dim=1)
            else:
                dir_sim = rearrange(torch.cosine_similarity(rearrange(del_w, "k a c d -> k (a c d)"), rearrange(del_w2, "k a c d -> k (a c d)"), dim=1), "k -> 1 k 1 1")

            mag_diff = torch.abs(magnitude - magnitude2)
            score = dir_sim/(mag_diff + 1e-5)
            mask = score <= torch.quantile(score, q=q)#min(0, torch.quantile(score, q=q))#dir_sim < -0.99#1/sqrt(2)
            # mask = score <= torch.quantile(score, q=q if "to_v" not in useful_key and "to_o" not in useful_key else 0.2)
            mask = mask.reshape(magnitude.shape)

            m_1, m_2 = torch.zeros_like(magnitude), torch.zeros_like(magnitude)
            m_1[mask], m_2[mask] = magnitude[mask], magnitude2[mask]
            magnitude, magnitude2 = m_1, m_2

            # # NON BRAD PITT
            # V1 = curr_layer + scale*del_w
            # V2 = curr_layer + scale*del_w2

            # # Brad Pitt main
            # V1 = del_w
            # V2 = del_w2

            # Brad Pitt
            V1 = scale*del_w
            V2 = scale*del_w2

            s1 = magnitude.shape
            if len(V1.shape) == 2:
                magnitude  /= torch.norm(V1, dim=1)
                magnitude2 /= torch.norm(V2, dim=1)
            else:
                magnitude  /= V1.norm(p=2, dim=(1, 2, 3), keepdim=True).transpose(1, 0)
                magnitude2 /= V2.norm(p=2, dim=(1, 2, 3), keepdim=True).transpose(1, 0)
            
            if len(curr_layer.shape) == 2:
                V1 = magnitude.view(-1, 1) * V1
                V2 = magnitude2.view(-1, 1) * V2
            elif "conv" in key:
                V1 = magnitude.permute(1, 0, 2, 3) * V1
                V2 = magnitude2.permute(1, 0, 2, 3) * V2
            else:
                V1 = magnitude * V1
                V2 = magnitude * V2

            task_vector = (V1 - V2)
            task_vector = task_vector.type(curr_layer.dtype)

            pipeline.unet.state_dict()[lookup] += (alpha * task_vector)

        for item in pair_keys:
            visited.append(item)

    return pipeline


def get_images(pipeline, latents, scale_factor=1/0.18215):
    # scale
    latents = scale_factor * latents

    # decode vae
    image = pipeline.vae.decode(latents).sample
    # clamp to generate image
    image = (image / 2 + 0.5).clamp(0, 1)
    image = image.detach().cpu().permute(0, 2, 3, 1).numpy()
    images = (image * 255).round().astype("uint8")
    # get PIL Images
    pil_images = [Image.fromarray(image) for image in images]
    return pil_images

def combine_images_horizontally(Images):
    widths, heights = zip(*(img.size for img in Images))
    new_img = Image.new('RGB', (sum(widths), max(heights)))
    for i, img in enumerate(Images): new_img.paste(img, (sum(widths[:i]), 0))
    return new_img


def get_embeddings(prompt, pipeline, device):
    batch_size = len(prompt)
    text_inputs = pipeline.tokenizer(prompt, 
                                     padding="max_length", 
                                     max_length=pipeline.tokenizer.model_max_length, 
                                     truncation=True, 
                                     return_tensors="pt"
                                     )
    text_embeddings = pipeline.text_encoder(text_inputs.input_ids.to(device))[0]

    max_length = text_inputs.input_ids.shape[-1]
    uncond_input = pipeline.tokenizer(
        [""] * batch_size, padding="max_length", max_length=max_length, return_tensors="pt"
    )
    uncond_embeddings = pipeline.text_encoder(uncond_input.input_ids.to(device))[0]

    text_embeddings = torch.cat([uncond_embeddings, text_embeddings])

    return text_embeddings

### RUN CLASSIFIER FREE GUIDANCE #####
def apply_cfg(noise_pred_full, guidance_scale=7.5):
    noise_pred_uncond, noise_pred = noise_pred_full.chunk(2)
    return noise_pred_uncond + guidance_scale * (noise_pred - noise_pred_uncond)


### RUN THE DDIM STEPS ####
def run_ddim_pipeline(pipeline, 
                      prompt, 
                      seed, 
                      device, 
                      outfolder, 
                      num_inference_steps=50, 
                      height=512, 
                      width=512,
                      unet = None,
                      index=0):

    batch_size = len(prompt)
    # print(batch_size)
    # exit(0)
    guidance_scale = 7.5

    # print(prompt, type(prompt))
    text_embeddings = get_embeddings(prompt=prompt, 
                                     pipeline=pipeline, 
                                     device=device
                                     )

    seed = seed
    generator = torch.Generator(device=device).manual_seed(seed)
    
    latents = torch.randn(
        (batch_size, 
         pipeline.unet.config.in_channels, 
         height // 8, 
         width // 8
         ),
        generator = generator,
        device=device
    )
    latents = latents * pipeline.scheduler.init_noise_sigma

    pipeline.scheduler.set_timesteps(num_inference_steps)
    timesteps = pipeline.scheduler.timesteps

    # for p in prompt:
    #     os.makedirs(f"{outfolder}/{p}/{seed}", exist_ok=True)

    # os.makedirs(f"{outfolder}/{prompt[0]}/{seed}", exist_ok=True)
    os.makedirs(f"{outfolder}", exist_ok=True)
    # print(f"Saving batch of {len(prompt)} prompts to {outfolder}/*/{seed}/")
    torch.cuda.empty_cache()
    with torch.no_grad():
        for i,t in enumerate(tqdm(timesteps)):
            latent_model_input = torch.cat([latents] * 2)
            # print(latent_model_input.shape)
            # exit(0)
            if unet:
                noise_pred_full = unet(latent_model_input, 
                                                t, 
                                                encoder_hidden_states=text_embeddings).sample
            else:
                noise_pred_full = pipeline.unet(latent_model_input, 
                                                t, 
                                                encoder_hidden_states=text_embeddings).sample

            guided_noise = apply_cfg(noise_pred_full, guidance_scale)

            step_output = pipeline.scheduler.step(guided_noise, t, latents)
            latents = step_output.prev_sample
            # pred_x0 = step_output.pred_original_sample

            torch.cuda.empty_cache()

            # Decode image at current step
            # img_pil = get_images(pipeline=pipeline, latents=latents)
            # if i == num_inference_steps - 1:
            # img_pred = get_images(pipeline=pipeline, latents=pred_x0)

            # # Save image
            # img_pil[0].save(f"{outfolder}/{prompt[0]}/{seed}/{i:03}.png")
            # for idx, img in enumerate(img_pred):
            #     img.save(f"{outfolder}/{prompt[idx]}/{seed}/{i:03}.png")
    
        final_images = get_images(pipeline=pipeline, latents=latents)
        for idx, img in enumerate(final_images):
            # p = idx  # index in batch
            clean_prompt = re.sub(r'[\/:*?"<>|]', '-', prompt[0][:50])
            name = f"{index}_{clean_prompt}_{seed}.png"
            img.save(os.path.join(outfolder, name))
    # exit(0)

def run_forget_batch(csv_path, 
                     output_root, 
                     pipeline, 
                     unet=None, 
                     device="cuda:0", 
                     num_samples=1, 
                     label="selam_step"):

    prompts_df = pd.read_csv(csv_path)
    output_folder = os.path.join(output_root, label)
    os.makedirs(output_folder, exist_ok=True)

    for i in range(len(prompts_df)):
        prompt = [prompts_df.loc[i, "prompt"]] * num_samples
        seed = int(prompts_df.loc[i, "evaluation_seed"])
        run_ddim_pipeline(
            pipeline=pipeline,
            prompt=prompt,
            seed=seed,
            outfolder=output_folder,
            device=device,
            unet=unet
        )

if __name__ == "__main__":
    accelerator = Accelerator()

    arser = argparse.ArgumentParser()
    arser.add_argument("--alpha", type=float, required=True, help="lambda value")

    arser.add_argument("--quint", type=float, required=True, help="quintile selection of layers")

    arser.add_argument("--dorathresh1", type=float, default=0.000, required=False, help="Threshold for dora column selection")

    arser.add_argument("--rank", type=str, default="15-best", required=False, help="Rank of matrix")

    arser.add_argument("--num_samples", type=int, default=1, required=False, help="Number of Images per prompt")

    args = arser.parse_args()
    argalpha = args.alpha

    quint = args.quint

    argdorat1 = args.dorathresh1

    argrank = args.rank
    rank = argrank

    num_samples = args.num_samples
    scale = 1
    q = quint/100

    # print(f"q = {quant}")
    alpha = -1 * argalpha

    epoch = 100
    dorat = argdorat1

    # Load config from YAML
    with open('config_inference.yaml', 'r') as f:
        config = yaml.safe_load(f)

    num_images_per_prompt = config['num_images_per_prompt']
    # percent = variable/100
    top_k = 2
    bot_k = 1
    module = "BestTrXAttn"

    print(f"Hyperparams--> alpha:{alpha}, q: {q}, scale: {scale}, rank: {rank}")
    # MODEL PATHS
    print("Loading model")

    model_path = config['model_paths'][0].format(rank=rank)
    state_dict = load_file(model_path)

    model_path = config['model_paths'][1].format(rank=rank)
    state_dict2 = load_file(model_path)
    tau = 2

    # SELECTING PIPELINES
    model_id = config['model_id']
    # model_version = "CompVis/stable-diffusion-v1-4"
    # model_id = "stabilityai/stable-diffusion-2-1"
    # model_id = "stabilityai/stable-diffusion-xl-base-1.0"
    pipeline = StableDiffusionPipeline.from_pretrained(model_id,
                                                       torch_dtype=torch.float16,
                                                       variant="fp16",
                                                       safety_checker=None)

    ### CS PIPELINE LOADING #######
    model_id = config['model_id']
    # model_id = "stabilityai/stable-diffusion-2-1"
    pipeline = StableDiffusionPipeline.from_pretrained(model_id,
                                                       torch_dtype=torch.float32,
                                                       safety_checker=None)
    ################################

    ##DPM scheduler##
    # pipeline.scheduler = DPMSolverMultistepScheduler.from_config(pipeline.scheduler.config)
    pipeline.scheduler = EulerDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler")
    # ###DDIM scheduler##
    # pipeline.scheduler = DDIMScheduler.from_config(pipeline.scheduler.config,
    #                                                set_alpha_to_one=True,
    #                                                steps_offset=0)

    print("***Task Vector***")
    pipeline = merge_models(pipeline, state_dict, state_dict2, dorat, q, alpha, scale)
    device = accelerator.device
    pipeline = accelerator.prepare(pipeline)
    pipeline = pipeline.to("cuda:1")
    #################################

    ## CSV PATHS ##
    # ../cache/loratv/I2P_prompts_4703.csv
    # art_forget.csv
    # art_unseen_new.csv
    # art_lpips_prompts.csv
    # /data/Aakash/baselines_for_eval/anchor_sets/csv_files/snoopy_stress_test.csv
    # /data/Aakash/baselines_for_eval/anchor_sets/csv_files/snoopy_stress_test.csv
    # /data/Aakash/loratv/celeb_all_small.csv
    # /data/Aakash/loratv/celeb_unseen.csv
    # art_small.csv
    # celeb_unseen.csv
    # brad_froget.csv

    forget = pd.read_csv(config['csv_path'])
    k = 0

    output_folder = config['output_folder_name']
    sd_step = "stable diffusion forget"
    latent_step = f"{rank}/cs_unseen_{alpha}_{q}"

    # outfolder_sd = f"{output_folder}/{sd_step}"

    outfolder_latent = f"{output_folder}/{latent_step}"

    os.makedirs(f"{outfolder_latent}", exist_ok=True)
    # os.makedirs(f"{outfolder_sd}", exist_ok=True)
    for i in range(len(forget)):
        # for seed in seeds:
        prompt = "" if pd.isna(forget.loc[i, "prompt"]) else str(forget.loc[i, "prompt"])
        # prompt = str(forget.loc[i, "prompt"])
        rs = int(forget.loc[i, "evaluation_seed"])
        index = i

        prompt = [prompt] * num_samples
        print(prompt)
        with torch.no_grad():
            clean_prompt = re.sub(r'[\/:*?"<>|]', '', prompt[0])[:50]
            name = f"{index}_{clean_prompt}_{rs}.png"
            if os.path.exists(os.path.join(outfolder_latent, name)):
                continue
            final_images = pipeline(prompt=prompt,
                            height=config['image_size']['height'],
                            width=config['image_size']['width'],
                            num_inference_steps=config['num_inference_steps'],
                            num_images_per_prompt = num_images_per_prompt,
                            guidance_scale=config['guidance_scale'],
                            generator=torch.Generator().manual_seed(rs)).images

        for idx, img in enumerate(final_images):
            # p = idx  # index in batch
            clean_prompt = re.sub(r'[\/:*?"<>|]', '', prompt[0])[:50]
            name = f"{index}_{clean_prompt}_{rs}.png"
            img.save(os.path.join(outfolder_latent, name))
