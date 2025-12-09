import math
import os
import random
import shutil
from pathlib import Path

import datasets
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from datasets import load_dataset
from huggingface_hub import create_repo, upload_folder
from packaging import version
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer
from torch.func import jvp
import copy
# #Imports for linearisation
# from functorch import jvp, make_functional_with_buffers

import diffusers
from diffusers.loaders import UNet2DConditionLoadersMixin, PeftAdapterMixin
from diffusers import AutoencoderKL, DDPMScheduler, DiffusionPipeline, StableDiffusionPipeline, UNet2DConditionModel, ModelMixin, ConfigMixin
from diffusers.models.unets.unet_2d_condition import UNet2DConditionOutput
from diffusers.optimization import get_scheduler
from diffusers.training_utils import compute_snr , cast_training_params
from diffusers.utils import check_min_version, convert_state_dict_to_diffusers, is_wandb_available
from diffusers.utils.hub_utils import load_or_create_model_card, populate_model_card
from diffusers.utils.import_utils import is_xformers_available
from diffusers.utils.torch_utils import is_compiled_module

import inspect
from functorch import jvp, make_functional_with_buffers

def copy_signature(base):
    def decorator(func):
        func.__signature__ = inspect.signature(base)
        return func
    return decorator

# unet = UNet2DConditionModel.from_pretrained(
#         "CompVis/stable-diffusion-v1-4", subfolder="unet"
#     )
# file = open("new_file.txt", "w")
UNet2DConditionModel.from_pretrained("CompVis/stable-diffusion-v1-4", subfolder="unet")
# Trying here
class LinUnet(torch.nn.Module):#, ModelMixin, ConfigMixin, UNet2DConditionLoadersMixin, PeftAdapterMixin):
    # @copy_signature(UNet2DConditionModel.__init__)
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.init_model = None
        self.param = None
        self.param0 = None
        self.func = None

    
    # @copy_signature(UNet2DConditionModel.__call__)
    def __call__(self, *args, **kwargs):
        dparams = [p - p0 for p, p0 in zip(self.params, self.params0)]
        out, dp = jvp(
            lambda param: self.func(param, *args, **kwargs),
            (tuple(self.params0),),
            (tuple(dparams),),
            strict=True
        )
        # print(torch.norm(dp[0]))
        return UNet2DConditionOutput(out[0] + dp[0])
    
    def setInitModel(self):
        self.init_model = self.model
        param_grad = [ param.requires_grad for param in self.init_model.parameters() ]

        self.init_model = self.init_model.eval()

        func0, params0, buffers0 = make_functional_with_buffers(
            self.init_model, disable_autograd_tracking=True
        )
        self.buffers0 = buffers0
        self.func = lambda params, *args, **kwargs: func0(params, self.buffers0, *args, **kwargs)

        # for name, param in zip(func0.param_names, params0):
        #     print(name, param.shape, param.dtype)

        # params = [ p.clone() for p in params0 ]

        _, params, _ = make_functional_with_buffers(
            self.model, disable_autograd_tracking=True
        )

        self.params = nn.ParameterList(params)
        self.params0 = nn.ParameterList(params0)

        for old_p, new_p, p_grad in zip(self.params0.parameters(), self.params.parameters(), param_grad):
            new_p.requires_grad = p_grad
            old_p.requires_grad = False

        # print("Hi!", self.params.__len__(), self.params0.__len__() )
        # for p, p0 in zip(self.params, self.params0):
        #     if p.shape != p0.shape:
        #         print(p.shape, p0.shape)

    def _save_to_state_dict(self, *args, **kwargs):
        params = [nn.Parameter(p) for p in self.params]
        for i, k in enumerate(list(self.model.state_dict().keys())):
            if torch.norm(params[i] - self.model.state_dict()[k]) > 0:
                # if "lora_singulars" in k:
                #     print(params[i].data)
                self.model.state_dict()[k].data.copy_(params[i].data)

if __name__ == "__main__":

    with torch.backends.cuda.sdp_kernel(enable_math=True, enable_flash=False, enable_mem_efficient=False):

        unet2 = LinUnet.from_pretrained("CompVis/stable-diffusion-v1-4", subfolder="unet")
        unet = UNet2DConditionModel.from_pretrained("CompVis/stable-diffusion-v1-4", subfolder="unet")



        unet2.setInitModel(unet)

        # print(unet.config)

        # print(LinUnet.from_pretrained("CompVis/stable-diffusion-v1-4", subfolder="unet"))

        # for key in unet.state_dict():
        #     if unet2.state_dict()[key].shape != unet.state_dict()[key].shape:
        #         print(unet2.state_dict()[key].shape, unet.state_dict()[key].shape)
        # #, low_cpu_mem_usage=False, ignore_mismatched_sizes=True)
        # unet2.setInitModel(unet.state_dict())
        x = torch.randn((1, 4, 64, 64))
        enc_hs = torch.randn((1, 77, 768))
        tstp = torch.tensor([576])
        print(x)
        print(unet2(x, tstp, encoder_hidden_states=enc_hs))
            