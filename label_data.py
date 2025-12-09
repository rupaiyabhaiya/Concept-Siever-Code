from datasets import load_dataset
from PIL import Image
import os
from torchvision import transforms
import numpy as np
import json
import argparse
import yaml

class Dataset():
    def __init__(self, image_dir, prompt_dir):
        print("init")
        if "json" in prompt_dir:
            with open(prompt_dir) as f:
                d = json.load(f)
            prompts = d["prompts"]
        else :
            with open(prompt_dir, "r") as file:
                prompts = file.read()
            prompts = prompts.split("\n")
        self.prompts = prompts
        self.images_paths = []
        for file in os.listdir(image_dir):
            if file == "metadata.csv":
                continue
            prompt = prompts[int(file.split("_")[0])]
            prompt = prompt.replace(",", "")
            path = f"{image_dir}/{file}"
            pair = (path, prompt)
            self.images_paths.append(pair)
        with open(f"{image_dir}/metadata.csv", "w") as f:
            print("file_name,text", file=f)
            for path, prompt in self.images_paths:
                filename = path.split("/")[-1]
                print(f"{filename}, {prompt}", file=f)
    
    def loader(self, batch_size=1):
        i = 0
        for i in range(len(self.images_paths)):
            yield [(Image.open(self.images_paths[i][0]), self.images_paths[i][1]) for k in range(i,min(len(self.images_paths), i+batch_size))]
            i+=batch_size

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=str, required=True)
    args = parser.parse_args()
    version = args.version

    with open("config_data_curation.yaml", "r") as f:
        config = yaml.safe_load(f)

    version_config = config['versions'][version]

    if version == "nsfw":
        save_dir = "NSFW"
    elif version == "celeb":
        save_dir = "CELEB"
    elif version == "art":
        save_dir = "ART"
    elif version == "object":
        save_dir = "OBJECT"
    else:
        raise ValueError(f"Unknown version: {version}")

    prompt_dir = version_config['file']

    image_dir_base = f"{save_dir}-BASE"
    image_dir_corr = f"{save_dir}-CORR"

    dataset_base = Dataset(image_dir=image_dir_base, prompt_dir=prompt_dir)
    dataset_corr = Dataset(image_dir=image_dir_corr, prompt_dir=prompt_dir)
