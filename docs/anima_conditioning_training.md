# Anima Conditioning Training Guide

> If your training goal does not require strict consistency in image details, using [ControlNet-LLLite](https://github.com/kohya-ss/sd-scripts/blob/feat-anima-lllite/docs/anima_train_control_net_lllite.md) might be more appropriate.

This guide explains how to prepare your dataset and configure parameters to enable the conditioning training feature in Anima models.

## 1. Dataset Preparation

Conditioning training requires two types of images:
*   **Target Images**: The final generation results you want the model to achieve.
*   **Reference/Conditioning Images**: The images you want the model to see as input conditions.

### Requirements
1.  **Alignment**: Reference images and target images **must have the same dimensions** and **identical filenames**.
2.  **Storage**: Place them in separate directories. Caption files (`.txt`) should be placed in the same directory as the **Target Images**.

### Directory Structure Example
```text
dataset_root/
├── ref/                 # Reference images
│   ├── imageA.jpg
│   └── imageB.jpg
└── target/              # Target images and captions
    ├── imageA.jpg
    ├── imageA.txt
    ├── imageB.jpg
    └── imageB.txt
```

---

## 2. Dataset Configuration (dataset_config.toml)

In your dataset configuration file, specify the reference image path using `conditioning_data_dir`.

```toml
[general]
resolution = 768    # 768 resolution is usually sufficient unless details are extremely subtle
caption_extension = '.txt'
enable_bucket = true
bucket_reso_steps = 64

[[datasets]]
num_repeats = 2

[[datasets.subsets]]
image_dir = '/xx/target'              # Directory containing target images
conditioning_data_dir = '/xx/ref'     # Directory containing reference (conditioning) images
```

---

## 3. Download and Installation

Clone the repository and follow the standard installation steps:
```bash
git clone https://github.com/Mirumo0u0/sd-scripts.git
```
*(Refer to the main README for detailed installation instructions)*

---

## 4. Training Parameter Configuration

### Enabling the Feature
You only need to add one extra parameter to enable conditioning training:
*   **CLI**: Add `--conditioning`
*   **TOML**: Add `conditioning = true`

### Full Configuration Example (config.toml)
```toml
# Model and Path Configuration
pretrained_model_name_or_path = "Anima/split_files/diffusion_models/anima-preview3-base.safetensors"
qwen3 = "Anima/split_files/text_encoders/qwen_3_06b_base.safetensors"
vae = "Anima/split_files/vae/qwen_image_vae.safetensors"
dataset_config = "/xx/dataset_config.toml"
logging_dir = "/xx/logs"
output_dir = "/xx/output"
output_name = "lora_name"

# Conditioning Toggle (Core Parameter)
conditioning = true

# Training Core Parameters
network_module = "networks.lora_anima"
network_train_unet_only = true
network_dim = 32
network_alpha = 32
learning_rate = 5e-5
lr_scheduler = "constant"
optimizer_type = "AdamW8bit"
mixed_precision = "bf16"    # Use bf16 or fp16 depending on your GPU
train_batch_size = 3
max_train_epochs = 10
epoch = 1

# Training Optimization & Efficiency
xformers = true
gradient_checkpointing = true
gradient_accumulation_steps = 1
no_half_vae = true
vae_chunk_size = 64
vae_disable_cache = true

# Cache Settings
cache_latents = true
cache_latents_to_disk = true
cache_text_encoder_outputs = true
cache_text_encoder_outputs_to_disk = true

# Dropout Settings
module_dropout = 0
network_dropout = 0
rank_dropout = 0

# Save & Sample Settings
save_model_as = "safetensors"
save_precision = "bf16"
save_every_n_steps = 500
save_state = true
sample_every_n_steps = 500
sample_prompts = "/xx/prompt.txt"
sample_sampler = "k_euler_a"
```

---

## 5. Sample Generation Parameters (Sample Prompt)

If you want to preview the conditioning results during training, you can specify a reference image in your `sample_prompts` file using the `--cn` parameter.

### Prompt Example
```text
(positive prompts here) --n (negative prompts here) --w 600 --h 800 --l 4 --s 12 --cn /xx/ref.jpg
```
> [!IMPORTANT]
> **Note**: The image path after `--cn` **must not** be enclosed in double quotes.

### Verifying Activation
When successfully enabled, you will see the following in the console during sample generation:
`INFO - loading controlnet image: /xx/xx.jpg`

---

## 6. Running the Training

Launch the training script using `accelerate`:
```bash
accelerate launch --num_cpu_threads_per_process 1 anima_train_network.py --config_file /xx/config.toml
```
