# Anima 条件训练（Conditioning Training）指南

> 如果你的训练目的不在意图片的细节一致性，使用 [ControlNet-LLLite](https://github.com/kohya-ss/sd-scripts/blob/feat-anima-lllite/docs/anima_train_control_net_lllite.md) 可能更合适。

本教程将介绍如何准备数据集并配置参数，以开启 Anima 模型的条件训练功能。

## 1. 训练集准备

条件训练需要两类图片：
*   **目标图片 (Target)**：你希望模型最终生成的理想结果。
*   **参考图片 (Reference/Conditioning)**：你希望模型作为输入条件参考的图片。

### 准备要求
1.  **对齐性**：参考图片与目标图片的**宽高必须一致**，且**文件名必须完全相同**。
2.  **存放规则**：将它们分别放在不同的目录下。标签文件（`.txt`）应与**目标图片**放在一起。

### 目录结构示例
```text
dataset_root/
├── ref/                 # 存放参考图片
│   ├── imageA.jpg
│   └── imageB.jpg
└── target/              # 存放目标图片与标签
    ├── imageA.jpg
    ├── imageA.txt
    ├── imageB.jpg
    └── imageB.txt
```

---

## 2. 数据集配置 (dataset_config.toml)

在数据集配置文件中，通过 `conditioning_data_dir` 指定参考图路径。

```toml
[general]
resolution = 768    # 建议使用 768 分辨率，除非差异极其细微
caption_extension = '.txt'
enable_bucket = true
bucket_reso_steps = 64

[[datasets]]
num_repeats = 2

[[datasets.subsets]]
image_dir = '/xx/target'              # 目标图片目录
conditioning_data_dir = '/xx/ref'     # 参考图片（条件数据）目录
```

---

## 3. 脚本下载与安装

克隆本仓库并按照常规步骤安装环境：
```bash
git clone https://github.com/Mirumo0u0/sd-scripts.git
```
*(详细安装步骤请参考主 README)*

---

## 4. 训练参数配置

### 开启功能
只需添加一个额外参数即可启用条件训练：
*   **命令行方式**：添加 `--conditioning`
*   **TOML 配置**：添加 `conditioning = true`

### 完整配置示例 (config.toml)
```toml
# 模型与路径配置
pretrained_model_name_or_path = "Anima/split_files/diffusion_models/anima-preview3-base.safetensors"
qwen3 = "Anima/split_files/text_encoders/qwen_3_06b_base.safetensors"
vae = "Anima/split_files/vae/qwen_image_vae.safetensors"
dataset_config = "/xx/dataset_config.toml"
logging_dir = "/xx/logs"
output_dir = "/xx/output"
output_name = "lora_name"

# 条件训练开关 (核心参数)
conditioning = true

# 训练核心参数
network_module = "networks.lora_anima"
network_train_unet_only = true
network_dim = 32
network_alpha = 32
learning_rate = 5e-5
lr_scheduler = "constant"
optimizer_type = "AdamW8bit"
mixed_precision = "bf16"    # 根据 GPU 选择 bf16 或 fp16
train_batch_size = 3
max_train_epochs = 10
epoch = 1

# 训练优化与效率
xformers = true
gradient_checkpointing = true
gradient_accumulation_steps = 1
no_half_vae = true
vae_chunk_size = 64
vae_disable_cache = true

# 缓存设置
cache_latents = true
cache_latents_to_disk = true
cache_text_encoder_outputs = true
cache_text_encoder_outputs_to_disk = true

# Dropout 设置
module_dropout = 0
network_dropout = 0
rank_dropout = 0

# 保存与采样设置
save_model_as = "safetensors"
save_precision = "bf16"
save_every_n_steps = 500
save_state = true
sample_every_n_steps = 500
sample_prompts = "/xx/prompt.txt"
sample_sampler = "k_euler_a"
```

---

## 5. 预览生成参数 (Sample Prompt)

若想在训练过程中预览条件生成效果，可以在 `sample_prompts` 文件中使用 `--cn` 参数指定参考图路径。

### Prompt 示例
```text
这里编写正面提示词 --n 负面提示词 --w 600 --h 800 --l 4 --s 12 --cn /xx/ref.jpg
```
> [!IMPORTANT]
> **注意**：`--cn` 后的图片路径**不能**使用双引号包裹。

### 验证启用
成功启用后，控制台会在生成预览图时显示：
`INFO - loading controlnet image: /xx/xx.jpg`

---

## 6. 启动训练

使用 `accelerate` 启动训练脚本：
```bash
accelerate launch --num_cpu_threads_per_process 1 anima_train_network.py --config_file /xx/config.toml
```
