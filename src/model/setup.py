import os

import torch
from diffusers import StableDiffusion3Pipeline
from peft import LoraConfig, get_peft_model
from src.config import Config


def load_model_and_tokenizer(use_gradient_checkpointing=True):
    """加载SD3.5模型并配置LoRA"""
    config = Config()

    # 设置镜像源（如使用hf-mirror.com）
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    try:
        # 加载基础模型
        pipe = StableDiffusion3Pipeline.from_pretrained(
            config.MODEL_NAME,
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
            cache_dir=config.CACHE_DIR
        )

        # 移动到GPU
        pipe = pipe.to("cuda")

        # 启用梯度检查点（节省显存）
        if use_gradient_checkpointing:
            pipe.transformer.enable_gradient_checkpointing()
            print("已启用梯度检查点以节省显存")

        # 冻结基础模型参数
        for param in pipe.transformer.parameters():
            param.requires_grad = False
        for param in pipe.text_encoder.parameters():
            param.requires_grad = False
        for param in pipe.vae.parameters():
            param.requires_grad = False

        # 配置LoRA
        lora_config = LoraConfig(
            r=config.LORA_R,
            lora_alpha=config.LORA_ALPHA,
            target_modules=[
                # Transformer注意力层
                "q_proj", "k_proj", "v_proj", "o_proj",
                # 前馈网络层
                "gate_proj", "up_proj", "down_proj"
            ],
            lora_dropout=config.LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM"
        )

        # 仅对Transformer应用LoRA
        model = get_peft_model(pipe.transformer, lora_config)
        model.print_trainable_parameters()

        return pipe, model, pipe.tokenizer

    except Exception as e:
        print(f"模型加载错误: {str(e)}")
        raise
