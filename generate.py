import torch
import argparse
from diffusers import StableDiffusion3Pipeline
from peft import PeftModel
from src.config import Config


def generate_images(prompts, num_images=1, num_inference_steps=30, guidance_scale=7.0):
    """使用训练好的LoRA模型生成图片"""
    config = Config()

    try:
        # 加载基础模型
        pipe = StableDiffusion3Pipeline.from_pretrained(
            config.MODEL_NAME,
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
            cache_dir=config.CACHE_DIR
        ).to("cuda")

        # 加载LoRA权重
        pipe.transformer = PeftModel.from_pretrained(
            pipe.transformer,
            config.MODEL_SAVE_PATH
        )

        # 启用TensorRT加速（如果可用）
        try:
            pipe = pipe.to("tensorrt", use_cuda_graph=True)
            print("已启用TensorRT加速推理")
        except Exception as e:
            print(f"TensorRT加速启用失败，使用常规推理: {str(e)}")


        # 生成图片
        for i, prompt in enumerate(prompts):
            print(f"生成图片: {prompt}")
            for j in range(num_images):
                image = pipe(
                    prompt,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    height=config.IMAGE_SIZE,
                    width=config.IMAGE_SIZE
                ).images[0]

                # 保存图片
                save_path = f"{config.OUTPUT_DIR}/generated/flower_{i}_{j}.png"
                image.save(save_path)
                print(f"图片已保存至: {save_path}")

    except Exception as e:
        print(f"生成图片错误: {str(e)}")
        raise


if __name__ == "__main__":
    # 命令行参数
    parser = argparse.ArgumentParser(description="生成鲜花图片")
    parser.add_argument("--num_images", type=int, default=2, help="每张提示词生成的图片数量")
    args = parser.parse_args()

    # 生成提示词
    prompts = [
        "hand-arranged wedding bouquet with white roses and greenery, soft light",
        "rustic wildflower arrangement in a mason jar, outdoor garden setting",
        "colorful mixed flower bouquet, wrapped in brown paper, natural lighting",
        "elegant floral arrangement with lilies and orchids, luxury vase"
    ]

    # 生成图片
    generate_images(prompts, num_images=args.num_images)
