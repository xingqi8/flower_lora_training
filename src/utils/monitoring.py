import os
import torch
import matplotlib.pyplot as plt
from torchvision.utils import make_grid
from torch.utils.tensorboard import SummaryWriter
from src.config import Config

config = Config()
writer = SummaryWriter(config.LOG_DIR)


def log_metrics(epoch, train_loss, val_loss, learning_rate):
    """记录训练指标到TensorBoard"""
    writer.add_scalar("Loss/Train", train_loss, epoch)
    writer.add_scalar("Loss/Validation", val_loss, epoch)
    writer.add_scalar("Learning Rate", learning_rate, epoch)

    # 每5个epoch打印一次指标
    if epoch % 5 == 0:
        print(f"\nEpoch {epoch + 1} 指标:")
        print(f"训练损失: {train_loss:.6f}")
        print(f"验证损失: {val_loss:.6f}")
        print(f"学习率: {learning_rate:.8f}")

    # 绘制并保存损失曲线
    if epoch % 3 == 0:
        plt.figure(figsize=(10, 5))
        plt.plot(writer.get_scalar_values("Loss/Train"), label="训练损失")
        plt.plot(writer.get_scalar_values("Loss/Validation"), label="验证损失")
        plt.xlabel("Epoch")
        plt.ylabel("损失值")
        plt.title(f"训练与验证损失曲线 (Epoch {epoch + 1})")
        plt.legend()
        plt.savefig(os.path.join(config.OUTPUT_DIR, "loss_curve.png"))
        plt.close()


def generate_samples(pipe, model, tokenizer, epoch):
    """生成样本图片用于监控训练效果"""
    try:
        # 临时替换模型
        original_transformer = pipe.transformer
        pipe.transformer = model

        # 生成样本
        images = []
        for prompt in config.SAMPLE_PROMPTS:
            with torch.no_grad():
                image = pipe(
                    prompt,
                    num_inference_steps=30,
                    guidance_scale=7.0,
                    height=config.IMAGE_SIZE,
                    width=config.IMAGE_SIZE,
                    output_type="pt"
                ).images[0]
            images.append(image)

        # 保存网格图片
        grid = make_grid(images, nrow=2, normalize=True)
        plt.figure(figsize=(12, 8))
        plt.imshow(grid.permute(1, 2, 0).cpu().numpy())
        plt.axis("off")
        plt.savefig(os.path.join(config.OUTPUT_DIR, "training_samples", f"epoch_{epoch + 1}.png"))
        plt.close()

        # 记录到TensorBoard
        writer.add_image("训练样本", grid, epoch)
        print(f"已保存第 {epoch + 1} 轮训练样本")

    except Exception as e:
        print(f"样本生成错误: {str(e)}")
    finally:
        # 恢复原始模型
        pipe.transformer = original_transformer


def close_writer():
    """关闭TensorBoard写入器"""
    writer.close()
