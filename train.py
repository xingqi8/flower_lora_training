import argparse
import torch
from src.config import Config
from src.data.preprocess import load_and_preprocess_data
from src.model.setup import load_model_and_tokenizer
from src.trainer import train
from src.utils.monitoring import close_writer


def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="训练鲜花LoRA模型")
    parser.add_argument("--batch_size", type=int, help="覆盖批次大小")
    parser.add_argument("--epochs", type=int, help="覆盖训练轮次")
    parser.add_argument("--lr", type=float, help="覆盖学习率")
    args = parser.parse_args()

    # 初始化配置
    config = Config()

    # 覆盖配置（如果提供了命令行参数）
    if args.batch_size:
        config.BATCH_SIZE = args.batch_size
        print(f"已覆盖批次大小: {config.BATCH_SIZE}")
    if args.epochs:
        config.NUM_EPOCHS = args.epochs
        print(f"已覆盖训练轮次: {config.NUM_EPOCHS}")
    if args.lr:
        config.LEARNING_RATE = args.lr
        print(f"已覆盖学习率: {config.LEARNING_RATE}")

    # 检查GPU
    if not torch.cuda.is_available():
        raise RuntimeError("训练需要GPU支持，请确保CUDA可用")
    print(f"使用GPU: {torch.cuda.get_device_name(0)}")

    # 加载数据
    train_dataloader, val_dataloader = load_and_preprocess_data()

    # 加载模型
    pipe, model, tokenizer = load_model_and_tokenizer()

    # 开始训练1
    print(f"开始训练 - 轮次: {config.NUM_EPOCHS}, 批次大小: {config.BATCH_SIZE}")
    train(model, pipe, tokenizer, train_dataloader, val_dataloader)

    # 清理
    close_writer()
    print("训练完成!")


if __name__ == "__main__":
    main()
