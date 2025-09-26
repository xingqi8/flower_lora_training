from datasets import load_dataset
import torch
from torchvision import transforms
from src.config import Config

# 初始化配置
config = Config()

# 数据增强与预处理管道
preprocess_transform = transforms.Compose([
    transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE), antialias=True),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])


def load_and_preprocess_data():
    """加载并预处理训练和验证数据集"""
    try:
        # 加载图像文件夹数据集
        dataset = load_dataset(
            "imagefolder",
            data_dir=config.DATA_DIR,
            cache_dir=config.CACHE_DIR
        )

        # 检查数据集分割是否存在
        if "train" not in dataset:
            raise ValueError("数据集中未找到train文件夹，请检查数据目录结构")
        if "validation" not in dataset:
            print("警告：未找到validation文件夹，将使用部分训练集作为验证集")
            dataset = dataset["train"].train_test_split(test_size=0.1)

        # 定义预处理函数
        def process(examples):
            examples["pixel_values"] = [
                preprocess_transform(img.convert("RGB")) for img in examples["image"]
            ]
            examples["prompt"] = ["hand-arranged flower bouquet, high quality photography"] * len(examples["image"])
            return examples

        # 应用预处理并缓存
        processed_train = dataset["train"].map(
            process,
            batched=True,
            remove_columns=["image"],
            cache_file_name=f"{config.CACHE_DIR}/train_cache.arrow",
            desc="预处理训练集"
        )

        processed_val = dataset["validation"].map(
            process,
            batched=True,
            remove_columns=["image"],
            cache_file_name=f"{config.CACHE_DIR}/val_cache.arrow",
            desc="预处理验证集"
        )

        # 创建数据加载器
        train_loader = torch.utils.data.DataLoader(
            processed_train,
            batch_size=config.BATCH_SIZE,
            shuffle=True,
            pin_memory=True
        )

        val_loader = torch.utils.data.DataLoader(
            processed_val,
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            pin_memory=True
        )

        print(f"数据加载完成 - 训练集: {len(processed_train)} 样本, 验证集: {len(processed_val)} 样本")
        return train_loader, val_loader

    except Exception as e:
        print(f"数据加载错误: {str(e)}")
        raise
