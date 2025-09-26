import os


class Config:
    # 模型基础配置
    MODEL_NAME = "stabilityai/stable-diffusion-3.5-medium"
    IMAGE_SIZE = 1024  # SD3.5推荐分辨率
    TEXT_MAX_LENGTH = 256  # 文本最大长度

    # 训练参数
    BATCH_SIZE = 1  # 16GB GPU建议1，24GB可设为2
    NUM_EPOCHS = 20
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 0.01
    WARMUP_RATIO = 0.15  # 预热步数比例

    # LoRA配置
    LORA_R = 32
    LORA_ALPHA = 64
    LORA_DROPOUT = 0.05

    # 路径配置
    DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
    OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
    MODEL_SAVE_PATH = os.path.join(OUTPUT_DIR, "..", "flower_lora_sd35")
    LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "logs")
    CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "cache")

    # 监控配置
    SAMPLE_PROMPTS = [
        "a beautiful hand-arranged flower bouquet, realistic details, 8k photo",
        "colorful floral arrangement in a ceramic vase, natural light, high quality"
    ]
    SAMPLE_INTERVAL = 3  # 每3个epoch生成样本

    # 自动创建目录
    def __init__(self):
        for dir_path in [self.DATA_DIR, self.OUTPUT_DIR, self.LOG_DIR, self.CACHE_DIR,
                         os.path.join(self.OUTPUT_DIR, "training_samples"),
                         os.path.join(self.OUTPUT_DIR, "generated")]:
            os.makedirs(dir_path, exist_ok=True)
