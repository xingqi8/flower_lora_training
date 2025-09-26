import torch
from tqdm.auto import tqdm
from transformers import get_scheduler
from src.config import Config
from src.utils.monitoring import log_metrics, generate_samples


def train(model, pipe, tokenizer, train_dataloader, val_dataloader):
    """训练主函数"""
    config = Config()

    # 优化器配置
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )

    # 计算训练步数
    num_training_steps = config.NUM_EPOCHS * len(train_dataloader)
    num_warmup_steps = int(num_training_steps * config.WARMUP_RATIO)

    # 学习率调度器
    lr_scheduler = get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps
    )

    # 进度条
    progress_bar = tqdm(range(num_training_steps), desc="训练进度")

    # 开始训练
    for epoch in range(config.NUM_EPOCHS):
        model.train()
        train_loss = 0.0

        # 训练批次
        for batch in train_dataloader:
            # 准备输入
            pixel_values = batch["pixel_values"].to("cuda", dtype=torch.float16)
            prompts = batch["prompt"]

            # 文本编码
            inputs = tokenizer(
                prompts,
                padding="max_length",
                max_length=config.TEXT_MAX_LENGTH,
                truncation=True,
                return_tensors="pt"
            ).to("cuda")

            # 生成噪声和时间步
            noise = torch.randn_like(pixel_values)
            timesteps = torch.randint(
                0, pipe.scheduler.num_train_timesteps,
                (pixel_values.shape[0],),
                device="cuda"
            ).long()

            # 添加噪声
            noisy_images = pipe.scheduler.add_noise(pixel_values, noise, timesteps)

            # 模型预测
            model_output = model(
                noisy_images,
                timesteps,
                encoder_hidden_states=inputs.input_ids,
                return_dict=False
            )[0]

            # 计算损失
            loss = torch.nn.functional.mse_loss(model_output, noise)
            train_loss += loss.item()

            # 反向传播
            loss.backward()
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
            progress_bar.update(1)

        # 计算平均训练损失
        avg_train_loss = train_loss / len(train_dataloader)

        # 验证
        avg_val_loss = validate(model, pipe, tokenizer, val_dataloader)

        # 记录指标
        current_lr = optimizer.param_groups[0]["lr"]
        log_metrics(epoch, avg_train_loss, avg_val_loss, current_lr)

        # 生成样本
        if epoch % config.SAMPLE_INTERVAL == 0:
            generate_samples(pipe, model, tokenizer, epoch)

    # 保存最终模型
    model.save_pretrained(config.MODEL_SAVE_PATH)
    print(f"模型已保存至: {config.MODEL_SAVE_PATH}")

    return avg_train_loss, avg_val_loss


def validate(model, pipe, tokenizer, val_dataloader):
    """验证函数"""
    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for batch in val_dataloader:
            # 准备输入
            pixel_values = batch["pixel_values"].to("cuda", dtype=torch.float16)
            prompts = batch["prompt"]

            # 文本编码
            inputs = tokenizer(
                prompts,
                padding="max_length",
                max_length=config.TEXT_MAX_LENGTH,
                truncation=True,
                return_tensors="pt"
            ).to("cuda")

            # 生成噪声和时间步
            noise = torch.randn_like(pixel_values)
            timesteps = torch.randint(
                0, pipe.scheduler.num_train_timesteps,
                (pixel_values.shape[0],),
                device="cuda"
            ).long()

            # 添加噪声
            noisy_images = pipe.scheduler.add_noise(pixel_values, noise, timesteps)

            # 模型预测
            model_output = model(
                noisy_images,
                timesteps,
                encoder_hidden_states=inputs.input_ids,
                return_dict=False
            )[0]

            # 计算损失
            val_loss += torch.nn.functional.mse_loss(model_output, noise).item()

    return val_loss / len(val_dataloader)
