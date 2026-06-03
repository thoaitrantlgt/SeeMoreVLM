import torch
from tqdm.auto import tqdm


def compute_vlm_loss(logits, input_ids, labels, loss_fn):
    visual_tokens = logits.size(1) - input_ids.size(1)
    if visual_tokens < 1:
        raise ValueError("VLM logits must include visual tokens before text tokens.")

    shifted_logits = logits[:, visual_tokens - 1:-1, :].contiguous()
    return loss_fn(shifted_logits.reshape(-1, shifted_logits.size(-1)), labels.reshape(-1))


def train_step(
    model,
    dataloader,
    loss_fn,
    optimizer,
    device,
    scaler=None,
    use_amp=False,
    gradient_clip_norm=None,
):
    model.train()
    train_loss = 0

    for images, input_ids, attention_mask, labels in dataloader:
        images = images.to(device)
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images, input_ids, attention_mask=attention_mask)
            loss = compute_vlm_loss(logits, input_ids, labels, loss_fn)

        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            if gradient_clip_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if gradient_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            optimizer.step()

        train_loss += loss.item()

    return train_loss / len(dataloader)


def eval_step(model, dataloader, loss_fn, device, use_amp=False):
    model.eval()
    eval_loss = 0

    with torch.inference_mode():
        for images, input_ids, attention_mask, labels in dataloader:
            images = images.to(device)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images, input_ids, attention_mask=attention_mask)
                loss = compute_vlm_loss(logits, input_ids, labels, loss_fn)

            eval_loss += loss.item()

    return eval_loss / len(dataloader)


def train(
    model,
    train_dataloader,
    val_dataloader,
    optimizer,
    loss_fn,
    epochs,
    device,
    scheduler=None,
    checkpoint_dir=None,
    best_name="seemore_vlm_best.pth",
    last_name="seemore_vlm_last.pth",
    use_amp=False,
    gradient_clip_norm=None,
):
    results = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and device.type == "cuda")

    for epoch in tqdm(range(epochs)):
        train_loss = train_step(
            model,
            train_dataloader,
            loss_fn,
            optimizer,
            device,
            scaler=scaler,
            use_amp=use_amp and device.type == "cuda",
            gradient_clip_norm=gradient_clip_norm,
        )

        val_loss = 0
        if val_dataloader is not None:
            val_loss = eval_step(model, val_dataloader, loss_fn, device, use_amp=use_amp and device.type == "cuda")

        if scheduler is not None:
            scheduler.step()

        print(f"Epoch: {epoch + 1} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        results["train_loss"].append(train_loss)
        results["val_loss"].append(val_loss)

        if checkpoint_dir is not None:
            last_path = checkpoint_dir / last_name
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                },
                last_path,
            )

            if val_dataloader is None or val_loss < best_val_loss:
                best_val_loss = val_loss
                best_path = checkpoint_dir / best_name
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                    },
                    best_path,
                )
                print(f"[INFO] Saved best checkpoint: {best_path}")

    return results
