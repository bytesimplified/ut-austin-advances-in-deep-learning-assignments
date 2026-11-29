"""Small, independently testable training contracts."""
import torch
import torch.nn.functional as F


def answer_labels(ids, attention_mask, prefix, tokenizer, answer):
    """Mask the chat prompt and reject mismatched answer-token supervision."""
    common = 0
    for a, b in zip(prefix.tolist(), ids.tolist()):
        if a != b:
            break
        common += 1
    if common < len(prefix) - 2 or common == len(ids):
        raise ValueError("Training and generation prompt tokenization disagree")
    labels = ids.clone()
    labels[:common] = -100
    labels[attention_mask == 0] = -100
    supervised = labels[labels != -100]
    decoded = tokenizer.decode(supervised, skip_special_tokens=True).strip()
    if not supervised.numel() or decoded != str(answer).strip():
        raise ValueError(f"Answer supervision mismatch: {decoded!r} versus {answer!r}")
    return labels


def pad_images(features):
    """Pad image tensors [N,C,H,W] and preserve valid pixel masks."""
    images = [f["pixel_values"] for f in features]
    if not images or any(x.ndim != 4 for x in images):
        raise ValueError("Expected nonempty batch of [N,C,H,W] image tensors")
    n, h, w = (max(x.shape[i] for x in images) for i in (0, 2, 3))
    channels = images[0].shape[1]
    pixels = images[0].new_zeros((len(images), n, channels, h, w))
    masks = torch.zeros((len(images), n, h, w), dtype=torch.bool, device=pixels.device)
    for i, (f, x) in enumerate(zip(features, images)):
        ni, ci, hi, wi = x.shape
        if ci != channels:
            raise ValueError("Inconsistent image channels")
        pixels[i, :ni, :, :hi, :wi] = x
        mask = f.get("pixel_attention_mask")
        if mask is not None and mask.shape != (ni, hi, wi):
            raise ValueError("Inconsistent pixel mask shape")
        masks[i, :ni, :hi, :wi] = True if mask is None else mask.bool()
    return pixels, masks


def multi_positive_loss(outputs, labels, num_items_in_batch=None):
    """Symmetric image/text cross entropy in FP32, with multiple valid matches."""
    image, text, scale = outputs
    # Disable autocast around the similarity matrix as well as the loss.
    with torch.autocast(device_type=image.device.type, enabled=False):
        logits = scale.float() * (image.float() @ text.float().T)
        positives = labels.to(device=logits.device, dtype=torch.float32)
        if positives.shape != logits.shape:
            raise ValueError("Contrastive positive matrix does not match logits")
        if (positives.sum(1) <= 0).any() or (positives.sum(0) <= 0).any():
            raise ValueError("Every image and caption needs a positive match")
        def direction(scores, mask):
            targets = mask / mask.sum(dim=1, keepdim=True)
            return -(targets * F.log_softmax(scores, dim=1)).sum(dim=1).mean()
        return (direction(logits, positives) + direction(logits.T, positives.T)) / 2
