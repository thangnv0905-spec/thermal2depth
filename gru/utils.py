import os
import torch
import numpy as np
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')  # No GUI backend
import matplotlib.pyplot as plt

def evaluate_metrics(pred, gt, mask, eps=1e-6):
    import numpy as np
    gt = np.asarray(gt.detach().cpu()).squeeze()
    pred = np.asarray(pred.detach().cpu()).squeeze()
    mask = np.asarray(mask.detach().cpu()).astype(bool).squeeze()
    valid = mask & (gt > 0) & (pred > 0)
    if valid.sum() == 0:
        return {'abs_rel':0., 'rmse':0., 'mae':0., 'a1':0., 'a2':0., 'a3':0.}
    gt = gt[valid]; pred = pred[valid]
    thresh = np.maximum(gt / (pred + eps), pred / (gt + eps))
    a1 = float((thresh < 1.25).mean())
    a2 = float((thresh < 1.25**2).mean())
    a3 = float((thresh < 1.25**3).mean())
    abs_rel = float(np.mean(np.abs(gt - pred) / (gt + eps)))
    rmse = float(np.sqrt(np.mean((gt - pred) ** 2)))
    mae = float(np.mean(np.abs(gt - pred)))
    return {'abs_rel':abs_rel, 'rmse':rmse, 'mae':mae, 'a1':a1, 'a2':a2, 'a3':a3}

def save_model(model, path):
    torch.save(model.state_dict(), path)

def log_images_to_tensorboard(writer, thermal, gt, pred, epoch, tag="Sample"):
    def clamp_0_1(x):
        x = x.detach().cpu()
        return torch.clamp(x, 0, 1)

    def normalize(x):
        x = x.detach().cpu()
        x = (x - x.min()) / (x.max() - x.min() + 1e-8)
        if x.ndim == 2:           # (H, W)
            x = x.unsqueeze(0)    # → (1, H, W)
        elif x.ndim == 3 and x.shape[0] != 1:
            x = x[0:1]            # → (1, H, W)
        return x

    # Clamp thermal
    writer.add_image(f"{tag}/Thermal", clamp_0_1(thermal[0]), epoch)

    # Normalize GT and Predicted depths
    writer.add_image(f"{tag}/GT_Depth", normalize(gt[0]), epoch)
    writer.add_image(f"{tag}/Pred_Depth", normalize(pred[0]), epoch)

    # 📈 Combined Histogram (Predicted vs GT)
    pred_flat = pred.detach().cpu().view(-1).numpy()
    gt_flat = gt.detach().cpu().view(-1).numpy()

    fig, ax = plt.subplots(figsize=(10,16))
    ax.hist(gt_flat, bins=100, alpha=0.6, color='blue', label='GT Depth')
    ax.hist(pred_flat, bins=100, alpha=0.6, color='orange', label='Predicted Depth')
    ax.set_title('Depth Distribution: GT vs Predicted')
    ax.set_xlabel('Depth (m)')
    ax.set_ylabel('Frequency')
    ax.legend()

    writer.add_figure(f"{tag}/Depth_Histogram_Combined", fig, global_step=epoch)
    plt.close(fig)

# Masked L1 loss function
def masked_l1_loss(pred, target, mask):
    return F.l1_loss(pred * mask, target * mask, reduction='sum') / (mask.sum() + 1e-6)

# Evaluation metrics computation
def compute_metrics(preds, gts, masks):
    absrel_list, rmse_list, mae_list, a1_list, a2_list, a3_list = [], [], [], [], [], []

    for pred, gt, mask in zip(preds, gts, masks):
        pred = pred.squeeze().numpy()
        gt = gt.squeeze().numpy()
        mask = mask.squeeze().numpy()

        valid = mask > 0
        pred = pred[valid]
        gt = gt[valid]

        if len(gt) == 0:
            continue

        absrel = np.mean(np.abs(gt - pred) / gt)
        rmse = np.sqrt(np.mean((gt - pred) ** 2))
        mae = np.mean(np.abs(gt - pred))

        ratio = np.maximum(gt / pred, pred / gt)
        a1 = np.mean(ratio < 1.25)
        a2 = np.mean(ratio < 1.25 ** 2)
        a3 = np.mean(ratio < 1.25 ** 3)

        absrel_list.append(absrel)
        rmse_list.append(rmse)
        mae_list.append(mae)
        a1_list.append(a1)
        a2_list.append(a2)
        a3_list.append(a3)

    return {
        'abs_rel': float(np.mean(absrel_list)),
        'rmse': float(np.mean(rmse_list)),
        'mae': float(np.mean(mae_list)),
        'a1': float(np.mean(a1_list)),
        'a2': float(np.mean(a2_list)),
        'a3': float(np.mean(a3_list)),
    }
