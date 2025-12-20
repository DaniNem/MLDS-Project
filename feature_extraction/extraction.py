import torch
import os
import tqdm


def extract_features(model, loader, device):
    """Extract features from the data loader using the provided model."""
    all_feats = []
    all_labels = []
    with torch.no_grad():
        for imgs, labels in tqdm.tqdm(loader):
            imgs = imgs.to(device)
            feats = model(imgs)
            all_feats.append(feats.cpu())
            all_labels.append(labels)
    features = torch.cat(all_feats, dim=0)
    labels = torch.cat(all_labels, dim=0)
    return features, labels


#
# def extract_features(model, loader, device):
#     """Extract features from the data loader using the provided model."""
#     all_feats = []
#     all_labels = []
#     # Set the model to evaluation mode
#     model.eval()
#
#     with torch.no_grad():
#         # Use autocast for mixed precision (FP16) inference
#         with torch.autocast(device_type='cuda', dtype=torch.float16):
#             for imgs, labels in tqdm.tqdm(loader):
#                 imgs = imgs.to(device)
#                 feats = model(imgs)
#                 all_feats.append(feats.cpu())
#                 all_labels.append(labels)
#
#     features = torch.cat(all_feats, dim=0)
#     labels = torch.cat(all_labels, dim=0)
#     return features, labels

def save_features(output_dir, features, labels):
    """Save extracted features and labels to disk."""
    os.makedirs(output_dir, exist_ok=True)
    feats_path = os.path.join(output_dir, "features.pt")
    labs_path = os.path.join(output_dir, "labels.pt")
    torch.save(features, feats_path)
    torch.save(labels, labs_path)
