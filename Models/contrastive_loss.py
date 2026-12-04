import torch
import torch.nn as nn

def contrastive_loss(logits_per_image,logits_per_text):
    batch_size=logits_per_iamge.shape[0]
    labels=torch.arange(
            batch_size,
            device=logits_per_image.device
    )

    loss_i=nn.CrossEntropyLoss()(logits_per_image,labels)
    loss_t=nn.CrossEntropyLoss()(logits_per_text,labels)

    return (loss_i+loss_t)/2