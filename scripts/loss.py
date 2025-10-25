import torch

def yolo_loss(predictions, targets, num_classes, lambda_coord = 5, lambda_noobj = 0.5):

    pred_boxes = predictions[..., :4]
    pred_conf = predictions[..., 4]
    pred_classes = predictions[..., 5:]
    
    target_boxes = targets[..., :4]
    target_conf = targets[..., 4]
    target_classes = targets[..., 5:]

    # localization_loss
    box_loss = lambda_coord * torch.sum((pred_boxes - target_boxes)**2)

    #confidence loss
    obj_loss = torch.sum((pred_conf - target_conf)**2)
    noobj_loss = lambda_noobj * torch.sum((pred_conf[target_conf == 0])**2) # penilize for no object boxes 

    # classification loss
    class_loss = torch.sum((target_classes - pred_classes) ** 2)

    # total loss - sum of all 
    total_loss = box_loss + obj_loss + noobj_loss + class_loss

    return total_loss

