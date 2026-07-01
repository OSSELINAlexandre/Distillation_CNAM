import os
import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

## PyTorch
import torch.utils.data as data
import torch.optim as optim

## Torchvision
import torch
import torch.nn as nn
import torchvision
import torch.nn.functional as F

import Devoir_CNAM_Distillation_DataLoader
import Devoir_CNAM_ClassesUtils
import pandas as pd
import matplotlib.pyplot as plt

class StudentDistilledResNet(pl.LightningModule):

    def __init__(self, num_classes, lr, weight_decay, max_epochs=100):
        super().__init__()
        self.save_hyperparameters()
        self.model = torchvision.models.resnet18(num_classes=num_classes)

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(),
                                lr=self.hparams.lr,
                                weight_decay=self.hparams.weight_decay)
        lr_scheduler = optim.lr_scheduler.MultiStepLR(optimizer,
                                                      milestones=[int(self.hparams.max_epochs*0.7),
                                                                  int(self.hparams.max_epochs*0.9)],
                                                      gamma=0.1)
        return [optimizer], [lr_scheduler]

    def _define_distillParam(self, teacherModel, LinearEval, studentWeight=0.8):
        self.teacher = teacherModel.convnet
        self.lastLin = LinearEval
        self.teacher.fc = nn.Identity()
        #self.teacherFeatureRep = 0.1
        self.studentOwnLearningWeight = (1 - studentWeight)
        self.teacherDistillationWeight = studentWeight #- self.teacherFeatureRep
        self.teacher.eval()
        self.lastLin.eval()
        #Fixation des gradients pour qu'il n'y ai pas modification du tuteur.
        for p in self.teacher.parameters():
            p.requires_grad = False

        for p in self.lastLin.parameters():
            p.requires_grad = False


#Feature learning : prendre également une perte sur la représentation interne de l'enseignant,
#sachant que les deux architectures sont similaires.
#Il s'agit de faire passer par les couches les unes après les autres en reprenant le constructeur du ResNet18 disponible
#Pour afficher une sortie en dimension équivalentes à celle de l'enseignant.


    ###Test git hub pour voir comment ça fonctionne !!


    def _forward_features(self, x):
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)
        x = self.model.avgpool(x)
        x = torch.flatten(x, 1)


        return x

    def _calculate_loss(self, batch, mode='train'):
        imgs, labels = batch

        student_feat = self._forward_features(imgs)
        student_logits = self.model.fc(student_feat)

        with torch.no_grad():
            pre_teacher_logits = self.teacher(imgs)
            teacher_logits = self.lastLin.model(pre_teacher_logits)
            soft_targets = nn.functional.softmax(teacher_logits / 0.5, dim=-1)

        soft_prob = nn.functional.log_softmax(student_logits / 0.5, dim=-1)
        soft_targets_loss = torch.sum(soft_targets * (soft_targets.log() - soft_prob)) / soft_prob.size()[0]

        student_loss = F.cross_entropy(student_logits, labels)
        #feature_loss = F.mse_loss(student_feat, pre_teacher_logits)

        finalLoss = (
                self.teacherDistillationWeight * soft_targets_loss
                + self.studentOwnLearningWeight * student_loss
  #              + self.teacherFeatureRep * feature_loss
        )

        acc = (student_logits.argmax(dim=-1) == labels).float().mean()

        self.log(mode + '_loss', finalLoss, prog_bar=True, on_epoch=True, on_step=False)
        self.log(mode + '_acc', acc, prog_bar=True, on_epoch=True, on_step=False)
        self.log(mode + '_kd_loss', soft_targets_loss, on_epoch=True, on_step=False)
        self.log(mode + '_ce_loss', student_loss, on_epoch=True, on_step=False)
        self.log(mode + '_tit_loss', student_loss, on_epoch=True, on_step=True)

        return finalLoss

    def training_step(self, batch, batch_idx):
        return self._calculate_loss(batch, mode='train')

    def validation_step(self, batch, batch_idx):
        self._calculate_loss(batch, mode='val')

    def test_step(self, batch, batch_idx):
        self._calculate_loss(batch, mode='test')


    def train_dist(self, batch_size, utils, max_epochs=500):
        logger = CSVLogger(save_dir=utils.CHECKPOINT_PATH, name="distillation_logs")

        trainer = pl.Trainer(default_root_dir=os.path.join(utils.CHECKPOINT_PATH, 'Dist'),
                             accelerator="gpu" if str(utils.device).startswith("cuda") else "cpu",
                             devices=1,
                             max_epochs=max_epochs,
                             logger=logger,
                             callbacks=[ModelCheckpoint(save_weights_only=True, mode='max', monitor='val_acc'),
                                        LearningRateMonitor('epoch')])

        train_loader = data.DataLoader(utils.train_subset, batch_size=batch_size, shuffle=True,
                                       drop_last=True, pin_memory=True, num_workers=utils.NUM_WORKERS)

        val_loader = data.DataLoader(utils.val_subset, batch_size=batch_size, shuffle=False,
                                     drop_last=False, pin_memory=True, num_workers=utils.NUM_WORKERS)

        test_loader = data.DataLoader(utils.test_img_data, batch_size=batch_size, shuffle=False,
                                     drop_last=False, pin_memory=True, num_workers=utils.NUM_WORKERS)



        trainer.fit(self, train_loader, val_loader)
        metrics_path = os.path.join(trainer.logger.log_dir, "metrics.csv")

        train_result = trainer.test(self, train_loader, verbose=False)
        val_result = trainer.test(self, val_loader, verbose=False)
        test_result = trainer.test(self, test_loader, verbose=False)

        result = {
            "train": train_result[0]["test_acc"],
            "val": val_result[0]["test_acc"],
            "test": test_result[0]["test_acc"],
            "metrics_path": metrics_path
        }

        return result

def get_metric_per_epoch(df, metric_name):
    sub = df[["epoch", metric_name]].dropna().copy()
    sub["epoch"] = sub["epoch"].astype(int)
    sub = sub.sort_values("epoch")
    sub = sub.groupby("epoch", as_index=False)[metric_name].last()
    return sub

#================= Params =================#
pl.seed_everything(42)
batch_size = 256
num_classes = 10
lr = 1e-3
weight_decay=2e-4
max_epochs=100
temperature = 0.07
hidden_dim=128
#================= Params =================#

utils = Devoir_CNAM_Distillation_DataLoader.DataLoader(device=(torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")))
output_dir = os.path.join(utils.CHECKPOINT_PATH, "plots")
os.makedirs(output_dir, exist_ok=True)

pretrained_SimClr_filename = os.path.join(utils.CHECKPOINT_PATH, "SimCLR.ckpt")
pretrained_ResNet_filename = os.path.join(utils.CHECKPOINT_PATH, "ResNet.ckpt")
lastLinear_filename        = os.path.join(utils.CHECKPOINT_PATH, "LogisticRegression_500.ckpt")

#if os.path.isfile(pretrained_SimClr_filename) and os.path.isfile(pretrained_ResNet_filename) and  os.path.isfile(lastLinear_filename):

#loadedResNet = Devoir_CNAM_ClassesUtils.SimCLR.load_from_checkpoint(pretrained_SimClr_filename)
#loadedLinReg = Devoir_CNAM_ClassesUtils.LogisticRegression.load_from_checkpoint(lastLinear_filename)

teacherNetwork, teacherRes = Devoir_CNAM_ClassesUtils.train_simclr(batch_size=batch_size,
                                                                   utils=utils,
                                                                   hidden_dim=hidden_dim,
                                                                   lr=lr,
                                                                   temperature=temperature,
                                                                   weight_decay=weight_decay,
                                                                   max_epochs=30)

train_feats_simclr = Devoir_CNAM_ClassesUtils.prepare_data_features(utils, teacherNetwork, utils.train_subset)
val_feats_simclr = Devoir_CNAM_ClassesUtils.prepare_data_features(utils, teacherNetwork, utils.val_subset)

logModel, LogRes = Devoir_CNAM_ClassesUtils.train_logreg(batch_size=64,
                                                        train_feats_data=train_feats_simclr,
                                                        test_feats_data=val_feats_simclr,
                                                        feature_dim=train_feats_simclr.tensors[0].shape[1],
                                                        num_classes=num_classes,
                                                        lr=lr,
                                                        weight_decay=weight_decay,
                                                        max_epochs= max_epochs,
                                                        utils=utils)

studentNetwork = StudentDistilledResNet(lr=lr,
                                        weight_decay=weight_decay,
                                        max_epochs=max_epochs,
                                        num_classes=num_classes)

studentNetwork._define_distillParam(teacherNetwork, logModel)

res = studentNetwork.train_dist(batch_size=batch_size,
                                utils = utils,
                                max_epochs=max_epochs)

resnet_model, resnet_result = Devoir_CNAM_ClassesUtils.train_resnet(batch_size=batch_size,
                                                                    utils=utils,
                                                                    num_classes=num_classes,
                                                                    lr=lr,
                                                                    weight_decay=weight_decay,
                                                                    max_epochs=max_epochs)

print(f"[Teacher] : Top-1 on contrastive eval set: {100 * teacherRes['test']:4.2f}%")
print(f"[LogRes] : Accuracy on training set: {100 * LogRes['train']:4.2f}%")
print(f"[LogRes] : Accuracy on test set: {100 * LogRes['test']:4.2f}%")
print(f"[Baseline] : Accuracy on training set: {100 * resnet_result['train']:4.2f}%")
print(f"[Baseline] : Accuracy on test set: {100 * resnet_result['test']:4.2f}%")
print(f"[Dist] : Accuracy on training set: {100 * res['train']:4.2f}%")
print(f"[Dist] : Accuracy on test set: {100 * res['test']:4.2f}%")

##### Code complètement généré #####
df_dist = pd.read_csv(res["metrics_path"])
df_base = pd.read_csv(resnet_result["metrics_path"])

print("Dist columns:", df_dist.columns.tolist())
print("Base columns:", df_base.columns.tolist())

# Accuracy
base_val_acc = get_metric_per_epoch(df_base, "val_acc")
dist_val_acc = get_metric_per_epoch(df_dist, "val_acc")

# Loss
base_val_loss = get_metric_per_epoch(df_base, "val_loss")
dist_val_loss = get_metric_per_epoch(df_dist, "val_loss")

# Train accuracy
base_train_acc = get_metric_per_epoch(df_base, "train_acc")
dist_train_acc = get_metric_per_epoch(df_dist, "train_acc")

# Train loss
base_train_loss = get_metric_per_epoch(df_base, "train_loss")
dist_train_loss = get_metric_per_epoch(df_dist, "train_loss")

# 1) Validation accuracy
plt.figure(figsize=(8, 5))
plt.plot(base_val_acc["epoch"], base_val_acc["val_acc"], label="Baseline ResNet")
plt.plot(dist_val_acc["epoch"], dist_val_acc["val_acc"], label="Distilled ResNet")
plt.xlabel("Epoch")
plt.ylabel("Validation Accuracy")
plt.title("Baseline vs Distilled - Validation Accuracy")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(output_dir, "baseline_vs_distilled_val_acc.png"), dpi=200, bbox_inches="tight")
plt.close()

# 2) Validation loss
plt.figure(figsize=(8, 5))
plt.plot(base_val_loss["epoch"], base_val_loss["val_loss"], label="Baseline ResNet")
plt.plot(dist_val_loss["epoch"], dist_val_loss["val_loss"], label="Distilled ResNet")
plt.xlabel("Epoch")
plt.ylabel("Validation Loss")
plt.title("Baseline vs Distilled - Validation Loss")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(output_dir, "baseline_vs_distilled_val_loss.png"), dpi=200, bbox_inches="tight")
plt.close()

# 3) Train accuracy
plt.figure(figsize=(8, 5))
plt.plot(base_train_acc["epoch"], base_train_acc["train_acc"], label="Baseline ResNet")
plt.plot(dist_train_acc["epoch"], dist_train_acc["train_acc"], label="Distilled ResNet")
plt.xlabel("Epoch")
plt.ylabel("Train Accuracy")
plt.title("Baseline vs Distilled - Train Accuracy")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(output_dir, "baseline_vs_distilled_train_acc.png"), dpi=200, bbox_inches="tight")
plt.close()

# 4) Train loss
plt.figure(figsize=(8, 5))
plt.plot(base_train_loss["epoch"], base_train_loss["train_loss"], label="Baseline ResNet")
plt.plot(dist_train_loss["epoch"], dist_train_loss["train_loss"], label="Distilled ResNet")
plt.xlabel("Epoch")
plt.ylabel("Train Loss")
plt.title("Baseline vs Distilled - Train Loss")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(output_dir, "baseline_vs_distilled_train_loss.png"), dpi=200, bbox_inches="tight")
plt.close()

# 5) Bar chart final
plt.figure(figsize=(8, 5))
labels = ["Baseline train", "Baseline val", "Baseline test",
          "Distilled train", "Distilled val", "Distilled test"]
values = [
    100 * resnet_result["train"],
    100 * resnet_result["val"],
    100 * resnet_result["test"],
    100 * res["train"],
    100 * res["val"],
    100 * res["test"],
]
plt.bar(labels, values)
plt.ylabel("Accuracy (%)")
plt.title("Final Accuracy Comparison")
plt.grid(True, axis="y")
plt.xticks(rotation=20)
plt.savefig(os.path.join(output_dir, "final_accuracy_comparison.png"), dpi=200, bbox_inches="tight")
plt.close()

print("Plots saved in:", output_dir)
#### Code complètement généré #####

#else:
#    print("[Error] : Already trained weight were not correctly loaded")


