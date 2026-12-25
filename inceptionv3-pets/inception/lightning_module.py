"""LightningModule wrapping any classifier: cross-entropy, Adam, metrics."""
import torch
import torch.optim as optim
import torchmetrics
from lightning import LightningModule
from torch.nn import functional as F


class ImageClassifier(LightningModule):
    def __init__(self, model, lr=1e-3, num_classes=4):
        super().__init__()
        self.model = model
        self.lr = lr
        self.num_classes = num_classes
        self.save_hyperparameters(ignore=["model"])

        def metric(cls, **kwargs):
            return cls(task="multiclass", num_classes=num_classes, **kwargs)

        self.train_accuracy = metric(torchmetrics.Accuracy)
        self.val_accuracy = metric(torchmetrics.Accuracy)
        self.val_precision = metric(torchmetrics.Precision, average="macro")
        self.val_recall = metric(torchmetrics.Recall, average="macro")
        self.val_f1 = metric(torchmetrics.F1Score, average="macro")

        # Predictions of the most recent validation pass only (cleared at the
        # start of each pass), used for the final confusion matrix.
        self.val_preds = []
        self.val_targets = []

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        self.train_accuracy(logits, y)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train_accuracy", self.train_accuracy, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def on_validation_epoch_start(self):
        self.val_preds.clear()
        self.val_targets.clear()

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        for name, m in (("val_accuracy", self.val_accuracy), ("val_precision", self.val_precision),
                        ("val_recall", self.val_recall), ("val_f1", self.val_f1)):
            m(logits, y)
            self.log(name, m, on_step=False, on_epoch=True, prog_bar=name == "val_accuracy")
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.val_preds.append(logits.argmax(dim=1).cpu())
        self.val_targets.append(y.cpu())
        return loss

    def collected_validation(self):
        """(targets, preds) as numpy arrays from the last validation pass."""
        return torch.cat(self.val_targets).numpy(), torch.cat(self.val_preds).numpy()

    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=self.lr)
