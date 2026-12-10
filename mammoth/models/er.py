"""
This module implements the simplest form of rehearsal training: Experience Replay. It maintains a buffer
of previously seen examples and uses them to augment the current batch during training.

Example usage:
    model = Er(backbone, loss, args, transform, dataset)
    loss = model.observe(inputs, labels, not_aug_inputs, epoch)

"""

# Copyright 2020-present, Pietro Buzzega, Matteo Boschini, Angelo Porrello, Davide Abati, Simone Calderara.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import os

from models.utils.continual_model import ContinualModel
from utils.args import add_rehearsal_args, ArgumentParser
from utils.buffer import Buffer


class Er(ContinualModel):
    """Continual learning via Experience Replay."""
    NAME = 'er'
    COMPATIBILITY = ['class-il', 'domain-il', 'task-il', 'general-continual']

    @staticmethod
    def get_parser(parser) -> ArgumentParser:
        """
        Returns an ArgumentParser object with predefined arguments for the Er model.

        This model requires the `add_rehearsal_args` to include the buffer-related arguments.
        """
        add_rehearsal_args(parser)
        return parser

    def __init__(self, backbone, loss, args, transform, dataset=None):
        """
        The ER model maintains a buffer of previously seen examples and uses them to augment the current batch during training.
        """
        super(Er, self).__init__(backbone, loss, args, transform, dataset=dataset)
        self.buffer = Buffer(self.args.buffer_size)
        self.distilled_loaded = False

    def observe(self, inputs, labels, not_aug_inputs, epoch=None):
        """
        ER trains on the current task using the data provided,
        but also augments the batch with data from the buffer.
        """

        real_batch_size = inputs.shape[0]

        self.opt.zero_grad()
        if not self.buffer.is_empty():
            buf_inputs, buf_labels = self.buffer.get_data(
                self.args.minibatch_size, transform=self.transform, device=self.device)
            inputs = torch.cat((inputs, buf_inputs))
            labels = torch.cat((labels, buf_labels))

        outputs = self.net(inputs)
        loss = self.loss(outputs, labels)
        loss.backward()
        self.opt.step()

        # Caricamento del dataset distillato (una sola volta)
        if self.args.use_distilled_data:
            if not hasattr(self, "distilled_loaded") or not self.distilled_loaded:
                self._add_distilled_to_buffer()
                self.distilled_loaded = True
        else:
            # Normale comportamento ER: salvataggio nel buffer dei dati reali
            self.buffer.add_data(examples=not_aug_inputs, labels=labels[:real_batch_size])

        return loss.item()

    def _add_distilled_to_buffer(self, inputs=None, labels=None):
        folder = self.args.distilled_buffer_path  # percorso alla cartella
        img_path = os.path.join(folder, "final_synthetic_images.pt")
        lbl_path = os.path.join(folder, "final_synthetic_labels.pt")

        print(f"[DEBUG] Caricamento immagini da: {img_path}")
        print(f"[DEBUG] Caricamento etichette da: {lbl_path}")

        assert os.path.exists(img_path), f"File immagini non trovato: {img_path}"
        assert os.path.exists(lbl_path), f"File etichette non trovato: {lbl_path}"

        imgs = torch.load(img_path)
        labels = torch.load(lbl_path)

        print(f"[DEBUG] Caricate {imgs.shape[0]} immagini distillate.")

        per_class = self.args.n_distilled_per_class
        selected_imgs = []
        selected_labels = []

        num_classes = labels.max().item() + 1
        for cls in range(num_classes):
            idxs = (labels == cls).nonzero(as_tuple=True)[0]
            if len(idxs) == 0:
                continue
            selected = idxs[:per_class]
            selected_imgs.append(imgs[selected])
            selected_labels.append(labels[selected])

        if selected_imgs:
            final_imgs = torch.cat(selected_imgs)
            final_labels = torch.cat(selected_labels)
            self.buffer.add_data(examples=final_imgs, labels=final_labels)
            print(f"[DEBUG] Inserite nel buffer {final_imgs.shape[0]} immagini sintetiche.")