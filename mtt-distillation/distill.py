import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils
from tqdm import tqdm
# Assuming utils.py is accessible and contains get_dataset, get_network, get_eval_pool, evaluate_synset, get_time, DiffAugment, ParamDiffAug
from utils import get_dataset, get_network, get_eval_pool, evaluate_synset, get_time, DiffAugment, ParamDiffAug, \
    TensorDataset
import wandb
import copy
import random
from reparam_module import ReparamModule

import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)


def main(args):
    if args.zca and args.texture:
        raise AssertionError("Cannot use zca and texture together")

    if args.texture and args.pix_init == "real":
        print(
            "WARNING: Using texture with real initialization will take a very long time to smooth out the boundaries between images.")

    # These are no longer directly relevant with the sequential loading strategy
    # if args.max_experts is not None and args.max_files is not None:
    #     args.total_experts = args.max_experts * args.max_files

    print("CUDNN STATUS: {}".format(torch.backends.cudnn.enabled))

    args.dsa = True if args.dsa == 'True' else False
    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Carica l'intero dataset reale MNIST una sola volta all'inizio
    (channel, im_size, num_classes_full, class_names_full, mean, std, dst_train_full, dst_test_full, testloader_full, loader_train_dict_full, class_map_full,
     class_map_inv_full) = (get_dataset(args.dataset, args.data_path, args.batch_real, args.subset, args=args))

    im_res = im_size[0]
    args.im_size = im_size

    # Prepare real data for efficient filtering (from buffer.py)
    images_all_full = []
    labels_all_full = []
    print("Costruzione del dataset completo per il filtraggio...")
    for i in tqdm(range(len(dst_train_full))):
        sample = dst_train_full[i]
        images_all_full.append(torch.unsqueeze(sample[0], dim=0))
        labels_all_full.append(int(sample[1]))
    images_all_full = torch.cat(images_all_full, dim=0).to("cpu")
    labels_all_full = torch.tensor(labels_all_full, dtype=torch.long, device="cpu")

    indices_class_full = [[] for c in range(num_classes_full)]
    for i, lab in tqdm(enumerate(labels_all_full)):
        indices_class_full[lab].append(i)

    print('Hyper-parameters before wandb: \n', args.__dict__)

    wandb.init(sync_tensorboard=False,
               project="DatasetDistillation_Continual",  # New project name for clarity
               job_type="CleanRepo",
               config=args,
               )

    # Re-assign args from wandb config
    args_dict_temp = args.__dict__  # Save current args before overwriting
    args = type('', (), {})()
    for key in wandb.config._items:
        setattr(args, key, wandb.config._items[key])
    for key, value in args_dict_temp.items():  # Ensure new args are also in wandb config
        if key not in wandb.config._items:
            setattr(args, key, value)

    args.dsa_param = ParamDiffAug()  # Re-initialize for safety after wandb
    dsa_params = args.dsa_param  # Store it for later use

    if args.zca:
        # Assuming zca_trans is loaded or created here if needed for reconstruction
        # For simplicity, we might skip ZCA inverse transform for now unless strictly necessary
        zca_trans = None  # Placeholder
    else:
        zca_trans = None

    args.dsa_param = dsa_params
    args.zca_trans = zca_trans  # Ensure it's set for args

    if args.batch_syn is None:
        # The batch_syn will be per-task, based on ipc * classes_in_task
        # For now, keep it as default or define it later
        pass  # args.batch_syn = num_classes_full * args.ipc is the old way, will be dynamic

    args.distributed = torch.cuda.device_count() > 1

    print('Hyper-parameters: \n', args.__dict__)
    print('Evaluation model pool: ',
          get_eval_pool(args.eval_mode, args.model, args.model))  # Use a dummy call for printing
    # Definizione di eval_it_pool
    eval_it_pool = np.arange(0, args.Iteration + 1, args.eval_it).tolist()

    # INIZIO LOGICA PER DISTILLAZIONE SEQUENZIALE E CUMULATIVA
    # Variabili globali per il dataset sintetico cumulativo finale
    # Inizialmente vuote, verranno popolate e aggiornate in ogni task
    # Saranno i dati finali che userà Mammoth
    final_synthetic_images = torch.tensor([]).to(args.device)
    final_synthetic_labels = torch.tensor([], dtype=torch.long).to(args.device)

    # Percorso base per caricare le traiettorie degli esperti
    expert_buffer_dir = os.path.join(args.buffer_path, args.dataset, args.model)
    print(f"Directory per le traiettorie degli esperti: {expert_buffer_dir}")

    # Loop principale per ogni task sequenziale
    for task_id in range(args.num_tasks):
        current_cumulative_classes = []
        for i in range(task_id + 1):
            start_class = i * args.classes_per_task
            end_class = (i + 1) * args.classes_per_task
            current_cumulative_classes.extend(list(range(start_class, end_class)))
        current_cumulative_classes = sorted(list(set(current_cumulative_classes)))

        print(f"\n--- Inizio Distillazione per Task {task_id} (Classi cumulative: {current_cumulative_classes}) ---")

        # Filtra i dati reali PER LE CLASSI CORRENTI DEL TASK (non le cumulative) per la valutazione o inizializzazione
        current_task_new_classes = list(range(task_id * args.classes_per_task, (task_id + 1) * args.classes_per_task))
        print(f"Classi nuove per questo task (da distillare): {current_task_new_classes}")

        # Map original class labels to the expert's 0-indexed labels for the current cumulative task
        # This mapping is crucial for the expert's output
        label_map_expert_to_0_indexed = {original_label: new_label for new_label, original_label in
                                         enumerate(current_cumulative_classes)}
        # Inizializza i dati sintetici per le classi NEOTRODOTTE in questo task
        # IPC (Images Per Class) si applica a ciascuna di queste nuove classi
        num_new_classes = len(current_task_new_classes)
        # Remap these new classes to their 0-indexed labels for the synthetic data labels during distillation
        remapped_new_class_labels = torch.tensor([label_map_expert_to_0_indexed[c] for c in current_task_new_classes], dtype=torch.long, device="cpu")

        # label_syn will now only contain labels for the new classes in this task,
        # relative to the 0-indexed expert's view.
        # This assumes we are only distilling NEW data for current task, then combining.
        # An alternative: distill for ALL cumulative classes each time from scratch, more expensive.
        # We will focus on adding new classes.

        # Initialize synthetic images for the NEW classes of this task
        # Only create images for the new classes that appear in this task
        label_syn_current_task_new_classes = torch.tensor(
            [np.ones(args.ipc, dtype=np.int_) * label_map_expert_to_0_indexed[c] for c in current_task_new_classes],
            dtype=torch.long, requires_grad=False, device=args.device).view(-1)

        # image_syn_current_task_new_classes will hold the synthetic images being optimized for the new classes
        if args.texture:
            image_syn_current_task_new_classes = torch.randn(size=(
            num_new_classes * args.ipc, channel, im_size[0] * args.canvas_size, im_size[1] * args.canvas_size),
                                                             dtype=torch.float)
        else:
            image_syn_current_task_new_classes = torch.randn(
                size=(num_new_classes * args.ipc, channel, im_size[0], im_size[1]), dtype=torch.float)

        if args.pix_init == 'real':
            print(f'initialize synthetic data for new classes ({current_task_new_classes}) from random real images')
            for c_orig_new in current_task_new_classes:
                # Get real images for the original class label (c_orig_new)
                idx_shuffle = np.random.permutation(indices_class_full[c_orig_new])[:args.ipc]
                real_images_for_init = images_all_full[idx_shuffle].detach().data  # Use images_all_full directly

                # Find where to put these in image_syn_current_task_new_classes based on their remapped label
                remapped_idx = label_map_expert_to_0_indexed[c_orig_new]
                start_idx = remapped_idx * args.ipc
                end_idx = (remapped_idx + 1) * args.ipc

                # Adjust for the fact that label_syn_current_task_new_classes only covers new classes.
                # Need to find the correct slice within current_task_new_classes list.
                # Assuming labels are added sequentially for new classes:
                local_idx_in_new_classes = current_task_new_classes.index(c_orig_new)
                image_syn_current_task_new_classes.data[
                local_idx_in_new_classes * args.ipc:(local_idx_in_new_classes + 1) * args.ipc] = real_images_for_init
        else:
            print('initialize synthetic data from random noise')

        image_syn_current_task_new_classes = image_syn_current_task_new_classes.detach().to(args.device).requires_grad_(
            True)
        syn_lr = torch.tensor(args.lr_teacher).to(args.device).requires_grad_(True)
        optimizer_img = torch.optim.SGD([image_syn_current_task_new_classes], lr=args.lr_img, momentum=0.5)
        optimizer_lr = torch.optim.SGD([syn_lr], lr=args.lr_lr, momentum=0.5)
        optimizer_img.zero_grad()

        criterion = nn.CrossEntropyLoss().to(args.device)

        # Carica la traiettoria dell'esperto per il task cumulativo corrente
        expert_trajectory_file = os.path.join(expert_buffer_dir, f"replay_buffer_task{task_id}_cumulative.pt")
        if not os.path.exists(expert_trajectory_file):
            raise FileNotFoundError(
                f"Traiettoria esperto non trovata: {expert_trajectory_file}. Assicurati che buffer.py sia stato eseguito per tutti i task.")

        print(f"Caricamento traiettorie da: {expert_trajectory_file}")

        # buffer will now hold multiple expert trajectories for this specific cumulative task
        buffer = torch.load(expert_trajectory_file)
        # Select one expert trajectory from the loaded buffer. You can implement more sophisticated selection here.
        # For simplicity, we pick a random one.
        expert_trajectory_to_use = buffer[np.random.randint(0, len(buffer))]
        print(f"Utilizzando una traiettoria da {len(buffer)} esperti disponibili per Task {task_id}.")

        best_acc = {m: 0 for m in
                    get_eval_pool(args.eval_mode, args.model, args.model)}  # Re-initialize for this task's evaluation
        best_std = {m: 0 for m in get_eval_pool(args.eval_mode, args.model, args.model)}

        # Distillation Loop for the current task
        for it in range(0, args.Iteration + 1):
            save_this_it = False
            wandb.log({"Progress": it, f"Task_ID": task_id}, step=it)  # Log Task ID

            ''' Evaluate synthetic data (evaluates the *current* cumulative set if available, otherwise just new) '''
            if it in eval_it_pool:
                # Merge current synthetic images with the previous cumulative ones for evaluation
                # This is crucial for evaluating the model on the growing synthetic dataset

                # Concatenate newly distilled images with previously distilled cumulative images
                # Note: label_syn_current_task_new_classes uses 0-indexed labels for the expert's view.
                # When concatenating to final_synthetic_labels, these must be mapped back to ORIGINAL labels.

                # Collect all synthetic images for evaluation
                current_full_synthetic_images_for_eval = torch.cat(
                    [final_synthetic_images, image_syn_current_task_new_classes.detach()], dim=0)

                # Re-map labels of image_syn_current_task_new_classes back to original
                # The labels were 0-indexed based on current_cumulative_classes.
                # We need to map them back to their original values before concatenation.

                # Create reverse map: 0-indexed_expert_label -> original_label
                reverse_label_map_expert = {new_label: original_label for original_label, new_label in
                                            label_map_expert_to_0_indexed.items()}

                # Apply reverse map to current task's new synthetic labels
                original_labels_for_new_syn = torch.tensor(
                    [reverse_label_map_expert[lbl.item()] for lbl in label_syn_current_task_new_classes],
                    dtype=torch.long, device=args.device)

                current_full_synthetic_labels_for_eval = torch.cat(
                    [final_synthetic_labels, original_labels_for_new_syn], dim=0)

                print(
                    f"Evaluating cumulative synthetic dataset (Task {task_id}). Total images: {len(current_full_synthetic_images_for_eval)}")

                for model_eval in get_eval_pool(args.eval_mode, args.model, args.model):
                    print(
                        '-------------------------\nEvaluation\nmodel_train = %s, model_eval = %s, iteration = %d (Task %d)' % (
                        args.model, model_eval, it, task_id))

                    net_eval = get_network(model_eval, channel, num_classes_full, im_size).to(
                        args.device)  # Eval net always on full 10 classes

                    accs_test, accs_train = [], []
                    for it_eval in range(args.num_eval):
                        image_syn_eval, label_syn_eval = copy.deepcopy(
                            current_full_synthetic_images_for_eval.detach()), copy.deepcopy(
                            current_full_synthetic_labels_for_eval.detach())
                        args.lr_net = syn_lr.item()
                        _, acc_train, acc_test = evaluate_synset(it_eval, net_eval, image_syn_eval, label_syn_eval,
                                                                 testloader_full, args, texture=args.texture)
                        accs_test.append(acc_test)
                        accs_train.append(acc_train)

                    acc_test_mean = np.mean(accs_test)
                    acc_test_std = np.std(accs_test)

                    # Update best metrics for this specific model and task
                    if acc_test_mean > best_acc[model_eval]:
                        best_acc[model_eval] = acc_test_mean
                        best_std[model_eval] = acc_test_std
                        save_this_it = True  # Flag to save the best cumulative synthetic images

                    print('Evaluate %d random %s, mean = %.4f std = %.4f\n-------------------------' % (
                    len(accs_test), model_eval, acc_test_mean, acc_test_std))
                    wandb.log({f'Accuracy_Task{task_id}/{model_eval}': acc_test_mean}, step=it)
                    wandb.log({f'Max_Accuracy_Task{task_id}/{model_eval}': best_acc[model_eval]}, step=it)
                    wandb.log({f'Std_Task{task_id}/{model_eval}': acc_test_std}, step=it)
                    wandb.log({f'Max_Std_Task{task_id}/{model_eval}': best_std[model_eval]}, step=it)

            # Save cumulative synthetic data if it's the best performing or at intervals
            if it in eval_it_pool and (save_this_it or it % 1000 == 0):
                with torch.no_grad():
                    # Save the *current cumulative* synthetic dataset, not just the newly distilled part
                    image_save = current_full_synthetic_images_for_eval.cuda()  # From the evaluation step
                    label_save = current_full_synthetic_labels_for_eval.cuda()  # From the evaluation step

                    save_dir = os.path.join(".", "logged_files", args.dataset, wandb.run.name, f"task_{task_id}")
                    if not os.path.exists(save_dir):
                        os.makedirs(save_dir)

                    torch.save(image_save.cpu(), os.path.join(save_dir, f"images_cumulative_it{it}.pt"))
                    torch.save(label_save.cpu(), os.path.join(save_dir, f"labels_cumulative_it{it}.pt"))

                    if save_this_it:
                        torch.save(image_save.cpu(), os.path.join(save_dir, f"images_cumulative_best.pt"))
                        torch.save(label_save.cpu(), os.path.join(save_dir, f"labels_cumulative_best.pt"))

                    # Log images to wandb (for newly distilled part)
                    wandb.log({f"Pixels_New_Classes_Task{task_id}": wandb.Histogram(
                        torch.nan_to_num(image_syn_current_task_new_classes.detach().cpu()))}, step=it)

                    if args.ipc < 50 or args.force_save:
                        upsampled_new = image_syn_current_task_new_classes.cuda()
                        if args.dataset != "ImageNet":
                            upsampled_new = torch.repeat_interleave(upsampled_new, repeats=4, dim=2)
                            upsampled_new = torch.repeat_interleave(upsampled_new, repeats=4, dim=3)
                        grid_new = torchvision.utils.make_grid(upsampled_new, nrow=num_new_classes, normalize=True,
                                                               scale_each=True)  # Row for new classes
                        wandb.log({f"Synthetic_Images_New_Classes_Task{task_id}": wandb.Image(
                            torch.nan_to_num(grid_new.detach().cpu()))}, step=it)

                        # Also log the full cumulative dataset images
                        upsampled_full = image_save
                        if args.dataset != "ImageNet":
                            upsampled_full = torch.repeat_interleave(upsampled_full, repeats=4, dim=2)
                            upsampled_full = torch.repeat_interleave(upsampled_full, repeats=4, dim=3)
                        grid_full = torchvision.utils.make_grid(upsampled_full, nrow=num_classes_full, normalize=True,
                                                                scale_each=True)  # Row for all classes
                        wandb.log({f"Synthetic_Images_Cumulative_Task{task_id}": wandb.Image(
                            torch.nan_to_num(grid_full.detach().cpu()))}, step=it)

            wandb.log({f"Synthetic_LR_Task{task_id}": syn_lr.detach().cpu()}, step=it)

            # Load the current expert trajectory to get starting and target parameters
            # The 'start_epoch' and 'expert_epochs' refer to the expert's training epochs.
            # expert_trajectory_to_use is already selected for this task
            start_epoch = np.random.randint(0, args.max_start_epoch)
            starting_params = expert_trajectory_to_use[start_epoch]
            target_params = expert_trajectory_to_use[start_epoch + args.expert_epochs]
            target_params = torch.cat([p.data.to(args.device).reshape(-1) for p in target_params], 0)

            # Initialize a new student network for the current distillation step
            # The student network should be able to classify ALL cumulative classes for this task.
            # Its output layer should have 'len(current_cumulative_classes)' neurons.
            student_net = get_network(args.model, channel, num_classes_full, im_size, dist=False).to(args.device)
            student_net = ReparamModule(student_net)
            if args.distributed:
                student_net = torch.nn.DataParallel(student_net)
            student_net.train()

            num_params = sum([np.prod(p.size()) for p in (student_net.parameters())])

            # Initialize student parameters with starting_params from the expert
            student_params = [
                torch.cat([p.data.to(args.device).reshape(-1) for p in starting_params], 0).requires_grad_(True)]
            starting_params_flat = torch.cat([p.data.to(args.device).reshape(-1) for p in starting_params], 0)

            # The synthetic images being optimized are only for the NEW classes of this task
            syn_images_batch = image_syn_current_task_new_classes
            # The labels are the 0-indexed ones for the new classes in this task
            y_hat_batch = label_syn_current_task_new_classes.to(args.device)

            param_loss_list = []
            param_dist_list = []
            indices_chunks = []

            for step in range(args.syn_steps):
                if not indices_chunks:
                    indices = torch.randperm(len(syn_images_batch))
                    indices_chunks = list(torch.split(indices, args.batch_syn_per_task))  # Use new batch_syn_per_task
                these_indices = indices_chunks.pop()

                x = syn_images_batch[these_indices]
                this_y = y_hat_batch[these_indices]

                if args.texture:
                    x = torch.cat([torch.stack([torch.roll(im, (torch.randint(im_size[0] * args.canvas_size, (1,)),
                                                                torch.randint(im_size[1] * args.canvas_size, (1,))),
                                                           (1, 2))[:, :im_size[0], :im_size[1]] for im in x]) for _ in
                                   range(args.canvas_samples)])
                    this_y = torch.cat([this_y for _ in range(args.canvas_samples)])

                if args.dsa and (not args.no_aug):
                    x = DiffAugment(x, args.dsa_strategy, param=args.dsa_param)

                if args.distributed:
                    forward_params = student_params[-1].unsqueeze(0).expand(torch.cuda.device_count(), -1)
                else:
                    forward_params = student_params[-1]

                # Important: The student network for distillation (student_net) should classify
                # based on the 0-indexed labels of the *current cumulative classes*.
                # If current_cumulative_classes are [0,1,2,3], its output will be 4 neurons (0,1,2,3).
                # The 'this_y' labels for the new classes are already remapped to this 0-indexed range.
                x = student_net(x, flat_param=forward_params)
                ce_loss = criterion(x,
                                    this_y)  # CrossEntropyLoss will match output of student_net with this_y (0-indexed)

                grad = torch.autograd.grad(ce_loss, student_params[-1], create_graph=True)[0]
                student_params.append(student_params[-1] - syn_lr * grad)

            param_loss = torch.tensor(0.0).to(args.device)
            param_dist = torch.tensor(0.0).to(args.device)

            # Ensure student_params[-1] and target_params have the same dimension after ReparamModule transformation
            # If target_params come from an expert trained on num_classes_full (10), but student_net
            # is initialized with len(current_cumulative_classes) neurons, there's a mismatch.
            # We need to adapt the target_params to match the current student_net's architecture,
            # or ensure the student_net always has num_classes_full outputs.
            # The latter is safer for compatibility with original distillation logic.
            # Let's assume get_network for student_net takes num_classes_full as output.

            # We need to ensure that the target_params match the *current student_net's* architecture.
            # If `get_network` in `buffer.py` creates an expert with `num_classes_full` output neurons,
            # then `target_params` (from expert_trajectory_to_use) will correspond to this.
            # If `student_net` is now created with `len(current_cumulative_classes)` output neurons,
            # then `target_params` needs to be *pruned* or `student_net` needs to be `num_classes_full`.
            # For simplicity, let's make `student_net` consistent with expert output: `num_classes_full`.

            # This requires a change in student_net initialization above as well.
            # student_net = get_network(args.model, channel, num_classes_full, im_size, dist=False).to(args.device)

            param_loss += torch.nn.functional.mse_loss(student_params[-1], target_params, reduction="sum")
            param_dist += torch.nn.functional.mse_loss(starting_params_flat, target_params,
                                                       reduction="sum")  # Renamed to avoid confusion

            param_loss_list.append(param_loss)
            param_dist_list.append(param_dist)

            param_loss /= num_params
            param_dist /= num_params
            param_loss /= param_dist  # Normalized loss

            grand_loss = param_loss

            optimizer_img.zero_grad()
            optimizer_lr.zero_grad()

            grand_loss.backward()

            optimizer_img.step()
            optimizer_lr.step()

            wandb.log({f"Grand_Loss_Task{task_id}": grand_loss.detach().cpu(),
                       f"Start_Epoch_Task{task_id}": start_epoch}, step=it)

            for _ in student_params:
                del _

            if it % 10 == 0:
                print(f'{get_time()} Task {task_id} iter = {it:04d}, loss = {grand_loss.item():.4f}')

        # After completing distillation for the current task's new classes:
        # Update the final_synthetic_images and final_synthetic_labels
        # by combining previous cumulative data with the newly optimized images

        # Ensure image_syn_current_task_new_classes has its gradients detached
        # and labels are mapped back to ORIGINAL labels for the final dataset.

        # NON sposteremo subito su CPU, ma li manterremo sul device per la concatenazione
        newly_distilled_images = image_syn_current_task_new_classes.detach()  # Rimosso .cpu()
        # Assicurati che i label vengano creati direttamente sul dispositivo corretto
        original_labels_for_new_syn = torch.tensor(
            [reverse_label_map_expert[lbl.item()] for lbl in label_syn_current_task_new_classes.detach().cpu()],
            dtype=torch.long).to(args.device)  # Aggiunto .to(args.device)

        # Concatenate to the global cumulative synthetic dataset
        final_synthetic_images = torch.cat([final_synthetic_images, newly_distilled_images], dim=0)
        final_synthetic_labels = torch.cat([final_synthetic_labels, original_labels_for_new_syn], dim=0)


        print(
            f"\n--- Completato Distillazione per Task {task_id}. Dataset sintetico cumulativo attuale: {len(final_synthetic_images)} immagini ---")

    # --------------------------------------------------------------------------
    # FINE LOGICA PER DISTILLAZIONE SEQUENZIALE E CUMULATIVA
    # --------------------------------------------------------------------------

    # Salva il dataset sintetico finale una volta completati tutti i task
    final_save_dir = os.path.join(".", "logged_files", args.dataset, wandb.run.name, "final_synthetic_dataset")
    if not os.path.exists(final_save_dir):
        os.makedirs(final_save_dir)

    print(
        f"\n--- Salvataggio Dataset Sintetico Finale Unico ({len(final_synthetic_images)} immagini) in: {final_save_dir} ---")
    torch.save(final_synthetic_images.cpu(), os.path.join(final_save_dir, "final_synthetic_images.pt"))
    torch.save(final_synthetic_labels.cpu(), os.path.join(final_save_dir, "final_synthetic_labels.pt"))
    print("Salvataggio completato.")

    wandb.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Parameter Processing')

    parser.add_argument('--dataset', type=str, default='MNIST', help='dataset')  # Changed to MNIST
    parser.add_argument('--subset', type=str, default='all', help='subset')  # Changed to all

    parser.add_argument('--model', type=str, default='ConvNet', help='model')
    parser.add_argument('--res', type=int, default=28, help='resolution for MNIST')  # Changed to 28

    parser.add_argument('--ipc', type=int, default=10, help='image(s) per class')  # Increased IPC for better results

    parser.add_argument('--eval_mode', type=str, default='S', help='eval_mode, check utils.py for more info')
    parser.add_argument('--num_eval', type=int, default=5, help='how many networks to evaluate on')
    parser.add_argument('--eval_it', type=int, default=200, help='how often to evaluate')

    parser.add_argument('--epoch_eval_train', type=int, default=300,
                        help='epochs to train a model with synthetic data')
    parser.add_argument('--Iteration', type=int, default=5000,
                        help='how many distillation steps to perform per task')  # Iteration now applies per task

    parser.add_argument('--lr_img', type=float, default=1000, help='learning rate for updating synthetic images')
    parser.add_argument('--lr_lr', type=float, default=1e-05, help='learning rate for updating... learning rate')
    parser.add_argument('--lr_teacher', type=float, default=0.01, help='initialization for synthetic learning rate')
    parser.add_argument('--lr_init', type=float, default=0.01, help='how to init lr (alpha)')

    parser.add_argument('--batch_real', type=int, default=32, help='batch size for real data')
    parser.add_argument('--batch_syn', type=int, default=None, help='Original batch_syn, no longer used directly')
    parser.add_argument('--batch_syn_per_task', type=int, default=32,
                        help='batch size for synthetic data during distillation for current task')  # NEW batch size
    parser.add_argument('--batch_train', type=int, default=32,
                        help='batch size for training networks (for evaluation)')

    parser.add_argument('--pix_init', type=str, default='real', choices=["noise", "real"],
                        help='noise/real: initialize synthetic images from random noise or randomly sampled real images.')

    parser.add_argument('--dsa', type=str, default='True', choices=['True', 'False'],
                        help='whether to use differentiable Siamese augmentation.')
    parser.add_argument('--dsa_strategy', type=str, default='color_crop_cutout_flip_scale_rotate',
                        help='differentiable Siamese augmentation strategy')

    parser.add_argument('--data_path', type=str, default='data', help='dataset path')
    parser.add_argument('--buffer_path', type=str, default='./buffers', help='buffer path')

    parser.add_argument('--expert_epochs', type=int, default=3, help='how many expert epochs the target params are')
    parser.add_argument('--syn_steps', type=int, default=20, help='how many steps to take on synthetic data')
    parser.add_argument('--max_start_epoch', type=int, default=25, help='max epoch we can start at')

    parser.add_argument('--zca', action='store_true', help="do ZCA whitening")
    parser.add_argument('--load_all', action='store_true',
                        help="Original, no longer directly used for sequential loading")
    parser.add_argument('--no_aug', type=bool, default=False, help='this turns off diff aug during distillation')

    parser.add_argument('--texture', action='store_true', help="will distill textures instead")
    parser.add_argument('--canvas_size', type=int, default=2, help='size of synthetic canvas')
    parser.add_argument('--canvas_samples', type=int, default=1, help='number of canvas samples per iteration')

    parser.add_argument('--max_files', type=int, default=None,
                        help='Original, no longer directly used for sequential loading')
    parser.add_argument('--max_experts', type=int, default=None,
                        help='Original, no longer directly used for sequential loading')

    parser.add_argument('--force_save', action='store_true', help='this will save images for 50ipc')

    # NUOVI ARGOMENTI PER IL CONTINUAL LEARNING
    parser.add_argument('--num_tasks', type=int, default=5, help='numero totale di task sequenziali')
    parser.add_argument('--classes_per_task', type=int, default=2, help='numero di classi per task')

    args = parser.parse_args()

    main(args)
