import os
import argparse
import torch
import torch.nn as nn
from tqdm import tqdm
# Assuming utils.py is accessible and contains get_dataset, get_network, get_daparam, TensorDataset, epoch, ParamDiffAug
from utils import get_dataset, get_network, get_daparam, \
    TensorDataset, epoch, ParamDiffAug
import copy

import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)


def main(args):
    args.dsa = True if args.dsa == 'True' else False
    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    args.dsa_param = ParamDiffAug()

    # Carica l'intero dataset reale MNIST una sola volta
    # get_dataset fornisce già il dataset suddiviso in train/test e le informazioni generali
    channel, im_size, num_classes_full, class_names_full, mean, std, dst_train_full, dst_test_full, testloader_full, loader_train_dict_full, class_map_full, class_map_inv_full = get_dataset(
        args.dataset, args.data_path, args.batch_real, args.subset, args=args)

    print('Hyper-parameters: \n', args.__dict__)

    # Definisce la directory base per il salvataggio dei buffer
    base_save_dir = os.path.join(args.buffer_path, args.dataset, args.model)
    if not os.path.exists(base_save_dir):
        os.makedirs(base_save_dir)

    # Organizza l'intero dataset reale per facilitare il filtraggio per task
    images_all_full = []
    labels_all_full = []
    print("Costruzione del dataset completo per il filtraggio...")
    for i in tqdm(range(len(dst_train_full))):
        sample = dst_train_full[i]
        images_all_full.append(torch.unsqueeze(sample[0], dim=0))
        # Assicura che le etichette siano numeri interi
        labels_all_full.append(int(sample[1]))

    images_all_full = torch.cat(images_all_full, dim=0).to("cpu")
    labels_all_full = torch.tensor(labels_all_full, dtype=torch.long, device="cpu")

    # Verifica la distribuzione delle classi nel dataset completo
    indices_class_full = [[] for c in range(num_classes_full)]
    for i, lab in tqdm(enumerate(labels_all_full)):
        indices_class_full[lab].append(i)

    for c in range(num_classes_full):
        print(f'Dataset completo - Classe {c}: {len(indices_class_full[c])} immagini reali')

    # Controlla se gli argomenti per il continual learning sono stati forniti
    if not hasattr(args, 'num_tasks') or not hasattr(args, 'classes_per_task'):
        raise AttributeError("Per il continual learning, definire --num_tasks e --classes_per_task.")

    # Loop principale per generare le traiettorie degli esperti per ogni task sequenziale/cumulativo
    for task_id in range(args.num_tasks):
        current_cumulative_classes = []
        # Determina le classi per l'esperto cumulativo corrente
        for i in range(task_id + 1):
            start_class = i * args.classes_per_task
            end_class = (i + 1) * args.classes_per_task
            current_cumulative_classes.extend(list(range(start_class, end_class)))

        # Assicura classi uniche e ordinate
        current_cumulative_classes = sorted(list(set(current_cumulative_classes)))

        print(
            f"\n--- Generazione Traiettorie Esperto per Task {task_id} (Classi cumulative: {current_cumulative_classes}) ---")

        # Filtra i dati reali per il set cumulativo di classi corrente
        current_task_indices = []
        for c in current_cumulative_classes:
            current_task_indices.extend(indices_class_full[c])  # Usa gli indici del dataset completo

        images_current_task = images_all_full[current_task_indices].detach().clone()
        labels_current_task = labels_all_full[current_task_indices].detach().clone()

        # Rimappa le etichette a un intervallo 0-indicizzato per l'addestramento dell'esperto corrente
        # Questo è importante se il modello si aspetta etichette 0, 1, 2...
        label_map_expert = {original_label: new_label for new_label, original_label in
                            enumerate(current_cumulative_classes)}
        remapped_labels_current_task = torch.tensor([label_map_expert[lbl.item()] for lbl in labels_current_task],
                                                    dtype=torch.long, device="cpu")

        print(f"Numero di immagini reali per il task cumulativo corrente: {len(images_current_task)}")
        for c_orig, c_remap in label_map_expert.items():
            print(
                f'Classe originale {c_orig} (rimappata a {c_remap}): {torch.sum(labels_current_task == c_orig).item()} immagini')

        dst_train_current_task = TensorDataset(images_current_task, remapped_labels_current_task)
        trainloader_current_task = torch.utils.data.DataLoader(dst_train_current_task, batch_size=args.batch_train,
                                                               shuffle=True, num_workers=0)

        # La rete dell'esperto sarà inizializzata con il numero totale di classi (10 per MNIST)
        # Questo permette al modello di avere sempre lo stesso numero di neuroni in output (e.g., 10 per MNIST),
        # anche se viene addestrato solo su un sottoinsieme delle classi.
        # La funzione di loss si occuperà di considerare solo le classi attive.
        teacher_net_num_output_classes = num_classes_full

        all_experts_trajectories_for_this_cumulative_task = []
        for expert_it in range(
                args.num_experts):  # Addestra più esperti per la stessa configurazione di task cumulativo
            print(f"\n--- Avvio Esperto {expert_it + 1}/{args.num_experts} per Task {task_id} ---")

            # Re-inizializza la rete dell'esperto, l'ottimizzatore e le timestamp per ogni nuovo esperto
            teacher_net = get_network(args.model, channel, teacher_net_num_output_classes, im_size).to(args.device)
            teacher_net.train()
            lr = args.lr_teacher
            teacher_optim = torch.optim.SGD(teacher_net.parameters(), lr=lr, momentum=args.mom, weight_decay=args.l2)
            teacher_optim.zero_grad()

            current_expert_timestamps = []
            # Salva i parametri iniziali dell'esperto
            current_expert_timestamps.append([p.detach().cpu() for p in teacher_net.parameters()])

            lr_schedule = [args.train_epochs // 2 + 1]  # Semplice schedule di LR decay

            for e in range(args.train_epochs):
                # Addestra sui dati reali cumulativi del task corrente
                train_loss, train_acc = epoch("train", dataloader=trainloader_current_task, net=teacher_net,
                                              optimizer=teacher_optim,
                                              criterion=nn.CrossEntropyLoss().to(args.device), args=args, aug=True)

                # Salva i parametri dopo ogni epoca
                current_expert_timestamps.append([p.detach().cpu() for p in teacher_net.parameters()])

                # Applica il decay del learning rate se previsto
                if e in lr_schedule and args.decay:
                    lr *= 0.1
                    teacher_optim = torch.optim.SGD(teacher_net.parameters(), lr=lr, momentum=args.mom,
                                                    weight_decay=args.l2)
                    teacher_optim.zero_grad()

            all_experts_trajectories_for_this_cumulative_task.append(current_expert_timestamps)
            print(f"Completato Esperto {expert_it + 1}/{args.num_experts} per Task {task_id}")

        # Salva tutte le traiettorie `args.num_experts` per questo specifico task cumulativo
        # Il nome del file è cruciale per `distill.py` per caricare la traiettoria corretta.
        save_file_name = f"replay_buffer_task{task_id}_cumulative.pt"
        save_path = os.path.join(base_save_dir, save_file_name)

        print(
            f"Salvataggio di {len(all_experts_trajectories_for_this_cumulative_task)} traiettorie di esperti per Task {task_id} (classi cumulative: {current_cumulative_classes}) in: {save_path}")
        torch.save(all_experts_trajectories_for_this_cumulative_task, save_path)
        print("Salvataggio completato.")

    print("\n--- Tutte le Traiettorie degli Esperti Sequenziali/Cumulativi sono state generate ---")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Parameter Processing')
    parser.add_argument('--dataset', type=str, default='MNIST', help='dataset')  # Cambiato default a MNIST
    parser.add_argument('--subset', type=str, default='all', help='subset')  # Cambiato default
    parser.add_argument('--model', type=str, default='ConvNet', help='model')
    parser.add_argument('--res', type=int, default=28, help='resolution for MNIST')  # Cambiato default per MNIST
    parser.add_argument('--num_experts', type=int, default=10,
                        help='numero di esperti da addestrare per ogni configurazione di task cumulativo')  # Ridotto per test più rapidi
    parser.add_argument('--lr_teacher', type=float, default=0.01,
                        help='learning rate per l\'aggiornamento dei parametri di rete')
    parser.add_argument('--batch_train', type=int, default=256,
                        help='dimensione del batch per l\'addestramento delle reti')
    parser.add_argument('--batch_real', type=int, default=256,
                        help='dimensione del batch per il loader reale (non direttamente usato per il batching qui, ma da get_dataset)')
    parser.add_argument('--dsa', type=str, default='True', choices=['True', 'False'],
                        help='se usare la differenziabile Siamese augmentation.')
    parser.add_argument('--dsa_strategy', type=str, default='color_crop_cutout_flip_scale_rotate',
                        help='strategia di Siamese augmentation differenziabile')
    parser.add_argument('--data_path', type=str, default='data', help='percorso del dataset')
    parser.add_argument('--buffer_path', type=str, default='./buffers', help='percorso base per salvare i file buffer')
    parser.add_argument('--train_epochs', type=int, default=50)  # Numero di epoche per ogni esperto
    parser.add_argument('--zca', action='store_true')
    parser.add_argument('--decay', action='store_true')
    parser.add_argument('--mom', type=float, default=0, help='momentum')
    parser.add_argument('--l2', type=float, default=0, help='regolarizzazione l2')
    # L'argomento save_interval non è più strettamente necessario con il nuovo metodo di salvataggio
    parser.add_argument('--save_interval', type=int, default=10)

    # NUOVI ARGOMENTI PER L'ELABORAZIONE SEQUENZIALE
    parser.add_argument('--num_tasks', type=int, default=5, help='numero totale di task sequenziali')
    parser.add_argument('--classes_per_task', type=int, default=2, help='numero di classi per task')

    args = parser.parse_args()
    main(args)