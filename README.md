# Dataset Distillation per il Continual Learning

Autori: Alessio Tornabene ([@alessio1996A](https://github.com/alessio1996A)), Davide Caputo ([@davidecaputo1](https://github.com/davidecaputo1)), Vito Marletta ([@ClosingChain](https://github.com/ClosingChain))

Un buffer di replay fatto di poche immagini sintetiche *distillate* può proteggere una rete neurale dal catastrophic forgetting? Questo progetto unisce la dataset distillation con [Matching Training Trajectories (MTT)](https://github.com/GeorgeCazenavette/mtt-distillation) e il framework di continual learning basato su replay [Mammoth](https://github.com/aimagelab/mammoth), e valuta l'idea su Sequential MNIST.

## Idea

Nel continual learning un modello vede i task uno dopo l'altro e tende a dimenticare quelli precedenti. L'Experience Replay (ER) riduce il problema conservando un piccolo buffer di immagini reali dei task passati. Qui il buffer viene riempito con immagini prodotte dalla dataset distillation: campioni sintetici che condensano l'informazione del dataset originale.

1. Si addestrano reti esperte sui dati reali e se ne salvano le traiettorie dei pesi.
2. Si distilla un piccolo dataset sintetico facendo combaciare le traiettorie di addestramento degli esperti. Abbiamo adattato questa fase per funzionare **task per task**, come in un vero scenario di continual learning.
3. Si caricano le immagini distillate nel buffer ER di Mammoth e si addestra il modello sulla sequenza di task.

## Struttura del repository

```
mammoth/             framework di continual learning (originale: aimagelab/mammoth), modificato
mtt-distillation/    codice di dataset distillation (originale: GeorgeCazenavette/mtt-distillation), modificato
distilled_dataset/   dataset sintetico MNIST prodotto dalla nostra distillazione task per task
```

## Cosa abbiamo modificato

**mtt-distillation**
- `utils.py`: supporto a MNIST in `get_dataset()`.
- `distill.py`: distillazione sequenziale, un task alla volta (nuovi argomenti `--num_tasks`, default 5, e `--classes_per_task`, default 2). Ogni task carica le traiettorie esperte cumulative corrispondenti.

**mammoth**
- `utils/args.py`: nuovi argomenti `--use_distilled_data`, `--n_distilled_per_class` (default 50) e `--distilled_buffer_path`.
- `models/er.py`: l'ER può riempire il buffer con immagini distillate invece che reali (caricate una sola volta, un numero fisso per classe).

## Esperimenti

Contesto: Seq-MNIST (5 task da 2 classi ciascuno), backbone `mnistmlp`, valutazione class-incremental. I comandi qui sotto sono quelli usati nei nostri esperimenti; i dataset vengono scaricati in automatico.

**1. Baseline, senza replay**

```bash
cd mammoth
python utils/main.py --dataset seq-mnist --model sgd --backbone mnistmlp \
    --lr 0.03 --batch_size 32 --n_epochs 5 --num_workers 2 --seed 0
```

**2. Experience Replay con buffer di immagini reali**

```bash
python main.py --dataset seq-mnist --model er --backbone mnistmlp \
    --lr 0.03 --batch_size 32 --n_epochs 5 --num_workers 2 --seed 0 --buffer_size 1000
```

**3. Dataset distillation** (i percorsi sono esempi)

```bash
cd mtt-distillation
# traiettorie esperte
python buffer.py --dataset=MNIST --model=ConvNet --train_epochs=10 --num_experts=10 \
    --zca --buffer_path=./mtt_buffers --data_path=./datasets
# distillazione sequenziale
python distill.py --dataset=MNIST --ipc=200 --syn_steps=20 --expert_epochs=3 \
    --max_start_epoch=7 --zca --lr_img=100 --lr_lr=1e-05 --lr_teacher=0.01 \
    --buffer_path=./mtt_buffers --data_path=./datasets --Iteration=1000
```

**4. Experience Replay con buffer distillato** (500 = 10 classi x 50 immagini distillate per classe)

```bash
cd mammoth
python main.py --dataset seq-mnist --model er --backbone mnistmlp \
    --lr 0.01 --batch_size 32 --n_epochs 5 --buffer_size 500 --minibatch_size 32 \
    --use_distilled_data --distilled_buffer_path ../distilled_dataset/final_synthetic_dataset
```

## Risultati

Il buffer distillato si colloca tra le due baseline:

**nessun buffer < buffer distillato < buffer di immagini reali**

Senza replay l'accuracy sui task precedenti scende a 0% (catastrophic forgetting). Un buffer di immagini distillate ne recupera una parte, mentre un buffer di immagini reali mantiene i valori più alti. È un piccolo studio su MNIST con un solo seed, quindi i risultati vanno letti come indicativi.
<img width="1296" height="768" alt="image" src="https://github.com/user-attachments/assets/c5d1e2ce-b088-48b2-b7c6-aca8339d286e" />


## Presentazione

Le slide del progetto, in italiano, sono in [`docs/Distillation.pptx`](docs/Distillation.pptx).

## Cosa non è incluso

I dati di CIFAR-10 e MNIST, i log di Weights & Biases e le traiettorie esperte (si rigenerano con `buffer.py`).

## Crediti e licenze

- **Mammoth** - [aimagelab/mammoth](https://github.com/aimagelab/mammoth).
- **mtt-distillation** - [GeorgeCazenavette/mtt-distillation](https://github.com/GeorgeCazenavette/mtt-distillation), codice di *Dataset Distillation by Matching Training Trajectories* (Cazenavette, Wang, Torralba, Efros, Zhu, CVPR 2022).

Entrambi i progetti mantengono le loro licenze originali, incluse nelle rispettive cartelle.
