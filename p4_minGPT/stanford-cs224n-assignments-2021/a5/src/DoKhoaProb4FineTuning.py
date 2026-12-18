# For this assignment, you will need to implement a fine-tuning procedure for a pre-trained GPT model. The code below sets up the necessary components for fine-tuning on a specific dataset.
import random
from pathlib import Path

import torch
import dataset
import model
import trainer


def main():
    random.seed(0)
    torch.manual_seed(0)

    root = Path(__file__).resolve().parent.parent

    corpus = dataset.CharCorruptionDataset(
        (root / "wiki.txt").read_text(encoding="utf-8"),
        128
    )

    fine_tune_data = dataset.NameDataset(
        corpus,
        (root / "birth_places_train.tsv").read_text(
            encoding="utf-8"
        )
    )

    config = model.GPTConfig(
        corpus.vocab_size,
        corpus.block_size,
        n_layer=4,
        n_head=8,
        n_embd=256
    )

    network = model.GPT(config)

    network.load_state_dict(
        torch.load(
            root / "vanilla.pretrain.params",
            map_location="cpu",
            weights_only=True
        )
    )

    training_config = trainer.TrainerConfig(
        max_epochs=20,
        batch_size=64,
        learning_rate=6e-4,
        lr_decay=True,
        warmup_tokens=512 * 20,
        final_tokens=200 * len(corpus) * 128,
        num_workers=0,
        ckpt_path=str(root / "myFineTuningModel.pt")
    )

    runner = trainer.Trainer(
        network, fine_tune_data, None, training_config
    )

    if torch.backends.mps.is_available():
        runner.device = torch.device("mps")
        runner.model.to(runner.device)

    print("Fine-tuning device:", runner.device)
    runner.train()

    print("Fine-tuning finished.")


if __name__ == "__main__":
    main()