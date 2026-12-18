from pathlib import Path

import dataset
import model
import torch
import utils


#MODEL_FILE = "vanilla.finetune.params"
MODEL_FILE = "myFineTuningModel.pt"
OUTPUT_FILE = "myInferenceResults.out"


def main():
    root = Path(__file__).resolve().parent.parent

    corpus = dataset.CharCorruptionDataset(
        (root / "wiki.txt").read_text(encoding="utf-8"),
        128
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
            root / MODEL_FILE,
            map_location="cpu",
            weights_only=True
        )
    )

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    network = network.to(device)
    network.eval()

    print("Model:", MODEL_FILE)
    print("Device:", device)

    inputs = root / "birth_test_inputs.tsv"

    with inputs.open(encoding="utf-8") as fin, \
         (root / OUTPUT_FILE).open("w", encoding="utf-8") as fout:

        for line in fin:
            question = line.rstrip("\r\n").split("\t")[0]
            prompt = question + corpus.MASK_CHAR

            x = torch.tensor(
                [corpus.stoi[c] for c in prompt],
                dtype=torch.long
            ).unsqueeze(0).to(device)

            result = utils.sample(
                network, x, 32, sample=False
            )

            generated = result[0, x.shape[1]:].tolist()

            answer = "".join(
                corpus.itos[i] for i in generated
            )

            answer = answer.split(corpus.MASK_CHAR)[0]
            answer = answer.split(corpus.PAD_CHAR)[0].strip()

            print(question, "->", answer)
            fout.write(answer + "\n")

    print("Results saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()