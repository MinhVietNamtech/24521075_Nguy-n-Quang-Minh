import torch
from torch import nn
from torch.utils.data import DataLoader
import os
from shutil import copyfile
from tqdm import tqdm
from rouge_score.rouge_scorer import RougeScorer
from sacrebleu import corpus_bleu as list_bleu

from vocab import Vocab
from dataset import PhoMTDataset, collate_fn
from LSTM_Transformer import Seq2seqLSTM

device = "cuda" if torch.cuda.is_available() else "cpu"

scorers = {
    "rouge": RougeScorer(["rougeL"]).score,
    "bleu": list_bleu
}

def train(epoch: int, model: nn.Module, dataloader: DataLoader, optim: torch.optim.Optimizer):
    model.train()

    running_loss = .0
    with tqdm(desc='Epoch %d - Training' % epoch, unit='it', total=len(dataloader)) as pbar:
        for it, items in enumerate(dataloader):
            # forward pass
            input_ids = items["english"].to(device)
            output_ids = items["vietnamese"].to(device)
            
            loss = model(input_ids, output_ids)
            
            # backward pass
            optim.zero_grad()
            loss.backward()
            optim.step()
            running_loss += loss.item()

            # update the training status
            pbar.set_postfix(loss=running_loss / (it + 1))
            pbar.update()

def compute_scores(refer: str, hypo: str) -> dict:
    scores = {
        "rouge-L": scorers["rouge"](refer, hypo)["rougeL"].fmeasure,
        "blue": scorers["bleu"](hypo, [refer], tokenize="none").score
    }

    return scores

def evaluate_metrics(epoch: int, model: nn.Module, dataloader: DataLoader) -> dict:
    model.eval()
    results = []
    with tqdm(desc='Epoch %d - Evaluating' % epoch, unit='it', total=len(dataloader)) as pbar:
        for items in dataloader:
            input_ids = items["english"].to(device)
            output_ids = items["vietnamese"].to(device)
            with torch.no_grad():
                predicted_ids = model.predict(input_ids)

            refs = model.vocab.decode_sentence(output_ids, "vietnamese")
            hypos = model.vocab.decode_sentence(predicted_ids, "vietnamese")

            for ref, hypo in zip(refs, hypos):
                scores = compute_scores(ref, hypo)
                results.append({
                    "ref": ref,
                    "hypo": hypo,
                    "scores": scores
                })

            pbar.update()

    return results

def save_checkpoint(dict_to_save: dict, checkpoint_path: str):
    if not os.path.isdir(checkpoint_path):
        os.mkdir(checkpoint_path)
    torch.save(dict_to_save, os.path.join(f"{checkpoint_path}", "last_model.pth"))

def main(
        d_model: int,
        dropout: float,
        data_path: str,
        train_path: str, 
        dev_path: str, 
        test_path: str, 
        checkpoint_path: str = "checkpoints"):

    vocab = Vocab(data_path, src_language="english", tgt_language="vietnamese")

    train_dataset = PhoMTDataset(train_path, vocab)
    dev_dataset = PhoMTDataset(dev_path, vocab)
    test_dataset = PhoMTDataset(test_path, vocab)

    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=8,
        shuffle=True,
        num_workers=2,
        collate_fn=collate_fn
    )
    dev_dataloader = DataLoader(
        dataset=dev_dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn
    )
    test_dataloader = DataLoader(
        dataset=test_dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn
    )    

    score_name = "rouge-L"

    epoch = 0
    learning_rate = 0.01
    allowed_patience = 5
    best_score = 0

    model = Seq2seqLSTM(
        d_model=d_model,
        n_encoder=3,
        n_decoder=3,
        dropout=dropout,
        vocab=vocab
    ).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.98))

    while True:
        train(epoch, model, train_dataloader, optim)
        # val scores
        results = evaluate_metrics(epoch, model, dev_dataloader)
        scores = [r["scores"] for r in results]
        print(f"Dev scores: {scores}")
        score = [s[score_name] for s in scores]

        # Prepare for next epoch
        is_the_best_model = False

        for s in score: # Compare with the best score in the scores list
            if s > best_score:
                best_score = s
                patience = 0
                is_the_best_model = True
        if not is_the_best_model: # Best score unchanges despite of traversing the entire scores
            patience += 1

        exit_train = False

        if patience == allowed_patience:
            exit_train = True

        save_checkpoint({
            "epoch": epoch,
            "best_score": best_score,
            "patience": patience,
            "state_dict": model.state_dict(),
            "optimizer": optim.state_dict()
        }, checkpoint_path)

        print(f"Best score: {best_score:.4f}")

        if is_the_best_model:
            copyfile(
                os.path.join(checkpoint_path, "last_model.pth"), 
                os.path.join(checkpoint_path, "best_model.pth")
            )

        if exit_train:
            break

        epoch += 1


    # Evaluate the best model on the test set
    best_model = torch.load(os.path.join(checkpoint_path, "best_model.pth"))
    results = evaluate_metrics(epoch, best_model, test_dataloader)
    scores = results["scores"]
    print(f"Test scores: {scores}")

if __name__ == "__main__":
    main(
        d_model=256,
        dropout=0.1,
        data_path="datasets",
        train_path="datasets/small-train.json",
        dev_path="datasets/small-dev.json",
        test_path="datasets/small-test.json",
        checkpoint_path="checkpoints/LSTM_Transformer"
    )
