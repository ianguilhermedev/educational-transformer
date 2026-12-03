from datetime import datetime
import math 
import torch
import torch.nn as nn
from tqdm import tqdm
from pathlib import Path
from torchmetrics import BLEUScore
import tokenizers
import wandb
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parents[1]
tokenizer = tokenizers.Tokenizer.from_file(
    str(PROJECT_ROOT / "data" / "tokenizer"/ "en-pt-cased-pont.json")
)


def eval_loss(
    model,
    valid_loader,
    criterion,
    device,
    pad_id=0
):
    with torch.no_grad():
        total_loss = torch.tensor(0.0).to(device)
        total_tokens = torch.tensor(0.0).to(device)
        for input, target in tqdm(valid_loader,
                                     desc="VAL"):
            src_ids = input.src_ids.to(device) # [ B , L , Vocab(dim)]
            tgt_ids = input.tgt_ids.to(device)

            logits = model(
                src=src_ids,
                tgt=tgt_ids,
                pad_id=pad_id,
                device=device,
            )

            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                target.reshape(-1)
            )

            #sempre verificar tokens validos
            valid_tokens = (target != pad_id).sum().item()
            valid_loss = loss * valid_tokens #nn.CrossEntropy por padrão retorna a média das loss 

            total_tokens += valid_tokens
            total_loss   += valid_loss

        avg_loss = valid_loss / valid_tokens
        ppl = math.exp(avg_loss)
            
    return avg_loss, ppl

def eval_bleu(
    model,
    valid_loader,
    device,
    n_gram,
    pad_id=0
):

    metric = BLEUScore(
        n_gram=n_gram
    )

    with torch.no_grad():
        for input, target in tqdm(valid_loader,
                                     desc="VAL"):
            src_ids = input.src_ids.to(device) # [ B , L , Vocab(dim)]

            #pegando id do <bos>
            bos_id = tokenizer.token_to_id("<bos>")

            #criando tensor contando <bos> para cada linha ( frase do batch)
            tgt_ids = torch.full(
                size=(src_ids.size(0), 1),
                fill_value=(bos_id),
                device=device
            )

            
            finished = torch.zeros(
                src_ids.size(0),
                dtype=torch.bool,
                device=device
            )
            max_len = model.max_len
            d_pred = 1
            eos_id = tokenizer.token_to_id("<eos>")

            while (not finished.all()) and (d_pred < max_len):

                logits = model(
                    src=src_ids,
                    tgt=tgt_ids,
                    pad_id=pad_id,
                    device=device
                )

                preds = torch.argmax(logits[: , -1, :], dim=-1)

                #verificando se chegou ao final
                reached_eos = (preds == eos_id)
                
                #criando mascara para frases já finalizadas
                preds = preds.masked_fill(finished, pad_id)

                finished = (finished | reached_eos) # ou ja esta finalizado ou finalizou agora

                #adicionando ao target mais um token
                tgt_ids = torch.cat([tgt_ids, preds.unsqueeze(1)], dim=1)
                #incrementando dimensões da previsão
                d_pred += 1

            #pegando o id do maior logit e fazendo decoding, ou seja, formando a frase principal.
            predict_text = tokenizer.decode_batch(tgt_ids.tolist())
            tgt_text = [[tokenizer.decode(tgt.tolist())] for tgt in target]

            metric.update(
                #n dimensões do tgt depende do vocabulario
                #cada proxima previsão gera um logit
                predict_text, 
                tgt_text
            )
    return metric.compute()

#trainando o modelo
def train(
    model,
    epochs: int,
    data_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device,
    metric=None, 
    valid_loader=None,
    scheduler=None,
    warmup_schedule=None,
    pad_id=0,
    config=None,
    bleu_eval=False,
    n_gram=None
):

    # inicializando o wandb
    wandb.init(
        project='educational-transformer',
        name=f'educatioal-transformer-run-{datetime.now(tz=ZoneInfo("America/Sao_Paulo")).strftime('%d/%m/%Y')}',
        config=config
    )

    global_steps = 0
    best_eval = torch.inf  
    patience_limit = 3
    patience_counter = 0

    for epoch in range(epochs):

        model.train()

        #TODO: corrigir warmup e scheduler
        if warmup_schedule is not None:
            warmup_schedule.step()

        progress = tqdm(
            data_loader, desc=f'EPOCH: {epoch+1}/{epochs}'
        )


        print(f'Learning Rate inicial na {epoch}ª epoch: {optimizer.param_groups[0]['lr']}')
        for input, target in progress:
            src_ids = input.src_ids.to(device)
            tgt_ids = input.tgt_ids.to(device)

            logits = model(
                src=src_ids,
                tgt=tgt_ids,
                pad_id=pad_id,
                device=device
            )

            #TODO: comparando logits com ids
            loss = criterion(
                logits.reshape(-1, logits.shape[-1]),
                target.reshape(-1).to(device)
            )

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) 

            if scheduler is not None and global_steps >= warmup_schedule.total_iters:
                scheduler.step()

            optimizer.step()
            optimizer.zero_grad()

            global_steps += 1

            if warmup_schedule is not None and global_steps < warmup_schedule.total_iters:
                warmup_schedule.step()

            progress.set_postfix(
                loss=f'{loss.item():.2f}'
            )

            wandb.log({
                'train_loss': loss.item()
            })

        print(f'Learning Rate final na {epoch}ª epoch: {optimizer.param_groups[0]['lr']}')

        model.eval()
        if bleu_eval: #calculo sempre o bleu na útlima epoca
            if n_gram is None:
                raise ValueError('bleu_eval=True não é suportado com n_gram=None')
            bleu_score = eval_bleu(
                model=model,
                valid_loader=valid_loader,
                device=device,
                n_gram=n_gram,
                pad_id=pad_id
            )
            wandb.log({'bleu': bleu_score})
        
        val_score, ppl = eval_loss(
            model=model,  
            valid_loader=valid_loader,
            criterion=criterion,
            pad_id=pad_id,
            device=device
        )   
        metric.reset()

        print(f'EVAL: {val_score}')
        wandb.log({
             'epoch':epoch + 1,
             'val_loss': val_score,
             'perplexity': ppl,
             'lr': optimizer.param_groups[0]['lr']
        })

        # Early Stopping
        if val_score < best_eval:
            patience_counter = 0
            best_eval = val_score
        else:
            patience_counter += 1
            if patience_counter >= patience_limit:
                print(f'EARLY STOPPING! Without improve in the last {patience_limit} epochs.')
                break

    wandb.finish()

