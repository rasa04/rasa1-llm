***Нейронка для определения эмоций по сообщению***


Прежде чем работать с моделью нужно создать виртуальное окружение

```bash
py -3.12 -m venv .venv
```

Дальше активировать это окружение и установить зависимости
```bash
$ .\.venv\Scripts\Activate.ps1 # для Windows
$ source ve/bin/activate # для Ubuntu

(.venv) $ pip install --no-cache-dir --force-reinstall -r requirements.txt


python main.py --mode lm --vocab_size 12000 --embed_dim 512 --ctx 256 --train_head --train_embed --max_items 100000 --batch 256 --grad_accum 2 --steps 1800 --lr_body 3e-3 --lr_head 3e-4 --lr_embed 1e-3 --warmup_steps 180 --min_lr_ratio 0.1 --label_smoothing 0.1 --clip_grad_norm 1.0 --always_tokens "<eos>,<sep>" --log_every 100 --save_to artifacts/rasa1_12m.pt
python chat_with_rasa.py --ckpt artifacts/rasa1_12m.pt --max_new 80 --temp 0.9 --top_k 100 --top_p 0.95 --repetition_penalty 1.15 --rep_window 256 --no_repeat_ngram 3 --presence_penalty 0.2 --frequency_penalty 0.0


python main.py --mode lm --max_items 150000 --vocab_size 12000 --tokenizer spm --spm_sample_items 200000 --arch agg --ctx 256 --embed_dim 512 --train_head --train_embed --batch 256 --grad_accum 4 --steps 8000 --lr_body 3e-3 --lr_head 3e-4 --lr_embed 1e-3 --warmup_steps 800 --min_lr_ratio 0.05 --label_smoothing 0.05 --clip_grad_norm 1.0 --amp_dtype bf16 --log_every 200 --always_tokens "<sep>,<eos>" --save_to artifacts/rasa1_12m_gen2.pt
python chat_with_rasa.py --ckpt artifacts/rasa1_12m_gen2_best.pt \
  --max_new 120 --temp 0.9 --top_k 50 --top_p 0.95

```

